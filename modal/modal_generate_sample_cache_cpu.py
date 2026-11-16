"""Generate pregenerated base-sample caches on Modal CPU containers.

Builds the Slater and/or Jastrow-Slater caches for each N in N_MODES, one CPU
container per N (via .spawn), and writes them to the vmc-results volume in the
format PregeneratedSampler reads. Each container exposes CPU_DEVICES logical JAX
devices, so metropolis_hastings' pmap runs CHAINS_PER_DEVICE * CPU_DEVICES
chains across the cores. Sampling parameters come from
config_pair_deep_sets.get_config(n), matching training.

Caches are written and committed every CHECKPOINT_SAMPLES samples; a rerun
resumes from the last committed .meta.

Usage:
    modal run modal/modal_generate_sample_cache_cpu.py

Download the caches afterwards with:
    python modal/modal_get_results.py   (confirm the precomputation prompt)
"""

import time
from pathlib import Path

import modal

_ROOT = Path(__file__).parent.parent

# ============================================================================
# Modal app / image / volume (CPU-only jax)
# ============================================================================

app = modal.App("vmc-cache-cpu")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libopenblas-dev", "liblapack-dev", "gfortran")
    .add_local_file(str(_ROOT / "pyproject.toml"), "/root/pyproject.toml", copy=True)
    .add_local_file(str(_ROOT / "uv.lock"), "/root/uv.lock", copy=True)
    .add_local_dir(
        str(_ROOT / "vmc"),
        "/root/vmc",
        copy=True,
        ignore=["experiments/old", "**/__pycache__", "**/*.pyc"],
    )
    .run_commands(
        "pip install uv",
        # Locked versions from uv.lock; --frozen fails rather than re-resolving.
        "cd /root && uv export --frozen --no-hashes --no-emit-project -o /tmp/requirements.txt",
        "uv pip install --system -r /tmp/requirements.txt",
        "cd /root && uv pip install --system --no-deps .",
        "uv pip install --system 'jax==0.9.1'",  # CPU-only jax (no CUDA)
    )
)

volume = modal.Volume.from_name("vmc-results", create_if_missing=True)
_REMOTE_VOLUME_DIR = "/root/vmc_results"

# Per-N cache selection: "slater" (Slater base), "jastrow" (Jastrow-Slater base),
# or "both". "jastrow" does not build the Slater cache: the Jastrow optimization
# bootstraps its samples by MCMC, which requires jastrow_normalize=False.
N_MODES = {
    2:  "both",
    4:  "both",
    10: "both",
    20: "jastrow",
    35: "jastrow",
}

_VALID_MODES = ("slater", "jastrow", "both")

# Modal CPU reservation (cores).
CPU_REQUEST = 64

# Logical JAX devices, one per reserved core so the pmap does not oversubscribe.
CPU_DEVICES = CPU_REQUEST

# Flush, write .meta, and commit the volume every this many samples, so a crash
# loses at most this many. Burn-in, pilot, and JIT run once per cache.
CHECKPOINT_SAMPLES = 2 ** 16

# Chains vmapped per device. A CPU device is one core, where vmapped chains run
# serially, so keep this ~1 and get parallelism from the pmap across cores.
CHAINS_PER_DEVICE = 1

# True: delete the requested caches (and the Jastrow solution) before generating.
# False: reuse and extend existing caches, filling in only what is missing.
FORCE_REGENERATE = False

# ============================================================================
# Remote function (one call per N, each on its own CPU container)
# ============================================================================

_FUNC_KWARGS = dict(
    image=image,
    cpu=float(CPU_REQUEST),
    memory=65536,
    timeout=8 * 3600,
    volumes={_REMOTE_VOLUME_DIR: volume},
)


@app.function(**_FUNC_KWARGS)
def generate_cache(n: int, mode: str) -> dict:
    """Generate the requested base-sample cache(s) for one N on CPU.

    Args:
        n: Number of particles.
        mode: "slater", "jastrow", or "both" (see N_MODES).

    Returns:
        Timing dict, also written to the volume as cache_cpu_timing_n{n}.json.
    """
    want_slater = mode in ("slater", "both")
    want_jastrow = mode in ("jastrow", "both")
    import os
    # Must be set before jax is imported: expose CPU_DEVICES logical devices so
    # metropolis_hastings' pmap runs chains in parallel across the cores.
    os.environ["XLA_FLAGS"] = (
        os.environ.get("XLA_FLAGS", "")
        + f" --xla_force_host_platform_device_count={CPU_DEVICES}"
    )

    import sys
    sys.path.insert(0, "/root")

    # os.cpu_count() reports the host total; sched_getaffinity reflects the
    # container's allocation.
    print(f"os.cpu_count()={os.cpu_count()}  "
          f"sched_affinity={len(os.sched_getaffinity(0))}  "
          f"CPU_DEVICES(requested)={CPU_DEVICES}")

    import jax
    jax.config.update("jax_enable_x64", True)
    print(f"JAX devices ({len(jax.devices())}): {jax.devices()}")

    for name in ["precomputation", "results"]:
        src = Path("/root") / name
        dst = Path(_REMOTE_VOLUME_DIR) / name
        dst.mkdir(parents=True, exist_ok=True)
        if not src.exists():
            src.symlink_to(dst)

    from vmc.experiments.configs import config_pair_deep_sets
    from vmc.energy import LocalEnergy, coulomb_interaction, harmonic_trap
    from vmc.experiments.runner import jastrow_cache_params
    from vmc.utils import ensure_pregenerated_samples_mcmc
    from vmc.wavefunctions import (
        JastrowSlaterWavefunction, SlaterWavefunction,
        harmonic_oscillator_3d, load_or_compute_jastrow,
    )

    print(f"Chains: {CHAINS_PER_DEVICE}/device x {len(jax.devices())} devices "
          f"= {CHAINS_PER_DEVICE * len(jax.devices())} total")

    config = config_pair_deep_sets.get_config(n, num_gpus=1, run_prefix="modal_")

    dim   = config["dim"]
    omega = config["omega"]
    k     = config["interaction_strength"]

    samples_dir = Path("./precomputation/pregenerated_samples")
    jastrow_dir = Path(f"./precomputation/jastrow_solutions/harmonic_{dim}d")

    key = jax.random.PRNGKey(config["seed"])
    orbitals  = harmonic_oscillator_3d(num_orbitals=n, omega=omega)
    slater_wf = SlaterWavefunction(orbitals, num_particles=n, dim=dim)

    def potential_fn(x):
        return harmonic_trap(x, omega=omega) + coulomb_interaction(x, interaction_strength=k)

    local_energy_no_aug = LocalEnergy(
        potential_fn, chunk_size=dim * n, use_augmented_dynamics=False, sample_chunk_size=None
    )

    def gen_checkpointed(log_prob_fn, rng_key, system_type, jastrow_params=None):
        """Generate num_pregenerated samples, committing the volume every CHECKPOINT_SAMPLES.

        Returns (cache path, advanced rng_key).
        """
        rng_key, sk = jax.random.split(rng_key)
        path = ensure_pregenerated_samples_mcmc(
            log_prob_fn         = log_prob_fn,
            rng_key             = sk,
            num_particles       = n,
            dim                 = dim,
            num_samples         = config["num_pregenerated"],
            system_type         = system_type,
            samples_dir         = samples_dir,
            step_size           = config["mcmc_step_size"],
            min_burn_in         = config["mcmc_min_burnin"],
            checkpoint_every    = CHECKPOINT_SAMPLES,
            checkpoint_callback = volume.commit,
            num_chains_per_device = CHAINS_PER_DEVICE,
            jastrow_params      = jastrow_params,
        )
        return path, rng_key

    system_str = f"harmonic_{dim}d/slater_mcmc_n{n}_d{dim}_omega{omega:.2f}"

    if FORCE_REGENERATE:
        import shutil
        print(f"[N={n}] FORCE_REGENERATE: removing existing caches for this system...")
        # Remove only the caches this mode regenerates.
        if want_slater:
            slater_cache_dir = samples_dir / system_str
            if slater_cache_dir.exists():
                shutil.rmtree(slater_cache_dir)
        if want_jastrow:
            harmonic_parent = samples_dir / f"harmonic_{dim}d"
            if harmonic_parent.exists():
                pattern = f"slater_mcmc_n{n}_d{dim}_omega{omega:.2f}_k{k:.2f}_jastrow*"
                for d in harmonic_parent.glob(pattern):
                    if d.is_dir():
                        shutil.rmtree(d)
            jpath = jastrow_dir / f"harmonic_n{n}_d{dim}_omega{omega:.2f}_k{k:.2f}.pkl"
            for p in (jpath, jpath.with_suffix(".png")):
                if p.exists():
                    p.unlink()

    t_start = time.perf_counter()

    # Slater base samples ("slater"/"both" only). Under "jastrow", slater_path
    # stays None and the Jastrow optimization bootstraps from MCMC.
    t_slater = 0.0
    slater_path = None
    if want_slater:
        print(f"\n[N={n}] Generating Slater base samples...")
        t_slater_start = time.perf_counter()
        slater_path, key = gen_checkpointed(
            lambda x: 2.0 * slater_wf.log_psi(x)[1], key, system_str
        )
        t_slater = time.perf_counter() - t_slater_start
        print(f"[N={n}] Slater samples done in {t_slater:.1f}s")

    t_jastrow = 0.0
    t_jopt    = 0.0
    b_opt     = None
    if want_jastrow:
        # Jastrow optimization (samples_path=None bootstraps from MCMC).
        print(f"\n[N={n}] Optimising Jastrow parameter...")
        t_jopt_start = time.perf_counter()
        jastrow_path = jastrow_dir / f"harmonic_n{n}_d{dim}_omega{omega:.2f}_k{k:.2f}.pkl"
        b_opt, _, _ = load_or_compute_jastrow(
            cache_path            = jastrow_path,
            base_wf               = slater_wf,
            local_energy_fn       = local_energy_no_aug,
            interaction_strength  = k,
            initial_b             = config.get("initial_b", 0.25),
            normalize             = config.get("jastrow_normalize", False),
            batch_size            = config.get("jastrow_opt_batch_size", 2**12),
            max_iterations        = config.get("jastrow_opt_max_iterations", 10_000),
            convergence_threshold = config.get("jastrow_convergence_threshold", 1e-3),
            num_norm_samples      = config.get("jastrow_num_norm_samples", 2**14),
            samples_path          = slater_path,
            force_recompute       = FORCE_REGENERATE,
            num_chains_per_device = CHAINS_PER_DEVICE,
        )
        t_jopt = time.perf_counter() - t_jopt_start
        print(f"[N={n}] Jastrow optimisation done in {t_jopt:.1f}s  (b={b_opt:.4f})")
        volume.commit()

        # Jastrow-Slater base samples
        print(f"\n[N={n}] Generating Jastrow-Slater base samples...")
        t_jastrow_start = time.perf_counter()
        base_wf = JastrowSlaterWavefunction(
            base_wf              = slater_wf,
            interaction_strength = k,
            b                    = b_opt,
            normalize            = config.get("jastrow_normalize", False),
            samples_path         = slater_path,
            num_norm_samples     = config.get("jastrow_num_norm_samples", 2**14),
        )
        _, key = gen_checkpointed(
            lambda x: 2.0 * base_wf.log_psi(x)[1], key, f"{system_str}_k{k:.2f}_jastrow{b_opt:.2f}",
            jastrow_params=jastrow_cache_params(config, b_opt),
        )
        t_jastrow = time.perf_counter() - t_jastrow_start
        print(f"[N={n}] Jastrow-Slater samples done in {t_jastrow:.1f}s")

    t_total = time.perf_counter() - t_start

    result = {
        "n":                          n,
        "mode":                       mode,
        "num_pregenerated":           config["num_pregenerated"],
        "cpu_devices":                CPU_DEVICES,
        "t_slater_sampling_s":        t_slater,
        "t_jastrow_b_optimization_s": t_jopt,
        "t_jastrow_sampling_s":       t_jastrow,
        "t_total_s":                  t_total,
        "b_opt":                      float(b_opt) if b_opt is not None else None,
    }

    import json as _json
    timing_dir = Path(_REMOTE_VOLUME_DIR) / "precomputation" / "pregenerated_samples"
    timing_dir.mkdir(parents=True, exist_ok=True)
    with open(timing_dir / f"cache_cpu_timing_n{n}.json", "w") as _f:
        _json.dump(result, _f, indent=2)

    volume.commit()
    return result


# ============================================================================
# Volume result loader (recovers results after --detach)
# ============================================================================

@app.function(image=image, volumes={_REMOTE_VOLUME_DIR: volume})
def _load_results_from_volume() -> list:
    """Return all per-N timing dicts already saved to the volume."""
    import json as _json
    timing_dir = Path(_REMOTE_VOLUME_DIR) / "precomputation" / "pregenerated_samples"
    results = []
    if timing_dir.exists():
        for rf in sorted(timing_dir.glob("cache_cpu_timing_n*.json")):
            with open(rf) as f:
                results.append(_json.load(f))
    return results


# ============================================================================
# Local entrypoint
# ============================================================================

@app.local_entrypoint()
def main():
    import json

    timing_path = _ROOT / "precomputation/pregenerated_samples/cache_cpu_timing.json"

    existing = {}
    if timing_path.exists():
        with open(timing_path) as f:
            existing = json.load(f)

    for r in _load_results_from_volume.remote():
        existing[str(r["n"])] = r
        print(f"  [volume] loaded N={r['n']}")

    # Upload local precomputation so generate_cache only fills in what is missing.
    # Skipped under FORCE_REGENERATE, which deletes caches remotely.
    local_precomp = _ROOT / "precomputation"
    if local_precomp.exists() and not FORCE_REGENERATE:
        import subprocess
        print("Uploading local precomputation files to volume...")
        # Upload to "/" so the directory lands at /precomputation. Modal copies into
        # an existing remote directory, so targeting "/precomputation" would nest it.
        subprocess.run(
            ["modal", "volume", "put", "--force", "vmc-results", str(local_precomp), "/"],
            check=True,
        )
        print("Upload complete.\n")

    bad = {m for m in N_MODES.values() if m not in _VALID_MODES}
    if bad:
        raise ValueError(f"invalid mode(s) {bad} in N_MODES; must be one of {_VALID_MODES}")

    print(f"Launching CPU cache generation for {dict(N_MODES)} "
          f"({CPU_DEVICES} CPU devices/container)...\n")
    handles = [(n, generate_cache.spawn(n, mode)) for n, mode in N_MODES.items()]
    results = []
    for n, h in handles:
        r = h.get()
        results.append(r)
        existing[str(r["n"])] = r
        timing_path.parent.mkdir(parents=True, exist_ok=True)
        with open(timing_path, "w") as f:
            json.dump(existing, f, indent=2)
        print(f"[N={n}] saved to {timing_path}")

    results.sort(key=lambda r: r["n"])

    print("=" * 70)
    print("CPU CACHE GENERATION TIMING RESULTS")
    print(f"(num_pregenerated = {results[0]['num_pregenerated']:,} samples per cache; "
          f"{CPU_DEVICES} CPU devices/container)")
    print("=" * 70)
    header = (f"{'N':<6} {'mode':<9} {'Slater (s)':>12} {'Jastrow b (s)':>14} "
              f"{'Jastrow samp (s)':>17} {'Total (s)':>12} {'Total (min)':>12}")
    print(header)
    print("-" * len(header))
    grand_total = 0.0
    for r in results:
        print(f"{r['n']:<6} {r.get('mode', ''):<9} {r['t_slater_sampling_s']:>12.1f} {r['t_jastrow_b_optimization_s']:>14.1f} "
              f"{r['t_jastrow_sampling_s']:>17.1f} {r['t_total_s']:>12.1f} {r['t_total_s']/60:>12.1f}")
        grand_total += r["t_total_s"]
    print("-" * len(header))
    print(f"{'TOTAL':<6} {'':<9} {'':>12} {'':>14} {'':>17} {grand_total:>12.1f} {grand_total/60:>12.1f}")
    print("\nNote: containers run concurrently (one per N), so wall-clock is "
          "roughly the slowest container's time, not the TOTAL sum.")
