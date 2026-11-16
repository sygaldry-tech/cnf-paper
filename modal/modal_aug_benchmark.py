"""Modal benchmark: MinSR iteration time and peak GPU memory vs N on one A100-40GB.

Compares three kinetic energy modes:
  - "aug":          augmented dynamics (inverse_with_laplacian)
  - "std_parallel": standard AD, chunk_size=None (full vmap over all N*D JVPs)
  - "std_seq":      standard AD, chunk_size=1 (fully sequential JVPs)

Slater base samples are generated locally and uploaded to the volume. Each
(N, mode) point runs in its own Modal call, so peak_bytes_in_use is per point.
Results are cached locally and on the volume; only missing points are run.

Usage:
  modal run modal/modal_aug_benchmark.py
"""

import json
import subprocess
from pathlib import Path

import modal

_ROOT = Path(__file__).parent.parent

# ============================================================================
# Modal app / image / volume
# ============================================================================

app = modal.App("vmc-benchmark")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libopenblas-dev", "liblapack-dev", "gfortran")
    .add_local_file(str(_ROOT / "pyproject.toml"), "/root/pyproject.toml", copy=True)
    .add_local_file(str(_ROOT / "uv.lock"), "/root/uv.lock", copy=True)
    .add_local_dir(
        str(_ROOT / "vmc"),
        "/root/vmc",
        copy=True,
        ignore=[
            "experiments/old",
            "**/__pycache__",
            "**/*.pyc",
        ],
    )
    .run_commands(
        "pip install uv",
        # Locked versions from uv.lock; --frozen fails rather than re-resolving.
        "cd /root && uv export --frozen --no-hashes --no-emit-project -o /tmp/requirements.txt",
        "uv pip install --system -r /tmp/requirements.txt",
        "cd /root && uv pip install --system --no-deps .",
        "uv pip install --system 'jax[cuda12]==0.9.1'",
    )
)

volume = modal.Volume.from_name("vmc-results", create_if_missing=True)
_REMOTE_VOLUME_DIR = "/root/vmc_results"

# ============================================================================
# Configuration
# ============================================================================

# N values to benchmark per mode. std_parallel OOMs at lower N than aug/std_seq.
N_VALUES = {
    "std_parallel": [i for i in range(6, 11)],
    "std_seq":      [i for i in range(6, 13)],
    "aug":          [i for i in range(6, 21)],
}

BATCH_SIZE = 2**12
SAMPLE_CHUNK_SIZE = 128

# System
DIM = 3
OMEGA = 1.0
INTERACTION_STRENGTH = 1.0   # fixed; per-iteration cost is k-invariant, so not keyed by k

# Architecture (fixed across all N)
FLOW_HIDDEN_DIM = 32
FLOW_NUM_HIDDEN_LAYERS = 4
PAIR_HIDDEN_DIM = 16
PAIR_NUM_HIDDEN_LAYERS = 4
FINAL_LAYER_INIT_STD = 1e-6

# ODE solver
NUM_ODE_STEPS = 10   # fixed steps for benchmarking
RTOL = None
ATOL = None

# MinSR
LEARNING_RATE = 0.01
MINSR_RPINV = 1e-6
MINSR_APINV = 0.0

# MCMC (setup only, not timed)
MCMC_BURN_IN = 10_000
MCMC_STEP_SIZE = 0.5

SEED = 42
MAX_PARALLEL = 12  # max number of Modal jobs running simultaneously

PLOT_EXTRAPOLATION = False  # set True to add extrapolated-to-N=64 subplots

# Output
RESULTS_DIR = Path(__file__).parent.parent / "results" / "harmonic_3d" / "aug_bench"
CACHE_FILE  = RESULTS_DIR / "benchmark_results_modal_1gpu.json"


# ============================================================================
# Local sample generation
# ============================================================================

def _samples_exist_locally(n) -> bool:
    """True if the local Slater cache for N holds at least BATCH_SIZE samples."""
    import json as _json
    samples_dir = _ROOT / "precomputation" / "pregenerated_samples"
    fname  = f"mcmc_base_samples_n{n}_d{DIM}.meta"
    prefix = f"harmonic_{DIM}d/slater_mcmc_n{n}_d{DIM}_omega{OMEGA:.2f}"
    meta   = samples_dir / prefix / fname
    if not meta.exists():
        return False
    with open(meta) as f:
        return _json.load(f).get("num_samples", 0) >= BATCH_SIZE


def _generate_samples_locally(n):
    """Generate BATCH_SIZE Slater base samples for N into the local cache."""
    import jax
    jax.config.update("jax_enable_x64", True)
    from vmc.utils import ensure_pregenerated_samples_mcmc
    from vmc.wavefunctions import SlaterWavefunction, harmonic_oscillator_3d

    samples_dir = _ROOT / "precomputation" / "pregenerated_samples"
    orbitals  = harmonic_oscillator_3d(num_orbitals=n, omega=OMEGA)
    slater_wf = SlaterWavefunction(orbitals, num_particles=n, dim=DIM)
    system_str = f"harmonic_{DIM}d/slater_mcmc_n{n}_d{DIM}_omega{OMEGA:.2f}"
    ensure_pregenerated_samples_mcmc(
        log_prob_fn=lambda x: 2.0 * slater_wf.log_psi(x)[1],
        rng_key=jax.random.PRNGKey(SEED),
        num_particles=n, dim=DIM,
        num_samples=BATCH_SIZE,
        system_type=system_str,
        samples_dir=samples_dir,
        step_size=MCMC_STEP_SIZE,
        min_burn_in=MCMC_BURN_IN,
    )


# ============================================================================
# Remote benchmark function
# ============================================================================

@app.function(gpu="A100-40GB:1", image=image, cpu=4.0, memory=32768, timeout=2 * 3600,
              volumes={_REMOTE_VOLUME_DIR: volume})
def run_benchmark_point(n: int, mode: str) -> dict:
    """Time one MinSR step for N particles and record peak GPU memory.

    Args:
        n: Number of particles.
        mode: "aug", "std_parallel", or "std_seq".

    Returns:
        Dict with N, mode, num_params, time_s, mem_gb, energy_mean; also saved
        to the volume.
    """
    import sys
    import time

    sys.path.insert(0, "/root")

    import numpy as np
    import diffrax
    import equinox as eqx
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from vmc.wavefunctions import SlaterWavefunction, FlowWavefunction, harmonic_oscillator_3d
    from vmc.models import CNF, PairwiseDeepSets
    from vmc.energy import LocalEnergy, harmonic_trap, coulomb_interaction
    from vmc.optimization import minsr_step

    for name in ["precomputation", "results"]:
        src = Path("/root") / name
        dst = Path(_REMOTE_VOLUME_DIR) / name
        dst.mkdir(parents=True, exist_ok=True)
        if not src.exists():
            src.symlink_to(dst)

    print(f"JAX devices: {jax.devices()}")
    print(f"Running N={n}, mode={mode}, batch={BATCH_SIZE}")

    # Build model

    key = jax.random.PRNGKey(SEED)
    key, k_model = jax.random.split(key)

    orbitals = harmonic_oscillator_3d(num_orbitals=n, omega=OMEGA)
    base_wf  = SlaterWavefunction(orbitals, num_particles=n, dim=DIM)

    k_model, subkey = jax.random.split(k_model)
    deep_sets = PairwiseDeepSets(
        key=subkey,
        input_dim=DIM,
        hidden_dim=FLOW_HIDDEN_DIM,
        output_dim=DIM,
        num_hidden_layers=FLOW_NUM_HIDDEN_LAYERS,
        pair_hidden_dim=PAIR_HIDDEN_DIM,
        pair_num_hidden_layers=PAIR_NUM_HIDDEN_LAYERS,
        final_layer_init_std=FINAL_LAYER_INIT_STD,
    )
    bijector = CNF(
        vector_field=deep_sets,
        adjoint=diffrax.RecursiveCheckpointAdjoint(),
        fixed_steps=NUM_ODE_STEPS, rtol=RTOL, atol=ATOL,
    )
    flow_wf = FlowWavefunction(base_wf=base_wf, bijector=bijector)
    num_params = sum(
        x.size for x in jax.tree_util.tree_leaves(eqx.filter(flow_wf, eqx.is_array))
    )
    print(f"  num_params: {num_params}")

    # Load pregenerated base samples

    system_str = f"harmonic_{DIM}d/slater_mcmc_n{n}_d{DIM}_omega{OMEGA:.2f}"
    dat_path   = Path("/root/precomputation/pregenerated_samples") / system_str / f"mcmc_base_samples_n{n}_d{DIM}.dat"
    base_samples = jnp.array(np.memmap(str(dat_path), dtype="float64", mode="r",
                                       shape=(BATCH_SIZE, n, DIM)))
    base_samples = jax.block_until_ready(base_samples)
    print(f"  Loaded samples: {base_samples.shape}")

    # Local energy calculator

    def potential_fn(x):
        return harmonic_trap(x, omega=OMEGA) + coulomb_interaction(x, interaction_strength=INTERACTION_STRENGTH)

    if mode == "aug":
        local_energy_calculator = LocalEnergy(
            potential_fn, use_augmented_dynamics=True, sample_chunk_size=SAMPLE_CHUNK_SIZE,
        )
    elif mode == "std_parallel":
        # chunk_size=None means chunk_size=N*D inside laplacian_of_scalar (full vmap, O((ND)^2) memory)
        local_energy_calculator = LocalEnergy(
            potential_fn, chunk_size=None, use_augmented_dynamics=False, sample_chunk_size=SAMPLE_CHUNK_SIZE,
        )
    elif mode == "std_seq":
        # chunk_size=1 means fully sequential JVPs (O(ND) memory)
        local_energy_calculator = LocalEnergy(
            potential_fn, chunk_size=1, use_augmented_dynamics=False, sample_chunk_size=SAMPLE_CHUNK_SIZE,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    def _step():
        flow_samples = jax.vmap(flow_wf.bijector.forward)(base_samples)
        return minsr_step(
            wavefunction=flow_wf,
            energy_calculator=local_energy_calculator,
            learning_rate=LEARNING_RATE,
            rpinv=MINSR_RPINV,
            apinv=MINSR_APINV,
            samples=flow_samples,
        )

    # Two warmup steps (JIT compile); peak memory is read after the first.

    _, metrics_w = _step()
    jax.block_until_ready(jax.tree_util.tree_leaves(metrics_w))
    mem_gb = jax.local_devices()[0].memory_stats()["peak_bytes_in_use"] / 1e9
    print(f"  Warmup 1 complete: peak_bytes_in_use = {mem_gb:.2f} GB")

    _step()
    print(f"  Warmup 2 complete")

    # Timed third step

    t0 = time.perf_counter()
    _, metrics = _step()
    elapsed = time.perf_counter() - t0
    print(f"  Time:   {elapsed:.3f} s")
    print(f"  Energy: {metrics['energy_mean']:.4f}")

    result = {
        "N":          n,
        "mode":       mode,
        "num_params": num_params,
        "time_s":     elapsed,
        "mem_gb":     mem_gb,
        "energy_mean": float(metrics["energy_mean"]),
    }

    # Persist to the volume so results survive --detach or local process exit.
    import json as _json
    out_dir = Path(_REMOTE_VOLUME_DIR) / "results" / "harmonic_3d" / "aug_bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"result_{n}_{mode}.json"
    with open(out_file, "w") as _f:
        _json.dump(result, _f, indent=2)
    volume.commit()
    print(f"  Saved result to volume: {out_file}")

    return result


# ============================================================================
# Extrapolation helpers
# ============================================================================

def _fit_power_law(Ns, values):
    """Least-squares fit of log(values) = alpha*log(N) + log(c); returns (alpha, c)."""
    import numpy as np
    log_N = np.log(np.array(Ns, dtype=float))
    log_y = np.log(np.array(values, dtype=float))
    A = np.column_stack([log_N, np.ones(len(log_N))])
    alpha, log_c = np.linalg.lstsq(A, log_y, rcond=None)[0]
    return alpha, np.exp(log_c)


def _extrapolate(Ns, values, N_extrap):
    """Fit c*N^alpha and evaluate at N_extrap; returns (values, alpha)."""
    import numpy as np
    alpha, c = _fit_power_law(Ns, values)
    return c * np.array(N_extrap, dtype=float) ** alpha, alpha


# ============================================================================
# Volume result loader (lets local entrypoint recover results after --detach)
# ============================================================================

@app.function(image=image, volumes={_REMOTE_VOLUME_DIR: volume})
def _load_results_from_volume() -> list:
    """Return all result dicts already saved to the volume aug_bench folder."""
    import json as _json
    out_dir = Path(_REMOTE_VOLUME_DIR) / "results" / "harmonic_3d" / "aug_bench"
    results = []
    if out_dir.exists():
        for rf in sorted(out_dir.glob("result_*.json")):
            with open(rf) as f:
                results.append(_json.load(f))
    return results


# ============================================================================
# Local entrypoint
# ============================================================================

@app.local_entrypoint()
def main():
    import numpy as np
    import matplotlib.pyplot as plt

    def _cache_key(n: int, mode: str) -> str:
        return f"{n}_{mode}"

    # Load the local cache JSON.
    cache = {}
    if CACHE_FILE.exists():
        with open(CACHE_FILE) as f:
            cache = json.load(f)

    # Add results already saved to the volume (e.g. by a prior --detach run).
    _vol_cached = _load_results_from_volume.remote()
    for _r in _vol_cached:
        _k = _cache_key(_r["N"], _r["mode"])
        if _k not in cache:
            cache[_k] = _r
            print(f"  [volume] loaded N={_r['N']} {_r['mode']}: time={_r['time_s']:.3f}s")

    all_pairs = [(n, mode) for mode, ns in N_VALUES.items() for n in ns]
    to_run    = [(n, mode) for n, mode in all_pairs if _cache_key(n, mode) not in cache]
    cached    = [(n, mode) for n, mode in all_pairs if _cache_key(n, mode) in cache]

    all_results = []
    for n, mode in cached:
        r = cache[_cache_key(n, mode)]
        print(f"  [cache] N={n} {mode}: time={r['time_s']:.3f}s, mem={r['mem_gb']:.2f}GB")
        all_results.append(r)

    # Always generate samples for all N values (regardless of cache state).
    seen_ns = set()
    for n, _ in all_pairs:
        if n not in seen_ns:
            if not _samples_exist_locally(n):
                print(f"Generating samples locally: N={n} ...")
                _generate_samples_locally(n)
            else:
                print(f"Samples already exist locally: N={n}")
            seen_ns.add(n)

    if to_run:
        print("Uploading precomputation to volume ...")
        # Upload to "/" so the directory lands at /precomputation. Modal copies into
        # an existing remote directory, so targeting "/precomputation" would nest it.
        subprocess.run(
            ["modal", "volume", "put", "--force", "vmc-results", str(_ROOT / "precomputation"), "/"],
            check=True,
        )
        print("Upload complete.\n")

        print(f"\nDispatching {len(to_run)} point(s), max {MAX_PARALLEL} in parallel, on 1x A100-40GB ...")
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        for batch_start in range(0, len(to_run), MAX_PARALLEL):
            batch = to_run[batch_start : batch_start + MAX_PARALLEL]
            handles = [(n, mode, run_benchmark_point.spawn(n, mode)) for n, mode in batch]
            for n, mode, h in handles:
                r = h.get()
                print(f"  N={r['N']} {r['mode']}: time={r['time_s']:.3f}s, mem={r['mem_gb']:.2f}GB, energy={r['energy_mean']:.4f}")
                cache[_cache_key(n, mode)] = r
                all_results.append(r)
                with open(CACHE_FILE, "w") as f:
                    json.dump(cache, f, indent=2)
        print(f"\nCache saved to {CACHE_FILE}")

    if not all_results:
        print("No results collected.")
        return

    # Group by mode

    MODES       = list(N_VALUES.keys())
    markers     = {"aug": "s", "std_parallel": "^", "std_seq": "o"}
    mode_labels = {"aug": "Augmented", "std_parallel": "Std. Parallel", "std_seq": "Std. Sequential"}

    by_mode = {m: sorted([r for r in all_results if r["mode"] == m], key=lambda r: r["N"])
               for m in MODES}

    all_ns   = sorted({r["N"] for r in all_results})
    N_extrap = np.arange(min(all_ns), 65)

    # Plot

    ncols = 2 if PLOT_EXTRAPOLATION else 1
    fig, axes = plt.subplots(2, ncols, figsize=(3.5 * ncols, 4.0), sharex=True)
    if ncols == 1:
        axes = axes[:, np.newaxis]  # keep indexing consistent


    ax = axes[0, 0]
    for m, rs in by_mode.items():
        if rs:
            ax.loglog([r["N"] for r in rs], [r["time_s"] for r in rs],
                      marker=markers[m], label=mode_labels[m], linewidth=1.0, markersize=3)
    ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
    ax.set_ylabel("Time per iteration (s)", fontsize=8)
    ax.legend(fontsize=7); ax.tick_params(labelsize=7); ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    for m, rs in by_mode.items():
        if rs:
            ax.loglog([r["N"] for r in rs], [r["mem_gb"] for r in rs],
                      marker=markers[m], label=mode_labels[m], linewidth=1.0, markersize=3)
    ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
    ax.set_xlabel("N (particles)", fontsize=8); ax.set_ylabel("GPU memory (GB)", fontsize=8)
    ax.legend(fontsize=7); ax.tick_params(labelsize=7); ax.grid(True, alpha=0.3)

    if PLOT_EXTRAPOLATION:
        ax = axes[0, 1]
        for m, rs in by_mode.items():
            if len(rs) >= 2:
                Ns = [r["N"] for r in rs]; ts = [r["time_s"] for r in rs]
                extrap, alpha = _extrapolate(Ns, ts, N_extrap)
                ax.loglog(N_extrap, np.abs(extrap), label=f"{mode_labels[m]} (N^{alpha:.1f} fit)")
                ax.scatter(Ns, ts, marker=markers[m], s=9, zorder=5)
        ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
        ax.set_ylabel("Time per iteration (s)", fontsize=8)
        ax.legend(fontsize=7); ax.tick_params(labelsize=7); ax.grid(True, alpha=0.3)

        ax = axes[1, 1]
        for m, rs in by_mode.items():
            if len(rs) >= 2:
                Ns = [r["N"] for r in rs]; ms_ = [r["mem_gb"] for r in rs]
                extrap, alpha = _extrapolate(Ns, ms_, N_extrap)
                ax.loglog(N_extrap, np.abs(extrap), label=f"{mode_labels[m]} (N^{alpha:.1f} fit)")
                ax.scatter(Ns, ms_, marker=markers[m], s=9, zorder=5)
        ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
        ax.set_xlabel("N (particles)", fontsize=8); ax.set_ylabel("GPU memory (GB)", fontsize=8)
        ax.legend(fontsize=7); ax.tick_params(labelsize=7); ax.grid(True, alpha=0.3)

    fig.tight_layout()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_path = RESULTS_DIR / f"benchmark_modal_1gpu_batch{BATCH_SIZE}_dim{DIM}.pdf"
    fig.savefig(plot_path, bbox_inches='tight')
    print(f"\nPlot saved to {plot_path}")

    # Summary table

    print(f"\n{'='*70}")
    print(f"SUMMARY  (batch={BATCH_SIZE}, 1x A100-40GB)")
    print(f"{'='*70}")
    header = f"{'N':>4}  {'mode':>16}  {'time (s)':>10}  {'mem (GB)':>10}  {'energy':>10}"
    print(header)
    print("-" * len(header))
    for r in sorted(all_results, key=lambda r: (r["N"], r["mode"])):
        print(f"{r['N']:>4}  {r['mode']:>16}  {r['time_s']:>10.3f}  {r['mem_gb']:>10.2f}  {r['energy_mean']:>10.4f}")

    print(f"\nFitted power-law exponents (N^alpha, log-log regression):")
    for m, rs in by_mode.items():
        if len(rs) >= 2:
            Ns = [r["N"] for r in rs]
            a_t, _ = _fit_power_law(Ns, [r["time_s"] for r in rs])
            a_m, _ = _fit_power_law(Ns, [r["mem_gb"]  for r in rs])
            print(f"  {mode_labels[m]:>28}  time: N^{a_t:.2f}  memory: N^{a_m:.2f}")
