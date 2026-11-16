"""Modal training runner: dispatches flow experiments to remote GPUs.

Generates any missing pregenerated base samples locally, uploads
precomputation/ to the vmc-results volume, then spawns one remote
run_experiment job per config, capped at MAX_GPU_BUDGET GPUs in flight.

Edit EXPERIMENTS and N_GPU_PAIRS, then:
  1. modal run modal/modal_run.py
  2. python modal/modal_get_results.py
"""

import subprocess
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)

import modal

_ROOT = Path(__file__).parent.parent

# ============================================================================
# Modal app / image / volume
# ============================================================================

app = modal.App("vmc-harmonic")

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
        "uv pip install --system 'jax[cuda12]==0.9.1'",
    )
)

volume = modal.Volume.from_name("vmc-results", create_if_missing=True)
_REMOTE_VOLUME_DIR = "/root/vmc_results"


# ============================================================================
# Experiments
# ============================================================================

from vmc.experiments.configs import (
    config_deep_sets,
    config_ferminet_cnf,
    config_pair_deep_sets,
    config_pair_deep_sets_gradient,
)

# Max total GPUs in flight at once across all spawned jobs.
MAX_GPU_BUDGET = 24

# (num_particles, num_gpus) pairs; each model in EXPERIMENTS is run for every pair.
# The default is the reproducibility check in REPRODUCING.md. The paper's runs:
#   all models:            [(2, 1), (4, 1), (10, 2)]
#   Jastrow PDSG only:     [(20, 4), (35, 8)]
N_GPU_PAIRS = [(4, 1)]
# N_GPU_PAIRS = [(2, 1), (4, 1), (10, 2)]
# N_GPU_PAIRS = [(20, 4), (35, 8)]

# Each entry: (config_module, overrides_dict)
EXPERIMENTS = [
    (config_deep_sets,               {"use_jastrow": False}),
    (config_pair_deep_sets,          {"use_jastrow": False}),
    (config_pair_deep_sets_gradient, {"use_jastrow": False}),
    (config_ferminet_cnf,            {"use_jastrow": False}),
    (config_pair_deep_sets_gradient, {"use_jastrow": True}),
]


def _all_configs():
    """Build one config per (EXPERIMENTS entry, N_GPU_PAIRS entry)."""
    configs = []
    for config_module, overrides in EXPERIMENTS:
        for n, num_gpus in N_GPU_PAIRS:
            configs.append(config_module.get_config(
                n, num_gpus=num_gpus, run_prefix="modal_", **overrides
            ))
    return configs


# ============================================================================
# Remote training functions (one per GPU count; Modal requires module-level functions)
# ============================================================================

def _run_remote_body(config):
    """Run one training job on the remote container and return a result summary."""
    import sys
    sys.path.insert(0, "/root")

    # Point precomputation/ and results/ at the volume so outputs persist.
    for name in ["precomputation", "results"]:
        src = Path("/root") / name
        dst = Path(_REMOTE_VOLUME_DIR) / name
        dst.mkdir(parents=True, exist_ok=True)
        if not src.exists():
            src.symlink_to(dst)

    import jax
    jax.config.update("jax_enable_x64", True)
    from jax.experimental.compilation_cache import compilation_cache as cc
    _cache_dir = Path(_REMOTE_VOLUME_DIR) / "xla_cache"
    _cache_dir.mkdir(parents=True, exist_ok=True)
    cc.set_cache_dir(str(_cache_dir))
    print(f"JAX devices: {jax.devices()}")

    from vmc.experiments.runner import run_experiment
    wf, energies, variances, _ = run_experiment(config)
    volume.commit()

    return {
        "model_name":     config["model_name"],
        "num_particles":  config["num_particles"],
        "num_gpus":       config.get("num_gpus", 1),
        "final_energy":   float(energies[-1]),
        "num_iterations": len(energies),
    }


_FUNC_KWARGS = dict(image=image, cpu=4.0, memory=20480, timeout=4 * 3600,
                    volumes={_REMOTE_VOLUME_DIR: volume})

@app.function(gpu="A100-40GB:1", **_FUNC_KWARGS)
def _run_remote_1gpu(config): return _run_remote_body(config)

@app.function(gpu="A100-40GB:2", **_FUNC_KWARGS)
def _run_remote_2gpu(config): return _run_remote_body(config)

@app.function(gpu="A100-40GB:4", **_FUNC_KWARGS)
def _run_remote_4gpu(config): return _run_remote_body(config)

@app.function(gpu="A100-80GB:8", **_FUNC_KWARGS)
def _run_remote_8gpu(config): return _run_remote_body(config)

_remote_fns = {1: _run_remote_1gpu, 2: _run_remote_2gpu, 4: _run_remote_4gpu, 8: _run_remote_8gpu}


# ============================================================================
# Local sample generation
# ============================================================================

def _check_meta_sufficient(meta_path: Path, num_required: int) -> bool:
    """True if the cache .meta file exists and records at least num_required samples."""
    import json
    if not meta_path.exists():
        return False
    with open(meta_path) as f:
        meta = json.load(f)
    return meta.get("num_samples", 0) >= num_required


def _samples_exist_locally(config) -> bool:
    """True if the base-sample cache this config trains on exists locally and is large enough."""
    n, dim = config["num_particles"], config["dim"]
    omega = config["omega"]
    num_required = config["num_pregenerated"]
    samples_dir = _ROOT / "precomputation" / "pregenerated_samples"
    fname = f"mcmc_base_samples_n{n}_d{dim}"
    # Noninteracting Slater is k-independent, so one cache serves every k at
    # fixed omega.
    system_prefix = f"harmonic_{dim}d/slater_mcmc_n{n}_d{dim}_omega{omega:.2f}"

    if config.get("use_jastrow", False):
        # Jastrow flows train on the Jastrow-Slater cache only. Any cached b
        # counts, since b is not known until the Jastrow is optimized.
        jastrow_metas = list(
            (samples_dir / f"harmonic_{dim}d").glob(
                f"slater_mcmc_n{n}_d{dim}_omega{omega:.2f}"
                f"_k{config['interaction_strength']:.2f}_jastrow*/{fname}.meta"
            )
        )
        return any(_check_meta_sufficient(m, num_required) for m in jastrow_metas)

    return _check_meta_sufficient(samples_dir / system_prefix / f"{fname}.meta", num_required)


def _generate_flow_samples(config):
    """Generate the base-sample cache for config locally, optimizing the Jastrow first if used."""
    import jax
    from vmc.energy import LocalEnergy, coulomb_interaction, harmonic_trap
    from vmc.experiments.runner import jastrow_cache_params
    from vmc.utils import ensure_pregenerated_samples_mcmc
    from vmc.wavefunctions import (
        JastrowSlaterWavefunction, SlaterWavefunction,
        harmonic_oscillator_3d, load_or_compute_jastrow,
    )

    n, dim = config["num_particles"], config["dim"]
    omega, k = config["omega"], config["interaction_strength"]
    samples_dir = _ROOT / "precomputation" / "pregenerated_samples"
    jastrow_dir = _ROOT / "precomputation" / "jastrow_solutions" / f"harmonic_{dim}d"

    key = jax.random.PRNGKey(config["seed"])
    orbitals = harmonic_oscillator_3d(num_orbitals=n, omega=omega)
    slater_wf = SlaterWavefunction(orbitals, num_particles=n, dim=dim)

    def potential_fn(x):
        return harmonic_trap(x, omega=omega) + coulomb_interaction(x, interaction_strength=k)

    local_energy_no_aug = LocalEnergy(potential_fn, chunk_size=dim * n, use_augmented_dynamics=False)

    # Noninteracting Slater is k-independent, so one cache serves every k at
    # fixed omega.
    base_str = f"harmonic_{dim}d/slater_mcmc_n{n}_d{dim}_omega{omega:.2f}"
    system_str = base_str
    use_jastrow = config.get("use_jastrow", False)

    # Only Slater flows need the Slater cache. With slater_path=None,
    # load_or_compute_jastrow bootstraps its samples by MCMC, which requires
    # jastrow_normalize=False.
    slater_path = None
    if not use_jastrow:
        key, subkey = jax.random.split(key)
        slater_path = ensure_pregenerated_samples_mcmc(
            log_prob_fn=lambda x: 2.0 * slater_wf.log_psi(x)[1],
            rng_key=subkey,
            num_particles=n, dim=dim,
            num_samples=config["num_pregenerated"],
            system_type=system_str,
            samples_dir=samples_dir,
            step_size=config["mcmc_step_size"],
            min_burn_in=config["mcmc_min_burnin"],
        )

    if use_jastrow:
        jastrow_path = jastrow_dir / f"harmonic_n{n}_d{dim}_omega{omega:.2f}_k{k:.2f}.pkl"
        b_opt, _, _ = load_or_compute_jastrow(
            cache_path=jastrow_path,
            base_wf=slater_wf,
            local_energy_fn=local_energy_no_aug,
            interaction_strength=k,
            initial_b=config["initial_b"],
            normalize=config["jastrow_normalize"],
            force_recompute=False,
            batch_size=config["jastrow_opt_batch_size"],
            max_iterations=config["jastrow_opt_max_iterations"],
            convergence_threshold=config["jastrow_convergence_threshold"],
            num_norm_samples=config["jastrow_num_norm_samples"],
            ess_refresh_threshold=config["jastrow_ess_refresh_threshold"],
            mcmc_refresh_burnin=config["jastrow_mcmc_refresh_burnin"],
            samples_path=slater_path,
        )
        base_wf = JastrowSlaterWavefunction(
            base_wf=slater_wf,
            interaction_strength=k, b=b_opt,
            normalize=config["jastrow_normalize"],
            samples_path=slater_path,
            num_norm_samples=config["jastrow_num_norm_samples"],
        )
        key, subkey = jax.random.split(key)
        ensure_pregenerated_samples_mcmc(
            log_prob_fn=lambda x: 2.0 * base_wf.log_psi(x)[1],
            rng_key=subkey,
            num_particles=n, dim=dim,
            num_samples=config["num_pregenerated"],
            system_type=f"{base_str}_k{k:.2f}_jastrow{b_opt:.2f}",
            samples_dir=samples_dir,
            step_size=config["mcmc_step_size"],
            min_burn_in=config["mcmc_min_burnin"],
            jastrow_params=jastrow_cache_params(config, b_opt),
        )


def _finished_on_volume(config):
    """(finished, run path) for config: finished if its final inference result is on the volume."""
    from vmc.experiments.runner import run_path
    from vmc.wavefunctions.jastrow_optimization import load_jastrow_results

    b_opt = None
    if config.get("use_jastrow", False):
        n, dim = config["num_particles"], config["dim"]
        omega, k = config["omega"], config["interaction_strength"]
        pkl = (_ROOT / "precomputation" / "jastrow_solutions" / f"harmonic_{dim}d"
               / f"harmonic_n{n}_d{dim}_omega{omega:.2f}_k{k:.2f}.pkl")
        b_opt = float(load_jastrow_results(pkl)["b"])
    rel, suffix = run_path(config, b_opt)
    proc = subprocess.run(["modal", "volume", "ls", "vmc-results", f"/results/{rel.as_posix()}"],
                          capture_output=True, text=True)
    return proc.returncode == 0 and f"inference_results{suffix}.txt" in proc.stdout, rel


# ============================================================================
# Local entrypoint
# ============================================================================

@app.local_entrypoint()
def main():
    configs = _all_configs()

    # Generate each system's base samples once.
    seen = set()
    for config in configs:
        use_jastrow = config.get("use_jastrow", False)
        key = (config["num_particles"], config["dim"], config["omega"],
               config["interaction_strength"], use_jastrow)
        if key not in seen:
            n, dim = config["num_particles"], config["dim"]
            base = "Jastrow-Slater" if use_jastrow else "Slater"
            if not _samples_exist_locally(config):
                print(f"Generating {base} samples locally: N={n}, D={dim}")
                _generate_flow_samples(config)
            else:
                print(f"{base} samples already exist locally: N={n}, D={dim}")
            seen.add(key)

    print("Uploading precomputation to volume...")
    # Upload to "/" so the directory lands at /precomputation. Modal copies into an
    # existing remote directory, so targeting "/precomputation" would nest it once it exists.
    subprocess.run(
        ["modal", "volume", "put", "--force", "vmc-results", str(_ROOT / "precomputation"), "/"],
        check=True,
    )
    print("Upload complete.\n")

    # A finished run has its final inference result on the volume; retraining it overwrites that run.
    finished = []
    for c in configs:
        done, rel = _finished_on_volume(c)
        if done:
            finished.append((c, rel))
    if finished:
        print(f"{len(finished)} run(s) already finished on the volume:")
        for _c, rel in finished:
            print(f"  results/{rel.as_posix()}")
        if input(f"Overwrite {len(finished)} finished run(s)? [y/N] ").strip().lower() != "y":
            skip = {id(c) for c, _rel in finished}
            configs = [c for c in configs if id(c) not in skip]
            print(f"Skipping them; {len(configs)} run(s) left to launch.\n")
    if not configs:
        print("Nothing to launch.")
        return

    gpu_counts = sorted({c["num_gpus"] for c in configs})
    unsupported = [g for g in gpu_counts if g not in _remote_fns]
    if unsupported:
        raise ValueError(f"No remote function for num_gpus={unsupported}; supported: {sorted(_remote_fns)}")
    too_large = [g for g in gpu_counts if g > MAX_GPU_BUDGET]
    if too_large:
        raise ValueError(f"num_gpus={too_large} exceeds MAX_GPU_BUDGET={MAX_GPU_BUDGET}; would never be scheduled")

    gpu_str = ", ".join(f"{g}x A100-{'80' if g == 8 else '40'}GB" for g in gpu_counts)
    print(f"Launching {len(configs)} remote training job(s) ({gpu_str}), "
          f"max {MAX_GPU_BUDGET} GPUs in flight...\n")

    # Greedy scheduler: spawn every pending job that fits under MAX_GPU_BUDGET,
    # then wait on the oldest running job to free its GPUs.
    pending       = list(configs)
    running       = []   # list of (config, handle)
    gpu_in_flight = 0
    results       = []
    while pending or running:
        i = 0
        while i < len(pending):
            c = pending[i]
            if gpu_in_flight + c["num_gpus"] <= MAX_GPU_BUDGET:
                print(f"  Spawning  {c['model_name']:25s} N={c['num_particles']:>2} "
                      f"gpus={c['num_gpus']}  ({gpu_in_flight + c['num_gpus']}/{MAX_GPU_BUDGET} in flight)")
                running.append((c, _remote_fns[c["num_gpus"]].spawn(c)))
                gpu_in_flight += c["num_gpus"]
                pending.pop(i)
            else:
                i += 1
        if running:
            c, h = running.pop(0)
            results.append(h.get())
            gpu_in_flight -= c["num_gpus"]

    print("\n" + "=" * 70)
    print("ALL EXPERIMENTS COMPLETE")
    print("=" * 70)
    for r in sorted(results, key=lambda r: (r["model_name"], r["num_particles"])):
        print(f"  {r['model_name']:25s}  N={r['num_particles']}  gpus={r['num_gpus']}  E={r['final_energy']:.6f}  ({r['num_iterations']} iters)")
    print("\nTo download results:")
    print("  python modal/modal_get_results.py")
