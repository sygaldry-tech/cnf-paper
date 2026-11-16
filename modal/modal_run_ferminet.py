"""Modal training runner for the FermiNet baseline.

Edit N_GPU_PAIRS and OVERRIDES, then:
  1. modal run modal/modal_run_ferminet.py
  2. python modal/modal_get_results.py

Each size is first pretrained on one GPU, with the fitted orbitals cached on the
volume; the training run then loads them and trains to convergence. Measure the
final energies afterwards with modal/modal_infer_ferminet.py.

The baseline samples its own walkers, so no pregenerated samples or local setup
are needed.
"""

from pathlib import Path

import modal

_ROOT = Path(__file__).parent.parent

# ============================================================================
# Modal app / image / volume
# ============================================================================

app = modal.App("vmc-ferminet")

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
    .add_local_dir(
        str(_ROOT / "baselines"),
        "/root/baselines",
        copy=True,
        ignore=["notes", "**/__pycache__", "**/*.pyc"],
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

from baselines.experiments.configs import config_ferminet

# (num_particles, num_gpus) pairs, matching the flow runs at each size. The
# default is the reproducibility check in REPRODUCING.md; the commented lines
# are the paper's runs.
N_GPU_PAIRS = [(4, 1)]
# N_GPU_PAIRS = [(2, 1), (4, 1), (10, 2), (20, 4)]
# N_GPU_PAIRS = [(35, 8)]

OVERRIDES = {}


def _all_configs():
    """Build one config per N_GPU_PAIRS entry."""
    configs = []
    for n, num_gpus in N_GPU_PAIRS:
        config = config_ferminet.get_config(n, **OVERRIDES)
        config["num_gpus"] = num_gpus
        config.setdefault("run_prefix", "modal_")
        configs.append(config)
    return configs


# ============================================================================
# Remote training functions (one per GPU count; Modal requires module-level functions)
# ============================================================================

def _remote_setup():
    """Point precomputation/ and results/ at the volume, enable x64, and set the XLA cache."""
    import sys
    sys.path.insert(0, "/root")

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


def _pretrain_remote_body(config):
    """Pretrain one config's orbitals and return a summary."""
    _remote_setup()

    from baselines.experiments.runner_ferminet import pretrain_ferminet
    info = pretrain_ferminet(config)
    volume.commit()

    return {
        "num_particles": config["num_particles"],
        "iterations":    len(info["pretrain_losses"]),
        "time_s":        info["pretrain_time_s"],
        "cached":        info["pretrain_cached"],
    }


def _run_remote_body(config):
    """Train one config and return a summary."""
    _remote_setup()

    from baselines.experiments.runner_ferminet import run_ferminet_experiment
    wf, energies, variances, _ = run_ferminet_experiment(config)
    volume.commit()

    return {
        "model_name":     config["model_name"],
        "num_particles":  config["num_particles"],
        "num_gpus":       config.get("num_gpus", 1),
        "final_energy":   float(energies[-1]),
        "num_iterations": len(energies),
    }


_FUNC_KWARGS = dict(image=image, cpu=8.0, memory=32768, timeout=8 * 3600,
                    volumes={_REMOTE_VOLUME_DIR: volume})

# 80GB cards: MinSR holds O (batch_size x num_params) plus a centered copy, about
# 13 GiB each at ~500k parameters and batch 4096. compute_grads_and_energy gathers
# the sharded Jacobian onto one device, so extra GPUs do not reduce this.
@app.function(gpu="A100-80GB:1", **_FUNC_KWARGS)
def _run_remote_1gpu(config): return _run_remote_body(config)

@app.function(gpu="A100-80GB:2", **_FUNC_KWARGS)
def _run_remote_2gpu(config): return _run_remote_body(config)

@app.function(gpu="A100-80GB:4", **_FUNC_KWARGS)
def _run_remote_4gpu(config): return _run_remote_body(config)

@app.function(gpu="A100-80GB:8", **_FUNC_KWARGS)
def _run_remote_8gpu(config): return _run_remote_body(config)

_remote_fns = {1: _run_remote_1gpu, 2: _run_remote_2gpu, 4: _run_remote_4gpu, 8: _run_remote_8gpu}


# Pretraining always uses one card: it is host-bound, and its cache key omits
# num_gpus, so a multi-GPU training run loads the entry written here. Its memory
# limit is activations for the whole batch on one device (no MinSR, no O).
@app.function(gpu="A100-40GB:1", **_FUNC_KWARGS)
def _pretrain_remote(config): return _pretrain_remote_body(config)


# ============================================================================
# Entry point
# ============================================================================

def _finished_on_volume(config):
    """(finished, run path) for config: finished if its inference result is on the volume."""
    import subprocess
    from baselines.experiments.runner_ferminet import run_path

    rel = run_path(config)
    proc = subprocess.run(["modal", "volume", "ls", "vmc-results", f"/results/{rel.as_posix()}"],
                          capture_output=True, text=True)
    return proc.returncode == 0 and "inference_results.txt" in proc.stdout, rel


@app.local_entrypoint()
def main():
    configs = _all_configs()

    # Retraining a measured run overwrites checkpoint.pkl and drops its inference
    # energy until modal_infer_ferminet.py is rerun.
    finished = [(c, rel) for c in configs for done, rel in [_finished_on_volume(c)] if done]
    if finished:
        print(f"{len(finished)} run(s) already trained and measured on the volume:")
        for _c, rel in finished:
            print(f"  results/{rel.as_posix()}")
        if input(f"Overwrite {len(finished)} finished run(s)? [y/N] ").strip().lower() != "y":
            skip = {id(c) for c, _rel in finished}
            configs = [c for c in configs if id(c) not in skip]
    if not configs:
        print("Nothing to launch.")
        return

    print(f"\nDispatching {len(configs)} FermiNet run(s):")
    for config in configs:
        print(f"  N = {config['num_particles']:3d}  {config['num_gpus']} GPU(s)  "
              f"{config['model_name']}_{config['arch_tag']}")

    # Pretrain and wait: the training runs load the cache entries written here.
    print("\nPretraining:")
    for result in _pretrain_remote.map(configs, order_outputs=True):
        print(f"  N = {result['num_particles']:3d}  "
              f"{result['iterations']:4d} iterations  "
              f"{result['time_s']:7.1f}s"
              f"{'  (cached)' if result['cached'] else ''}")

    handles = [_remote_fns[c["num_gpus"]].spawn(c) for c in configs]

    print(f"\n{'='*70}")
    for handle in handles:
        result = handle.get()
        print(f"N = {result['num_particles']:3d}  "
              f"{result['num_gpus']} GPU(s)  "
              f"E = {result['final_energy']:.6f}  "
              f"({result['num_iterations']} iterations)")
    print(f"{'='*70}")
    print("\nFetch with: python modal/modal_get_results.py")
