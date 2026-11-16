"""Modal inference runner for the FermiNet baseline.

Measures the final energy of runs that modal_run_ferminet.py has already
trained. Edit N_GPU_PAIRS to match the runs to measure, then:
  1. modal run modal/modal_infer_ferminet.py
  2. python modal/modal_get_results.py

Sampling settings go in INFERENCE_OVERRIDES and can be changed without
retraining. The chain count sets the pilot's memory, which runs one FFT per
chain and coordinate.
"""

from pathlib import Path

import modal

_ROOT = Path(__file__).parent.parent

# ============================================================================
# Modal app / image / volume
# ============================================================================

app = modal.App("vmc-ferminet-infer")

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

# (num_particles, num_gpus) pairs, matching the runs to measure. The GPU count
# is part of the run directory name, so it has to match what trained the run.
# The default is the reproducibility check in REPRODUCING.md; the commented
# lines are the paper's runs.
N_GPU_PAIRS = [(4, 1)]
# N_GPU_PAIRS = [(2, 1), (4, 1), (10, 2), (20, 4)]
# N_GPU_PAIRS = [(35, 8)]

# "best" is the lowest-variance checkpoint in the final convergence window, which
# is what the flow runs report; "final" is the wavefunction at the last save.
CHECKPOINT = "best"

INFERENCE_OVERRIDES = {
    "inference_chains_per_device": 128,
    "inference_reliability_factor": 10,
}


def _all_configs():
    """Build one config per N_GPU_PAIRS entry."""
    configs = []
    for n, num_gpus in N_GPU_PAIRS:
        config = config_ferminet.get_config(n, **INFERENCE_OVERRIDES)
        config["num_gpus"] = num_gpus
        config.setdefault("run_prefix", "modal_")
        configs.append(config)
    return configs


# ============================================================================
# Remote inference functions (one per GPU count; Modal requires module-level functions)
# ============================================================================

def _infer_remote_body(config):
    """Run inference on one trained run and return its energy and stderr."""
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

    from baselines.experiments.inference_only import run_inference_for_config
    inference = run_inference_for_config(config, which=CHECKPOINT)
    volume.commit()

    return {
        "num_particles": config["num_particles"],
        "num_gpus":      config.get("num_gpus", 1),
        "energy":        inference["inference_energy"],
        "stderr":        inference["inference_stderr"],
    }


_FUNC_KWARGS = dict(image=image, cpu=8.0, memory=32768, timeout=8 * 3600,
                    volumes={_REMOTE_VOLUME_DIR: volume})

# Same cards as training. The largest allocation is the pilot's autocorrelation
# estimate, which scales as chains x N x dim.
@app.function(gpu="A100-80GB:1", **_FUNC_KWARGS)
def _infer_remote_1gpu(config): return _infer_remote_body(config)

@app.function(gpu="A100-80GB:2", **_FUNC_KWARGS)
def _infer_remote_2gpu(config): return _infer_remote_body(config)

@app.function(gpu="A100-80GB:4", **_FUNC_KWARGS)
def _infer_remote_4gpu(config): return _infer_remote_body(config)

@app.function(gpu="A100-80GB:8", **_FUNC_KWARGS)
def _infer_remote_8gpu(config): return _infer_remote_body(config)

_remote_fns = {1: _infer_remote_1gpu, 2: _infer_remote_2gpu,
               4: _infer_remote_4gpu, 8: _infer_remote_8gpu}


# ============================================================================
# Entry point
# ============================================================================

@app.local_entrypoint()
def main():
    configs = _all_configs()

    print(f"\nMeasuring {len(configs)} trained run(s), checkpoint '{CHECKPOINT}':")
    for config in configs:
        print(f"  N = {config['num_particles']:3d}  {config['num_gpus']} GPU(s)  "
              f"{config['model_name']}_{config['arch_tag']}")

    handles = [_remote_fns[c["num_gpus"]].spawn(c) for c in configs]

    print(f"\n{'='*70}")
    for handle in handles:
        result = handle.get()
        print(f"N = {result['num_particles']:3d}  "
              f"{result['num_gpus']} GPU(s)  "
              f"E = {result['energy']:.6f} +/- {result['stderr']:.2e}")
    print(f"{'='*70}")
    print("\nFetch with: python modal/modal_get_results.py")
