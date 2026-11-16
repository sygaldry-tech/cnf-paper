"""Modal GPU scaling benchmark: iteration time vs GPU count for several N.

Runs NUM_WARMUP_ITERS + NUM_TIMING_ITERS training iterations through
run_experiment with NUM_ODE_STEPS fixed ODE steps, and reports the median of
the timed iterations. 16 and 32 GPUs run multi-node via
modal.experimental.clustered. Results are cached in CACHE_FILE; only missing
points are run.

Usage:
  modal run modal/modal_scaling.py
"""

import json
import subprocess
from pathlib import Path

import modal
import modal.experimental

_ROOT = Path(__file__).parent.parent

# ============================================================================
# Modal app / image / volume
# ============================================================================

app = modal.App("vmc-scaling")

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
# Configuration
# ============================================================================

from vmc.experiments.configs import config_pair_deep_sets as config_module

ARCH_OVERRIDES = {
    "hidden_dim": 32,
    "num_hidden_layers": 4,
    "pair_hidden_dim": 16,
    "pair_num_hidden_layers": 4,
}

# N -> GPU counts to time.
N_GPU_SCALING = {
    4:  [1, 2, 4, 8],
    8:  [1, 2, 4, 8, 16],
    16: [1, 2, 4, 8, 16, 32],
    24: [2, 4, 8, 16, 32],
    32: [4, 8, 16, 32],
}

NUM_WARMUP_ITERS = 2   # discarded (JIT compile and buffer warmup)
NUM_TIMING_ITERS = 10  # timed iterations

BATCH_SIZE = 2**12
NUM_ODE_STEPS = 10     # fixed ODE steps (replaces the adaptive solver)
PLOT_SPREAD = False    # if True, show min/max error bars on the timing plot

# Output
SCALING_DIR = Path(__file__).parent.parent / "results" / "harmonic_3d" / "scaling"
CACHE_FILE  = SCALING_DIR / f"gpu_scaling_results_ode{NUM_ODE_STEPS}.json"


def _make_config(n, num_gpus):
    """Build the benchmark config for N particles on num_gpus GPUs."""
    return config_module.get_config(n, num_gpus=num_gpus, **ARCH_OVERRIDES, **{
        "run_prefix"                      : "",
        "results_subdir"                  : "harmonic_3d/scaling",
        "num_iterations"                  : NUM_WARMUP_ITERS + NUM_TIMING_ITERS,
        "cnf_fixed_steps"                 : NUM_ODE_STEPS,
        "run_inference"                   : False,
        "num_pregenerated"                : BATCH_SIZE,
        "save_every"                      : NUM_WARMUP_ITERS + NUM_TIMING_ITERS,
        # Exceeds the iteration count, so convergence never stops the run early.
        "convergence_required_consecutive": NUM_WARMUP_ITERS + NUM_TIMING_ITERS + 1,
        "use_jastrow"                     : False,
        "sample_chunk_size"               : 2**7,
        # Timing is k-independent, so fix k rather than follow config_shared.
        "interaction_strength"            : 1.0,
    })


# ============================================================================
# Local sample generation
# ============================================================================

def _samples_exist_locally(config) -> bool:
    """True if the local Slater base-sample cache exists and is large enough."""
    import json
    n, dim, omega = config["num_particles"], config["dim"], config["omega"]
    meta = (_ROOT / "precomputation" / "pregenerated_samples"
            / f"harmonic_{dim}d/slater_mcmc_n{n}_d{dim}_omega{omega:.2f}"
            / f"mcmc_base_samples_n{n}_d{dim}.meta")
    if not meta.exists():
        return False
    with open(meta) as f:
        return json.load(f).get("num_samples", 0) >= config["num_pregenerated"]


def _generate_samples_locally(config):
    """Generate the Slater base-sample cache for config locally."""
    import jax
    jax.config.update("jax_enable_x64", True)
    from vmc.utils import ensure_pregenerated_samples_mcmc
    from vmc.wavefunctions import SlaterWavefunction, harmonic_oscillator_3d

    n, dim, omega = config["num_particles"], config["dim"], config["omega"]
    slater_wf = SlaterWavefunction(
        harmonic_oscillator_3d(num_orbitals=n, omega=omega), num_particles=n, dim=dim
    )
    _, subkey = jax.random.split(jax.random.PRNGKey(config["seed"]))
    ensure_pregenerated_samples_mcmc(
        log_prob_fn=lambda x: 2.0 * slater_wf.log_psi(x)[1],
        rng_key=subkey,
        num_particles=n, dim=dim,
        num_samples=config["num_pregenerated"],
        system_type=f"harmonic_{dim}d/slater_mcmc_n{n}_d{dim}_omega{omega:.2f}",
        samples_dir=_ROOT / "precomputation" / "pregenerated_samples",
        step_size=config["mcmc_step_size"],
        min_burn_in=config["mcmc_min_burnin"],
    )


# ============================================================================
# Remote benchmark body
# ============================================================================

def _run_scaling_body(config):
    """Run the benchmark training loop and return the timed iteration times and median."""
    import sys
    from pathlib import Path
    sys.path.insert(0, "/root")

    for name in ["precomputation", "results"]:
        src = Path("/root") / name
        dst = Path(_REMOTE_VOLUME_DIR) / name
        dst.mkdir(parents=True, exist_ok=True)
        if not src.exists():
            src.symlink_to(dst)

    import jax
    jax.config.update("jax_enable_x64", True)
    print(f"JAX devices: {jax.devices()}")

    # Workaround for JAX 0.9.1: in distributed mode the cached _get_out_shardings
    # receives an unhashable list argument. Unwrap the cache.
    if jax.process_count() > 1:
        import jax._src.pmap as _pmap
        fn = getattr(_pmap, '_get_out_shardings', None)
        if fn is not None and hasattr(fn, '__wrapped__'):
            _pmap._get_out_shardings = fn.__wrapped__

    from vmc.experiments.runner import run_experiment
    _, _, _, iteration_times = run_experiment(config)

    volume.commit()

    import numpy as np
    timing = iteration_times[NUM_WARMUP_ITERS:]
    return {
        "n"          : config["num_particles"],
        "num_gpus"   : config.get("num_gpus", 1),
        "times"      : timing,
        "median_time": float(np.median(timing)),
    }


# ============================================================================
# One Modal function per GPU count (Modal requires module-level functions).
# 16 and 32 GPUs are clusters of 8-GPU containers joined by jax.distributed;
# only rank 0 returns a result.
# ============================================================================

_FUNC_KWARGS = dict(image=image, cpu=4.0, memory=20480, timeout=3600,
                    volumes={_REMOTE_VOLUME_DIR: volume})

@app.function(gpu="A100-40GB:1", **_FUNC_KWARGS)
def _run_1gpu(config): return _run_scaling_body(config)

@app.function(gpu="A100-40GB:2", **_FUNC_KWARGS)
def _run_2gpu(config): return _run_scaling_body(config)

@app.function(gpu="A100-40GB:4", **_FUNC_KWARGS)
def _run_4gpu(config): return _run_scaling_body(config)

@app.function(gpu="A100-40GB:8", **_FUNC_KWARGS)
def _run_8gpu(config): return _run_scaling_body(config)

@app.function(gpu="A100-40GB:8", **_FUNC_KWARGS)
@modal.experimental.clustered(size=2)
def _run_16gpu(config):
    import modal
    cluster_info = modal.experimental.get_cluster_info()
    import jax
    jax.distributed.initialize(
        coordinator_address=f"{cluster_info.container_ipv4_ips[0]}:1234",
        num_processes=2,
        process_id=cluster_info.rank,
    )
    result = _run_scaling_body(config)
    return result if cluster_info.rank == 0 else None

@app.function(gpu="A100-40GB:8", **_FUNC_KWARGS)
@modal.experimental.clustered(size=4)
def _run_32gpu(config):
    import modal
    cluster_info = modal.experimental.get_cluster_info()
    import jax
    jax.distributed.initialize(
        coordinator_address=f"{cluster_info.container_ipv4_ips[0]}:1234",
        num_processes=4,
        process_id=cluster_info.rank,
    )
    result = _run_scaling_body(config)
    return result if cluster_info.rank == 0 else None

_remote_fns = {1: _run_1gpu, 2: _run_2gpu, 4: _run_4gpu, 8: _run_8gpu, 16: _run_16gpu, 32: _run_32gpu}


# ============================================================================
# Local entrypoint
# ============================================================================

@app.local_entrypoint()
def main():
    import numpy as np
    import matplotlib.pyplot as plt

    def _key(n, k): return f"{n}_{k}"

    cache = {}
    if CACHE_FILE.exists():
        with open(CACHE_FILE) as f:
            cache = json.load(f)

    all_pairs = [(n, k) for n, gpus in N_GPU_SCALING.items() for k in gpus]
    to_run    = [(n, k) for n, k in all_pairs if _key(n, k) not in cache]

    for n, k in all_pairs:
        if _key(n, k) in cache:
            r = cache[_key(n, k)]
            times = r.get("times", [])
            if times and PLOT_SPREAD:
                print(f"  [cache] N={n:>2}, gpus={k}: median={r['median_time']:.3f}s  min={np.min(times):.3f}s  max={np.max(times):.3f}s")
            else:
                print(f"  [cache] N={n:>2}, gpus={k}: median={r['median_time']:.3f}s")

    # Always generate samples for all N values (regardless of cache state).
    seen_systems = set()
    for n, k in all_pairs:
        if n not in seen_systems:
            config = _make_config(n, k)
            if not _samples_exist_locally(config):
                print(f"Generating samples locally: N={n} ...")
                _generate_samples_locally(config)
            else:
                print(f"Samples already exist locally: N={n}")
            seen_systems.add(n)

    if to_run:
        print("Uploading precomputation to volume ...")
        # Upload to "/" so the directory lands at /precomputation. Modal copies into
        # an existing remote directory, so targeting "/precomputation" would nest it.
        subprocess.run(
            ["modal", "volume", "put", "--force", "vmc-results", str(_ROOT / "precomputation"), "/"],
            check=True,
        )
        print("Upload complete.\n")

        MAX_GPU_BUDGET = 32
        gpu_counts = sorted({k for _, k in to_run})
        unsupported = [g for g in gpu_counts if g not in _remote_fns]
        if unsupported:
            raise ValueError(f"No remote function for num_gpus={unsupported}; supported: {sorted(_remote_fns)}")
        too_large = [g for g in gpu_counts if g > MAX_GPU_BUDGET]
        if too_large:
            raise ValueError(f"num_gpus={too_large} exceeds MAX_GPU_BUDGET={MAX_GPU_BUDGET}; would never be scheduled")

        print(f"\nDispatching {len(to_run)} job(s) (max {MAX_GPU_BUDGET} GPUs in flight) ...")
        configs       = {(n, k): _make_config(n, k) for n, k in to_run}
        pending       = list(to_run)
        running       = []   # list of (n, k, handle)
        gpu_in_flight = 0
        SCALING_DIR.mkdir(parents=True, exist_ok=True)

        MULTINODE_THRESHOLD = 8  # jobs with more GPUs than this use clustered containers

        while pending or running:
            # Greedily spawn jobs that fit within the budget. A multi-node job
            # runs alone: nothing else is spawned alongside it.
            multinode_in_flight = any(rk > MULTINODE_THRESHOLD for _, rk, _ in running)
            i = 0
            while i < len(pending):
                n, k = pending[i]
                this_is_multinode = k > MULTINODE_THRESHOLD
                if (gpu_in_flight + k <= MAX_GPU_BUDGET
                        and not multinode_in_flight
                        and not (this_is_multinode and running)):
                    print(f"  Spawning  N={n:>2}, gpus={k:>2}  ({gpu_in_flight + k}/{MAX_GPU_BUDGET} GPUs in flight)")
                    running.append((n, k, _remote_fns[k].spawn(configs[(n, k)])))
                    gpu_in_flight += k
                    multinode_in_flight = this_is_multinode
                    pending.pop(i)
                else:
                    i += 1

            # Wait for the oldest running job, then try to spawn more.
            if running:
                n, k, h = running.pop(0)
                r = h.get()
                gpu_in_flight -= k
                print(f"  Completed N={r['n']:>2}, gpus={r['num_gpus']:>2}: median={r['median_time']:.3f}s")
                cache[_key(n, k)] = r
                with open(CACHE_FILE, "w") as f:
                    json.dump(cache, f, indent=2)

        print(f"\nCache saved to {CACHE_FILE}")

    if not cache:
        print("No results.")
        return

    all_ns   = sorted(N_GPU_SCALING.keys())
    all_gpus = sorted({k for gpus in N_GPU_SCALING.values() for k in gpus})
    cmap     = plt.get_cmap("tab10")
    colors   = {n: cmap(i) for i, n in enumerate(all_ns)}

    points = {n: {} for n in all_ns}
    for n in all_ns:
        for k in N_GPU_SCALING[n]:
            entry = cache.get(_key(n, k))
            if entry:
                points[n][k] = entry["median_time"]

    fig, ax = plt.subplots(figsize=(3.5, 3.0))

    for n in all_ns:
        if not points[n]:
            continue
        gs = sorted(points[n])
        ts = [points[n][g] for g in gs]
        ax.plot(gs, ts, marker="o", markersize=3, linewidth=1.0, color=colors[n], label=f"N={n}", zorder=3)
        if PLOT_SPREAD:
            t_min = [np.min(cache[_key(n, g)]["times"]) for g in gs]
            t_max = [np.max(cache[_key(n, g)]["times"]) for g in gs]
            ax.errorbar(gs, ts,
                        yerr=[np.subtract(ts, t_min), np.subtract(t_max, ts)],
                        fmt="none", color=colors[n], alpha=0.7, capsize=4, zorder=2)

    # Dashed grey weak-scaling lines from (N, K) to (2N, 2K); horizontal is ideal.
    for n in all_ns:
        n2 = n * 2
        if n2 not in points:
            continue
        for k in N_GPU_SCALING.get(n, []):
            k2 = k * 2
            t1 = points[n].get(k)
            t2 = points[n2].get(k2)
            if t1 is None or t2 is None:
                continue
            ax.plot([k, k2], [t1, t2], color="grey", linestyle="--",
                    linewidth=1.0, alpha=0.6, zorder=2)

    ax.set_xlabel("Number of GPUs", fontsize=8)
    ax.set_ylabel("Median iteration time (s)", fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(all_gpus)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.get_yaxis().set_major_formatter(plt.ScalarFormatter())
    ax.tick_params(labelsize=7)
    ax.legend(title="System size", title_fontsize=7, fontsize=7, loc='lower left')
    ax.grid(True, alpha=0.3)
    ylo, yhi = ax.get_ylim()
    ax.set_ylim(bottom=ylo * 0.7)
    fig.tight_layout()

    SCALING_DIR.mkdir(parents=True, exist_ok=True)
    out = SCALING_DIR / f"gpu_scaling_ode{NUM_ODE_STEPS}.pdf"
    fig.savefig(out, bbox_inches='tight')
    print(f"\nPlot saved to {out}")
