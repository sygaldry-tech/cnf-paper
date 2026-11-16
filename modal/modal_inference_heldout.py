"""Modal held-out inference: measure trained flow runs on base samples unseen in training.

Phase 1 generates each needed held-out cache (one per system and base, see
vmc/experiments/inference_heldout.py) on 4x A100 and waits for all of them.
Phase 2 then runs one inference job per trained run; these only read the
caches, so no two containers write the same file. Both phases cap GPUs in
flight at MAX_GPU_BUDGET.

Run directories are read from the local results tree, which is canonical: each
run's checkpoint and model are uploaded to the volume before any job starts, and
only the inference_heldout files are downloaded at the end.
  modal run modal/modal_inference_heldout.py
"""

import pickle
import re
import subprocess
from pathlib import Path

import modal

_ROOT = Path(__file__).parent.parent

# ============================================================================
# Modal app / image / volume
# ============================================================================

app = modal.App("vmc-heldout-inference")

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
# Runs to measure
# ============================================================================

# Max total GPUs in flight at once, in each phase.
MAX_GPU_BUDGET = 16

# True: rerun inference for every requested run. False: skip runs whose
# inference_heldout result is already local or on the volume.
RECOMPUTE_INFERENCE = False

# GPUs per held-out cache generation container.
GENERATE_GPUS = 4

# Held-out caches are flushed and committed every CHECKPOINT_SAMPLES samples, so
# a rerun after a failed generation job resumes rather than restarting.
CHECKPOINT_SAMPLES = 2 ** 16

# (num_particles, num_gpus) of the runs to measure. The default is the
# reproducibility check in REPRODUCING.md; the commented line is the paper's runs.
SYSTEMS = [(4, 1)]
# SYSTEMS = [(2, 1), (4, 1), (10, 2), (20, 4), (35, 8)]

# (model_name, use_jastrow) measured at every N not in MODEL_SUBSET.
MODELS = [
    ("deep_sets_cnf",               False),
    ("pair_deep_sets_cnf",          False),
    ("pair_deep_sets_gradient_cnf", False),
    ("ferminet_vf_cnf",             False),
    ("pair_deep_sets_gradient_cnf", True),
]

# N -> the (model_name, use_jastrow) pairs trained at that N.
MODEL_SUBSET = {
    20: [("pair_deep_sets_gradient_cnf", True)],
    35: [("pair_deep_sets_gradient_cnf", True)],
}

RUN_PREFIX = "modal_"
DIM = 3

# ============================================================================
# Remote functions (one per GPU count; Modal requires module-level functions)
# ============================================================================


def _remote_setup():
    """Point precomputation/ and results/ at the volume and enable the XLA cache."""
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
    cache_dir = Path(_REMOTE_VOLUME_DIR) / "xla_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cc.set_cache_dir(str(cache_dir))
    print(f"JAX devices: {jax.devices()}")


def _generate_body(config, num_samples):
    _remote_setup()
    from vmc.experiments.inference_heldout import ensure_heldout_samples
    path = ensure_heldout_samples(config, num_samples=num_samples,
                                  checkpoint_every=CHECKPOINT_SAMPLES,
                                  checkpoint_callback=volume.commit)
    volume.commit()
    return str(path)


def _infer_body(run_rel):
    _remote_setup()
    from vmc.experiments.inference_heldout import run_heldout_inference
    result = run_heldout_inference(Path("/root/results") / run_rel)
    volume.commit()
    return result


_FUNC_KWARGS = dict(image=image, cpu=4.0, memory=20480, timeout=4 * 3600,
                    volumes={_REMOTE_VOLUME_DIR: volume})


@app.function(gpu=f"A100-40GB:{GENERATE_GPUS}", **_FUNC_KWARGS)
def _generate_remote(config, num_samples): return _generate_body(config, num_samples)


@app.function(gpu="A100-40GB:1", **_FUNC_KWARGS)
def _infer_remote_1gpu(run_rel): return _infer_body(run_rel)


@app.function(gpu="A100-40GB:2", **_FUNC_KWARGS)
def _infer_remote_2gpu(run_rel): return _infer_body(run_rel)


@app.function(gpu="A100-40GB:4", **_FUNC_KWARGS)
def _infer_remote_4gpu(run_rel): return _infer_body(run_rel)


@app.function(gpu="A100-80GB:8", **_FUNC_KWARGS)
def _infer_remote_8gpu(run_rel): return _infer_body(run_rel)


_infer_fns = {1: _infer_remote_1gpu, 2: _infer_remote_2gpu, 4: _infer_remote_4gpu, 8: _infer_remote_8gpu}

# ============================================================================
# Local helpers
# ============================================================================


def _find_run_dir(system_dir, model_name, use_jastrow, num_gpus):
    """The single run directory for a model, matching base and GPU suffix."""
    if num_gpus > 1:
        gpu_ok = lambda name: name.endswith(f"_gpu{num_gpus}")
    else:
        gpu_ok = lambda name: not re.search(r"_gpu\d+$", name)
    stem = f"{RUN_PREFIX}{model_name}"
    if use_jastrow:
        matches = [p for p in sorted(system_dir.glob(f"{stem}_jastrow*")) if gpu_ok(p.name)]
    else:
        matches = [p for p in sorted(system_dir.glob(f"{stem}_*"))
                   if "_jastrow" not in p.name and gpu_ok(p.name)]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one run for {model_name} (jastrow={use_jastrow}, gpus={num_gpus}) "
            f"in {system_dir}, found {[p.name for p in matches]}"
        )
    return matches[0]


def _load_runs():
    """[(run_rel, config)] for every requested run, read from the local results tree."""
    results_dir = _ROOT / "results"
    runs = []
    for n, num_gpus in SYSTEMS:
        system_dir = results_dir / f"harmonic_{DIM}d" / f"harmonic_n{n}_d{DIM}_omega1_k1"
        for model_name, use_jastrow in MODEL_SUBSET.get(n, MODELS):
            run_dir = _find_run_dir(system_dir, model_name, use_jastrow, num_gpus)
            ckpts = list(run_dir.glob("checkpoint*.pkl"))
            if len(ckpts) != 1:
                raise FileNotFoundError(f"Expected one checkpoint*.pkl in {run_dir}")
            with open(ckpts[0], "rb") as f:
                config = dict(pickle.load(f)["config"])
            if config.get("num_gpus", 1) != num_gpus:
                raise ValueError(f"{run_dir.name} has num_gpus={config.get('num_gpus')}, expected {num_gpus}")
            runs.append((str(run_dir.relative_to(results_dir)), config))
    return runs


def _volume_put(local_rel):
    """Upload one file under _ROOT to the same path on the volume, overwriting."""
    subprocess.run(
        ["modal", "volume", "put", "--force", "vmc-results", str(_ROOT / local_rel), f"/{local_rel}"],
        check=True,
    )


def _jastrow_pkl_rel(config):
    n, dim = config["num_particles"], config["dim"]
    omega, k = config["omega"], config["interaction_strength"]
    return (f"precomputation/jastrow_solutions/harmonic_{dim}d/"
            f"harmonic_n{n}_d{dim}_omega{omega:.2f}_k{k:.2f}.pkl")


def _schedule(jobs, spawn, label):
    """Run jobs under MAX_GPU_BUDGET. jobs: [(name, num_gpus, args)].

    Returns:
        {name: result or the raised exception}
    """
    pending = list(jobs)
    running = []   # (name, num_gpus, handle)
    in_flight = 0
    out = {}
    while pending or running:
        i = 0
        while i < len(pending):
            name, gpus, args = pending[i]
            if in_flight + gpus <= MAX_GPU_BUDGET:
                print(f"  [{label}] spawn {name}  gpus={gpus}  ({in_flight + gpus}/{MAX_GPU_BUDGET} in flight)")
                running.append((name, gpus, spawn(gpus, *args)))
                in_flight += gpus
                pending.pop(i)
            else:
                i += 1
        if running:
            name, gpus, h = running.pop(0)
            try:
                out[name] = h.get()
                print(f"  [{label}] done  {name}")
            except Exception as e:
                out[name] = e
                print(f"  [{label}] FAILED {name}: {e!r}")
            in_flight -= gpus
    return out


# ============================================================================
# Local entrypoint
# ============================================================================


@app.local_entrypoint()
def main():
    runs = _load_runs()
    print(f"{len(runs)} run(s) to measure:")
    for run_rel, _ in runs:
        print(f"  {run_rel}")

    gpu_counts = sorted({c.get("num_gpus", 1) for _, c in runs})
    unsupported = [g for g in gpu_counts if g not in _infer_fns]
    if unsupported:
        raise ValueError(f"No remote function for num_gpus={unsupported}; supported: {sorted(_infer_fns)}")
    too_large = [g for g in gpu_counts + [GENERATE_GPUS] if g > MAX_GPU_BUDGET]
    if too_large:
        raise ValueError(f"num_gpus={too_large} exceeds MAX_GPU_BUDGET={MAX_GPU_BUDGET}")

    # One cache per (system, base), sized for the largest inference pass that reads it.
    caches = {}
    for run_rel, config in runs:
        key = (config["num_particles"], config["omega"], config["interaction_strength"],
               config.get("use_jastrow", False))
        num = config["batch_size"] * config.get("inference_num_batches", 25)
        if key not in caches or num > caches[key][1]:
            caches[key] = (config, num)

    # The local tree is canonical: upload each needed Jastrow .pkl and each run's
    # checkpoint and model to their exact volume paths, overwriting.
    for (n, _omega, _k, use_jastrow), (config, _num) in caches.items():
        if not use_jastrow:
            continue
        rel = _jastrow_pkl_rel(config)
        if not (_ROOT / rel).exists():
            raise FileNotFoundError(f"No local Jastrow cache {rel}")
        print(f"Uploading {rel}")
        _volume_put(rel)
    for run_rel, _config in runs:
        run_dir = _ROOT / "results" / run_rel
        suffix = next(run_dir.glob("checkpoint*.pkl")).stem.removeprefix("checkpoint")
        for name in (f"checkpoint{suffix}.pkl", f"model{suffix}.eqx"):
            if not (run_dir / name).exists():
                raise FileNotFoundError(f"No local {name} in {run_dir}")
            print(f"Uploading results/{run_rel}/{name}")
            _volume_put(f"results/{run_rel}/{name}")

    print(f"\nPhase 1: {len(caches)} held-out cache(s) on {GENERATE_GPUS}x A100-40GB")
    gen_jobs = [
        (f"N={n} {'jastrow' if j else 'slater'}", GENERATE_GPUS, (config, num))
        for (n, _o, _k, j), (config, num) in caches.items()
    ]
    gen = _schedule(gen_jobs, lambda gpus, *a: _generate_remote.spawn(*a), "generate")
    failed = [name for name, r in gen.items() if isinstance(r, Exception)]
    if failed:
        raise RuntimeError(f"Held-out generation failed for {failed}; no inference launched.")

    # Download each held-out cache's files; never overwrites a local file.
    import jax
    jax.config.update("jax_enable_x64", True)
    from vmc.experiments.inference_heldout import _SEED_FILE, heldout_samples_path, load_b_opt
    for config, _num in caches.values():
        dat = heldout_samples_path(config, load_b_opt(config))
        for local in (dat, dat.with_suffix(".meta"), dat.parent / _SEED_FILE):
            rel = local.relative_to(_ROOT)
            if local.exists():
                print(f"  exists locally, skipped: {rel}")
                continue
            local.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["modal", "volume", "get", "vmc-results", f"/{rel}", str(local)],
                check=True,
            )

    # Unless RECOMPUTE_INFERENCE, a run is done if its result is local, or on the
    # volume (then downloaded).
    def _result_files(run_rel):
        run_dir = _ROOT / "results" / run_rel
        suffix = next(run_dir.glob("checkpoint*.pkl")).stem.removeprefix("checkpoint")
        return [run_dir / f"inference_heldout{suffix}.pkl", run_dir / f"inference_heldout{suffix}.txt"]

    def _download_result(run_rel):
        for local in _result_files(run_rel):
            proc = subprocess.run(
                ["modal", "volume", "get", "--force", "vmc-results",
                 f"/{local.relative_to(_ROOT)}", str(local)],
            )
            if proc.returncode != 0:
                return False
        return True

    todo = []
    for run_rel, config in runs:
        if RECOMPUTE_INFERENCE:
            todo.append((run_rel, config))
        elif _result_files(run_rel)[0].exists():
            print(f"  [infer] done locally, skipped: {run_rel}")
        elif _download_result(run_rel):
            print(f"  [infer] done on volume, downloaded: {run_rel}")
        else:
            todo.append((run_rel, config))

    print(f"\nPhase 2: {len(todo)} inference job(s)")
    inf_jobs = [(run_rel, config.get("num_gpus", 1), (run_rel,)) for run_rel, config in todo]
    inf = _schedule(inf_jobs, lambda gpus, *a: _infer_fns[gpus].spawn(*a), "infer")

    for run_rel, _ in todo:
        if not isinstance(inf[run_rel], Exception):
            _download_result(run_rel)

    print("\n" + "=" * 70)
    print("HELD-OUT INFERENCE")
    print("=" * 70)
    for run_rel, _ in runs:
        r = inf.get(run_rel)
        if r is None:
            with open(_result_files(run_rel)[0], "rb") as f:
                r = pickle.load(f)
        if isinstance(r, Exception):
            print(f"  FAILED  {run_rel}: {r!r}")
        else:
            print(f"  {run_rel}\n      E = {r['inference_energy']:.6f} +/- {r['inference_stderr']:.2e}")
