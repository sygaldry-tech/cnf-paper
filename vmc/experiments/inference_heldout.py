"""Measure trained flow runs on held-out base samples, never drawn during training.

Each base (Slater, or Jastrow-Slater at the trained b) gets one held-out cache
per system, at the training cache's system_type plus "_heldout", generated from
heldout_seed. ensure_heldout_samples generates it; run_heldout_inference only
reads it, so many runs can share one cache without racing. Results go beside
the run as inference_heldout{suffix}.pkl and .txt.

Usage (one run, local):
    python -m vmc.experiments.inference_heldout <run_dir> [--num-gpus K] [--generate]
"""

import argparse
import json
import pickle
from pathlib import Path

import equinox as eqx
import jax

from vmc.experiments.configs.config_shared import SHARED
from vmc.experiments.runner import (
    _PRECOMPUTE_DIR,
    base_system_type,
    build_flow,
    flow_local_energy,
    jastrow_cache_params,
    run_flow_inference,
)
from vmc.utils import PregeneratedSampler, ensure_pregenerated_samples_mcmc
from vmc.wavefunctions import JastrowSlaterWavefunction, SlaterWavefunction, harmonic_oscillator_3d
from vmc.wavefunctions.jastrow_optimization import load_jastrow_results

HELDOUT_TAG = "_heldout"
_SAMPLES_DIR = _PRECOMPUTE_DIR / "pregenerated_samples"
_SEED_FILE = "heldout_seed.json"


def heldout_seed(config):
    """heldout_seed from config, else the SHARED default; must differ from the training seed."""
    seed = config.get("heldout_seed", SHARED["heldout_seed"])
    if seed == config["seed"]:
        raise ValueError(f"heldout_seed {seed} equals the training seed")
    return seed


def num_heldout_samples(config):
    return config["batch_size"] * config.get("inference_num_batches", 25)


def load_b_opt(config):
    """Trained Jastrow b from its cache, or None for a Slater base. Never optimizes."""
    if not config.get("use_jastrow", False):
        return None
    n, dim = config["num_particles"], config["dim"]
    omega, k = config["omega"], config["interaction_strength"]
    path = (_PRECOMPUTE_DIR / "jastrow_solutions" / f"harmonic_{dim}d"
            / f"harmonic_n{n}_d{dim}_omega{omega:.2f}_k{k:.2f}.pkl")
    if not path.exists():
        raise FileNotFoundError(f"No Jastrow cache at {path}; held-out samples need the trained b.")
    return float(load_jastrow_results(path)["b"])


def build_base_wf(config, b_opt):
    n, dim = config["num_particles"], config["dim"]
    slater_wf = SlaterWavefunction(
        harmonic_oscillator_3d(num_orbitals=n, omega=config["omega"]), num_particles=n, dim=dim
    )
    if b_opt is None:
        return slater_wf
    if config["jastrow_normalize"]:
        raise NotImplementedError("jastrow_normalize=True needs the Slater training cache")
    return JastrowSlaterWavefunction(
        base_wf=slater_wf,
        interaction_strength=config["interaction_strength"],
        b=b_opt,
        normalize=False,
        samples_path=None,
        num_norm_samples=config["jastrow_num_norm_samples"],
    )


def heldout_samples_path(config, b_opt):
    n, dim = config["num_particles"], config["dim"]
    system_type = base_system_type(config, b_opt) + HELDOUT_TAG
    return _SAMPLES_DIR / system_type / f"mcmc_base_samples_n{n}_d{dim}.dat"


def _check_seed_file(path, seed):
    seed_path = path.parent / _SEED_FILE
    if seed_path.exists():
        recorded = json.loads(seed_path.read_text())["heldout_seed"]
        if recorded != seed:
            raise ValueError(f"{path.parent} was generated with heldout_seed={recorded}, not {seed}")


def ensure_heldout_samples(config, num_samples=None, checkpoint_every=0, checkpoint_callback=None):
    """Generate or extend the held-out cache for config's base. Returns its .dat path.

    Args:
        config: a flow run config; only system, base, and MCMC keys are read
        num_samples: cache size; defaults to batch_size * inference_num_batches
        checkpoint_every, checkpoint_callback: passed to
            ensure_pregenerated_samples_mcmc; > 0 persists progress so an
            interrupted run resumes
    """
    b_opt = load_b_opt(config)
    base_wf = build_base_wf(config, b_opt)
    seed = heldout_seed(config)
    path = heldout_samples_path(config, b_opt)
    _check_seed_file(path, seed)
    # Distinct streams for the two bases at one system.
    key = jax.random.fold_in(jax.random.PRNGKey(seed), 0 if b_opt is None else 1)
    out = ensure_pregenerated_samples_mcmc(
        log_prob_fn=lambda x: 2.0 * base_wf.log_psi(x)[1],
        rng_key=key,
        num_particles=config["num_particles"],
        dim=config["dim"],
        num_samples=num_samples or num_heldout_samples(config),
        system_type=base_system_type(config, b_opt) + HELDOUT_TAG,
        samples_dir=_SAMPLES_DIR,
        step_size=config["mcmc_step_size"],
        min_burn_in=config["mcmc_min_burnin"],
        checkpoint_every=checkpoint_every,
        checkpoint_callback=checkpoint_callback,
        jastrow_params=None if b_opt is None else jastrow_cache_params(config, b_opt),
    )
    (path.parent / _SEED_FILE).write_text(json.dumps({"heldout_seed": seed}))
    return Path(out)


def load_trained_flow(run_dir):
    """Rebuild a trained flow from its run directory.

    Returns:
        (wf, config, b_opt, run_suffix)
    """
    run_dir = Path(run_dir)
    ckpts = sorted(run_dir.glob("checkpoint*.pkl"))
    if len(ckpts) != 1:
        raise FileNotFoundError(f"Expected one checkpoint*.pkl in {run_dir}, found {[p.name for p in ckpts]}")
    run_suffix = ckpts[0].stem.removeprefix("checkpoint")
    with open(ckpts[0], "rb") as f:
        config = dict(pickle.load(f)["config"])
    b_opt = load_b_opt(config)
    if b_opt is not None and f"_jastrow{b_opt:.2f}" not in run_dir.name:
        raise ValueError(f"Cached Jastrow b={b_opt:.4f} does not match run directory {run_dir.name}")
    template, _ = build_flow(config, build_base_wf(config, b_opt), jax.random.PRNGKey(0))
    wf = eqx.tree_deserialise_leaves(run_dir / f"model{run_suffix}.eqx", template)
    return wf, config, b_opt, run_suffix


def run_heldout_inference(run_dir, num_gpus=None):
    """Measure a trained run on its held-out cache, which must already exist.

    Args:
        run_dir: results/.../{system_tag}/{model_tag}
        num_gpus: device count for inference; defaults to the run's num_gpus

    Returns:
        The dict written to inference_heldout{suffix}.pkl.
    """
    run_dir = Path(run_dir)
    wf, config, b_opt, run_suffix = load_trained_flow(run_dir)
    if num_gpus is not None:
        config["num_gpus"] = num_gpus
    seed = heldout_seed(config)
    path = heldout_samples_path(config, b_opt)
    if not path.with_suffix(".meta").exists():
        raise FileNotFoundError(f"No held-out cache at {path}; run ensure_heldout_samples first.")
    _check_seed_file(path, seed)
    if b_opt is not None:
        recorded = json.loads(path.with_suffix(".meta").read_text()).get("jastrow_params")
        if recorded != jastrow_cache_params(config, b_opt):
            raise ValueError(f"{path.parent} records jastrow_params={recorded}, but the run has b={b_opt}")

    sampler = PregeneratedSampler(
        filepath=str(path), num_particles=config["num_particles"], dim=config["dim"], seed=seed
    )
    inference = run_flow_inference(wf, sampler, flow_local_energy(config), config)

    result = {
        "inference_energy": inference["energy"],
        "inference_variance": inference["variance"],
        "inference_stderr": inference["stderr"],
        "inference_num_samples": inference["num_samples"],
        "heldout_seed": seed,
        "heldout_samples": str(path.relative_to(_SAMPLES_DIR)),
        "model_file": f"model{run_suffix}.eqx",
    }
    with open(run_dir / f"inference_heldout{run_suffix}.pkl", "wb") as f:
        pickle.dump(result, f)
    with open(run_dir / f"inference_heldout{run_suffix}.txt", "w") as f:
        f.write(f"E_heldout:         {result['inference_energy']:.6f}\n")
        f.write(f"E_loc_var:         {result['inference_variance']:.6e}\n")
        f.write(f"E_stderr:          {result['inference_stderr']:.6e}\n")
        f.write(f"inference_samples: {result['inference_num_samples']}\n")
        f.write(f"heldout_seed:      {seed}\n")
        f.write(f"heldout_samples:   {result['heldout_samples']}\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--num-gpus", type=int, default=None)
    parser.add_argument("--generate", action="store_true",
                        help="generate the held-out cache first if missing")
    args = parser.parse_args()
    if args.generate:
        _, cfg, _, _ = load_trained_flow(args.run_dir)
        ensure_heldout_samples(cfg)
    run_heldout_inference(args.run_dir, num_gpus=args.num_gpus)
