"""Measure a trained FermiNet's energy from its saved model_best.eqx."""

import pickle

import equinox as eqx
import jax

from vmc.energy import LocalEnergy

from baselines.experiments.inference import run_inference_pass, write_inference_text
from baselines.experiments.runner_ferminet import (
    _keys,
    _output_dir,
    _potential_fn,
    _setup_ferminet,
)


def load_trained(config, which="best"):
    """Rebuild a trained wavefunction from its run directory.

    Args:
        config: the config the run was trained under
        which: "best" for the lowest-variance checkpoint in the final window,
            "final" for the wavefunction at the last save

    Returns:
        (wavefunction, run_dir)
    """
    run_dir = _output_dir(config)
    name = "model_best.eqx" if which == "best" else "model.eqx"
    path = run_dir / name
    if not path.exists():
        raise FileNotFoundError(
            f"No {name} in {run_dir}. Train first with modal/modal_run_ferminet.py."
        )

    template = _setup_ferminet(config, _keys(config)["model"])
    return eqx.tree_deserialise_leaves(path, template), run_dir


def run_inference_for_config(config, which="best", verbose=True):
    """Measure the energy of a trained run and write the results beside it.

    Returns the inference dict, which is also merged into checkpoint.pkl and
    written to inference_results.txt.
    """
    wavefunction, run_dir = load_trained(config, which=which)

    local_energy_calc = LocalEnergy(
        _potential_fn(config),
        chunk_size=config["kinetic_chunk_size"],
        use_augmented_dynamics=False,
        sample_chunk_size=config.get("sample_chunk_size"),
    )

    key = jax.random.split(_keys(config)["loop"])[1]
    inference = run_inference_pass(
        wavefunction, local_energy_calc, config, key, verbose=verbose
    )

    checkpoint_path = run_dir / "checkpoint.pkl"
    with open(checkpoint_path, "rb") as f:
        checkpoint = pickle.load(f)
    checkpoint.update(inference)
    checkpoint["inference_checkpoint"] = which
    with open(checkpoint_path, "wb") as f:
        pickle.dump(checkpoint, f)

    write_inference_text(run_dir / "inference_results.txt", inference)
    print(f"\nResults: {run_dir}")
    return inference
