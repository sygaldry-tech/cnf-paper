"""Training loop for the FermiNet baseline, with the output layout of vmc/experiments/runner.py.

The final energy is measured separately, by inference_only.py.
"""

import pickle
import time
from collections import deque
from pathlib import Path

import equinox as eqx
import jax
import numpy as np
from tqdm import tqdm

from vmc.energy import LocalEnergy
from vmc.energy.potential import coulomb_interaction, harmonic_trap
from vmc.optimization import check_convergence, minsr_step, sr_step
from vmc.utils.plotting_utils import plot_convergence
from vmc.wavefunctions.orbitals import harmonic_oscillator_3d
from vmc.wavefunctions.slater_wavefunction import SlaterWavefunction

from baselines.models.ferminet import FermiNetCore
from baselines.wavefunctions.ferminet_wavefunction import FermiNetWavefunction
from baselines.experiments.pretrain import pretrain_to_slater
from baselines.utils.sampler import adapt_step_size, burn_in, initialize_walkers, mh_sweep

_PROJECT_ROOT = Path(__file__).parent.parent.parent
_RESULTS_DIR = _PROJECT_ROOT / "results"


def _potential_fn(config):
    """Harmonic trap plus Coulomb repulsion."""
    omega = config["omega"]
    k = config["interaction_strength"]

    def fn(x):
        return harmonic_trap(x, omega=omega) + coulomb_interaction(
            x, interaction_strength=k)

    return fn


def run_path(config):
    """Run directory relative to results/, as runner.run_path builds it. Creates nothing."""
    n, dim = config["num_particles"], config["dim"]
    omega, k = config["omega"], config["interaction_strength"]
    num_gpus = config.get("num_gpus", 1)

    subdir = config.get("results_subdir") or f"harmonic_{dim}d"
    system_tag = f"harmonic_n{n}_d{dim}_omega{omega:g}_k{k:g}"
    gpu_sfx = f"_gpu{num_gpus}" if num_gpus > 1 else ""
    model_tag = (
        f"{config.get('run_prefix', '')}{config['model_name']}"
        f"_{config['arch_tag']}{gpu_sfx}"
    )

    return Path(subdir) / system_tag / model_tag


def _output_dir(config):
    """results/{subdir}/{system_tag}/{model_tag}/, created if missing."""
    run_dir = _RESULTS_DIR / run_path(config)
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _keys(config):
    """Named PRNG keys, shared by training and pretrain_ferminet."""
    key = jax.random.PRNGKey(config.get("seed", 42))
    names = ("loop", "model", "walkers", "mcmc", "pretrain")
    return dict(zip(names, jax.random.split(key, len(names))))


def _slater_base(config):
    """Noninteracting Slater determinant, the pretraining target."""
    n = config["num_particles"]
    return SlaterWavefunction(
        harmonic_oscillator_3d(num_orbitals=n, omega=config["omega"]),
        num_particles=n,
        dim=config["dim"],
    )


def _best_in_window(param_buffer, fallback):
    """Lowest-variance wavefunction in the trailing convergence window."""
    return min(param_buffer, key=lambda t: t[2])[0] if param_buffer else fallback


def _setup_ferminet(config, key):
    """Build the FermiNet wavefunction from a flat config dict."""
    core = FermiNetCore(
        key=key,
        num_electrons=config["num_particles"],
        dim=config["dim"],
        num_layers=config["ferminet_num_layers"],
        hidden_dim_one=config["ferminet_hidden_dim_one"],
        hidden_dim_two=config["ferminet_hidden_dim_two"],
        num_determinants=config["ferminet_num_determinants"],
        omega=config["omega"],
    )
    return FermiNetWavefunction(network=core)


def run_ferminet_experiment(config):
    """Train a FermiNet wavefunction. Returns (best_wf, energies, variances, times)."""
    run_dir = _output_dir(config)
    keys = _keys(config)
    key = keys["loop"]

    n = config["num_particles"]
    dim = config["dim"]
    batch_size = config["batch_size"]

    wf = _setup_ferminet(config, keys["model"])
    num_params = sum(
        x.size for x in jax.tree_util.tree_leaves(eqx.filter(wf, eqx.is_array))
    )
    print(f"Model: {num_params:,} parameters")

    wf, pretrain_info = pretrain_to_slater(
        wf, _slater_base(config), keys["pretrain"], config
    )

    local_energy_calc = LocalEnergy(
        _potential_fn(config),
        chunk_size=config["kinetic_chunk_size"],
        use_augmented_dynamics=False,
        sample_chunk_size=config.get("sample_chunk_size"),
    )

    use_sr = batch_size >= num_params
    _step_fn = sr_step if use_sr else minsr_step
    print(
        f"Optimizer: {'SR' if use_sr else 'MinSR'} "
        f"(N_samples={batch_size}, N_params={num_params:,})\n"
    )

    # Persistent walkers, burnt in once against the initial wavefunction.
    step_size = config["mcmc_move_width"]
    walkers = initialize_walkers(
        keys["walkers"], batch_size, n, dim, config["mcmc_init_width"]
    )
    walkers, step_size = burn_in(
        wf,
        walkers,
        keys["mcmc"],
        step_size,
        config["mcmc_burn_in"],
        config["mcmc_target_acceptance"],
        verbose=True,
    )

    history = {k: [] for k in (
        "iterations", "energies", "local_energy_variances", "update_norms",
        "learning_rates", "grad_norms", "eigenvalue_max", "iteration_times",
        "sample_times", "gradient_and_energy_times", "natural_gradient_times",
        "acceptance_rates", "mcmc_step_sizes",
    )}
    energies = history["energies"]
    local_variances = history["local_energy_variances"]

    convergence_window = config.get("convergence_window", 100)
    param_buffer = deque(maxlen=convergence_window)
    consecutive_converged = 0

    initial_lr = config["initial_lr"]
    lr_t0 = config["lr_t0"]

    progress = tqdm(range(config["num_iterations"]), desc=config["model_name"])
    for iteration in progress:
        t0 = time.perf_counter()
        current_lr = initial_lr / (1.0 + iteration / lr_t0)

        t_sample = time.perf_counter()
        key, subkey = jax.random.split(key)
        walkers, acceptance = mh_sweep(
            wf, walkers, subkey, step_size, config["mcmc_steps"]
        )
        jax.block_until_ready(walkers)
        acceptance = float(acceptance)
        history["sample_times"].append(time.perf_counter() - t_sample)

        if iteration % config["mcmc_adapt_frequency"] == 0:
            step_size = adapt_step_size(
                step_size, acceptance, config["mcmc_target_acceptance"]
            )

        # metrics describe the pre-update wf, so that is what gets buffered.
        wf_evaluated = wf
        wf, metrics = _step_fn(
            wavefunction=wf,
            energy_calculator=local_energy_calc,
            learning_rate=current_lr,
            rpinv=config.get("pinv_rcutoff", 1e-6),
            apinv=config.get("pinv_acutoff", 0.0),
            max_update_norm=config.get("max_update_norm", 1.0),
            verbose=config.get("verbose", False),
            samples=walkers,
        )
        history["gradient_and_energy_times"].append(
            metrics.get("gradient_and_energy_time", 0.0))
        history["natural_gradient_times"].append(
            metrics.get("natural_gradient_time", 0.0))
        history["iteration_times"].append(time.perf_counter() - t0)

        energy_mean = metrics["energy_mean"]
        local_energy_var = metrics["local_energy_var"]
        param_buffer.append((wf_evaluated, energy_mean, local_energy_var))
        history["eigenvalue_max"].append(metrics.get("eigenvalue_max", 0.0))
        history["iterations"].append(iteration)
        history["energies"].append(energy_mean)
        history["local_energy_variances"].append(local_energy_var)
        history["update_norms"].append(metrics["update_norm"])
        history["learning_rates"].append(float(current_lr))
        history["grad_norms"].append(metrics.get("grad_norm", 0.0))
        history["acceptance_rates"].append(acceptance)
        history["mcmc_step_sizes"].append(float(step_size))

        progress.set_postfix({
            "e_loc_mean": f"{energy_mean:.4f}",
            "e_loc_var": f"{local_energy_var:.2e}",
            "accept": f"{acceptance:.2f}",
            "width": f"{step_size:.3f}",
            "lr": f"{current_lr:.3e}",
        })

        if iteration % config.get("save_every", 10) == 0:
            _save(config, run_dir, wf, history, iteration, num_params,
                  extras=pretrain_info, best_wf=_best_in_window(param_buffer, wf))

        if config.get("use_convergence_check", True):
            converged, conv_info = check_convergence(
                energies, local_variances,
                window=convergence_window,
                lower_tol=config.get("convergence_lower_tol", 0.01),
                upper_tol=config.get("convergence_upper_tol", None),
                energy_lower_tol=config.get("convergence_energy_lower_tol", None),
                variance_lower_tol=config.get("convergence_variance_lower_tol", None),
                num_particles=config.get("num_particles", 1),
                num_subintervals=config.get("convergence_num_subintervals", 1),
                check_energy=config.get("convergence_check_energy", True),
            )
            if converged:
                consecutive_converged += 1
            else:
                consecutive_converged = 0
            if consecutive_converged >= config.get("convergence_required_consecutive", 3):
                print(
                    f"\nConverged at iteration {iteration}: "
                    f"energy_scaled={conv_info['energy_scaled']:.3f}, "
                    f"variance_scaled={conv_info['variance_scaled']:.3f}"
                )
                break

    best_wf = _best_in_window(param_buffer, wf)
    _save(config, run_dir, wf, history, iteration, num_params,
          extras=pretrain_info, best_wf=best_wf)

    print(f"\nResults: {run_dir}")
    print("Measure the final energy with modal/modal_infer_ferminet.py.")
    return best_wf, energies, local_variances, history["iteration_times"]


def pretrain_ferminet(config):
    """Fit and cache the pretrained orbitals without training.

    The cache key omits num_gpus, so a multi-GPU run reuses this entry.
    Returns pretrain_to_slater's info dict.
    """
    keys = _keys(config)
    wf = _setup_ferminet(config, keys["model"])
    _, info = pretrain_to_slater(wf, _slater_base(config), keys["pretrain"], config)
    return info


def _save(config, run_dir, wf, history, iteration, num_params,
          extras=None, best_wf=None):
    """Write model.eqx, model_best.eqx (if best_wf), checkpoint.pkl, and the convergence plot."""
    plot_convergence(
        iterations={config["model_name"]: history["iterations"]},
        energies={config["model_name"]: history["energies"]},
        local_variances={config["model_name"]: history["local_energy_variances"]},
        save_path=run_dir / "training_convergence.pdf",
        batch_size=config["batch_size"],
        reference_energies=None,
    )
    eqx.tree_serialise_leaves(run_dir / "model.eqx", wf)
    if best_wf is not None:
        eqx.tree_serialise_leaves(run_dir / "model_best.eqx", best_wf)

    checkpoint_data = {k: list(v) for k, v in history.items()}
    checkpoint_data.update({
        "iteration": iteration,
        "ode_max_steps": [],  # no ODE in this model
        "total_iteration_time": float(np.sum(history["iteration_times"])),
        "config": {
            k: v for k, v in config.items()
            if isinstance(v, (int, float, str, bool, type(None)))
        },
        "num_params": num_params,
    })
    if extras is not None:
        checkpoint_data.update(extras)
    with open(run_dir / "checkpoint.pkl", "wb") as f:
        pickle.dump(checkpoint_data, f)

