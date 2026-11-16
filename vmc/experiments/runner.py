"""Shared training runner for all experiment configurations."""

import pickle
import time
from collections import deque
from pathlib import Path

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from tqdm import tqdm

from vmc.energy import LocalEnergy, coulomb_interaction, harmonic_trap
from vmc.models import CNF, DeepSets, PairwiseDeepSets, PairwiseDeepSetsGradient, FermiNetVectorField
from vmc.optimization import check_convergence, minsr_step, sr_step
from vmc.utils import PregeneratedSampler, ensure_pregenerated_samples_mcmc, plot_convergence, plot_ode_steps
from vmc.wavefunctions import (
    FlowWavefunction,
    JastrowSlaterWavefunction,
    SlaterWavefunction,
    harmonic_oscillator_3d,
    load_or_compute_jastrow,
)

_PROJECT_ROOT   = Path(__file__).parent.parent.parent
_PRECOMPUTE_DIR = _PROJECT_ROOT / "precomputation"
_RESULTS_DIR    = _PROJECT_ROOT / "results"


def _forward_samples_body(wavefunction, base_samples, sample_chunk_size=None):
    if sample_chunk_size is None:
        return jax.vmap(wavefunction.bijector.forward)(base_samples)
    batch = base_samples.shape[0]
    s_c = base_samples.reshape(batch // sample_chunk_size, sample_chunk_size, *base_samples.shape[1:])
    out_c = jax.lax.map(jax.vmap(wavefunction.bijector.forward), s_c)
    return out_c.reshape(batch, *base_samples.shape[1:])


_forward_samples = eqx.filter_pmap(
    _forward_samples_body, axis_name='devices', in_axes=(None, 0, None)
)

_forward_samples_multinode_fn = None


def _get_forward_samples_multinode():
    global _forward_samples_multinode_fn
    if _forward_samples_multinode_fn is None:
        _forward_samples_multinode_fn = eqx.filter_pmap(
            _forward_samples_body,
            axis_name='devices',
            devices=tuple(jax.local_devices()),
            in_axes=(None, 0, None),
        )
    return _forward_samples_multinode_fn


@eqx.filter_pmap(axis_name='devices', in_axes=(None, 0, None))
def _inference_local_energies(wavefunction, samples, energy_calculator):
    """Local energies only, no wf gradients or SR solve (used for inference)."""
    return energy_calculator(wavefunction, samples)


def _compute_inference_energies(wavefunction, energy_calculator, samples):
    """Energy-only inference step. Returns (energy_mean, local_energy_var)."""
    K = jax.local_device_count()
    N_s_in = samples.shape[0]
    samples = samples.reshape(K, N_s_in // K, *samples.shape[1:])
    local_energies = _inference_local_energies(wavefunction, samples, energy_calculator)
    if jax.process_count() > 1:
        local_energies = jax.device_get(local_energies)
    else:
        local_energies.block_until_ready()
    local_energies = local_energies.reshape(-1)
    if jax.process_count() > 1:
        from jax.experimental.multihost_utils import process_allgather
        local_energies = process_allgather(local_energies, tiled=True)
    return float(jnp.mean(local_energies)), float(jnp.var(local_energies))


def _potential_fn(config):
    omega = config["omega"]
    k = config["interaction_strength"]

    def fn(x):
        return harmonic_trap(x, omega=omega) + coulomb_interaction(x, interaction_strength=k)

    return fn


def base_system_type(config, b_opt=None):
    """system_type of the base-sample cache: Slater if b_opt is None, else Jastrow-Slater.

    Noninteracting Slater is k-independent, so one Slater cache serves every k
    at fixed omega.
    """
    n, dim = config["num_particles"], config["dim"]
    omega, k = config["omega"], config["interaction_strength"]
    base_str = f"harmonic_{dim}d/slater_mcmc_n{n}_d{dim}_omega{omega:.2f}"
    if b_opt is None:
        return base_str
    return f"{base_str}_k{k:.2f}_jastrow{b_opt:.2f}"


def jastrow_cache_params(config, b_opt):
    """jastrow_params recorded in a Jastrow-Slater cache's .meta, at full precision."""
    return {"b": float(b_opt), "interaction_strength": float(config["interaction_strength"]),
            "omega": float(config["omega"])}


def flow_local_energy(config):
    """LocalEnergy used for training and inference of a flow run."""
    return LocalEnergy(
        _potential_fn(config),
        chunk_size=config["kinetic_chunk_size"],
        use_augmented_dynamics=config.get("use_augmented_dynamics", True),
        sample_chunk_size=config.get("sample_chunk_size"),
    )


def build_flow(config, base_wf, key, ode_step_counts=None):
    """Build the CNF vector field named by config["network"] and wrap base_wf.

    Returns:
        (FlowWavefunction, key) with key advanced past the network's subkey.
    """
    n, dim = config["num_particles"], config["dim"]
    key, subkey = jax.random.split(key)
    network_name = config["network"]
    if network_name == "deep_sets":
        network = DeepSets(
            key=subkey,
            input_dim=dim,
            hidden_dim=config["hidden_dim"],
            output_dim=dim,
            num_hidden_layers=config["num_hidden_layers"],
            final_layer_init_std=config.get("final_layer_init_std", 1e-6),
        )
    elif network_name == "pair_deep_sets":
        network = PairwiseDeepSets(
            key=subkey,
            input_dim=dim,
            hidden_dim=config["hidden_dim"],
            output_dim=dim,
            num_hidden_layers=config["num_hidden_layers"],
            pair_hidden_dim=config["pair_hidden_dim"],
            pair_num_hidden_layers=config["pair_num_hidden_layers"],
            final_layer_init_std=config.get("final_layer_init_std", 1e-6),
        )
    elif network_name == "pair_deep_sets_gradient":
        network = PairwiseDeepSetsGradient(
            key=subkey,
            input_dim=dim,
            hidden_dim=config["hidden_dim"],
            num_hidden_layers=config["num_hidden_layers"],
            pair_hidden_dim=config["pair_hidden_dim"],
            pair_num_hidden_layers=config["pair_num_hidden_layers"],
            output_num_hidden_layers=config["output_num_hidden_layers"],
            final_layer_init_std=config.get("final_layer_init_std", 1e-6),
        )
    elif network_name == "ferminet_vf":
        network = FermiNetVectorField(
            key=subkey,
            num_electrons=n,
            dim=dim,
            num_layers=config["num_layers"],
            hidden_dim_one=config["hidden_dim_one"],
            hidden_dim_two=config["hidden_dim_two"],
            final_layer_init_std=config.get("final_layer_init_std", 1e-6),
        )
    else:
        raise ValueError(f"Unknown network: {network_name}")

    step_callback = (lambda n: ode_step_counts.append(int(n))) if ode_step_counts is not None else None
    bijector = CNF(
        vector_field=network,
        adjoint=diffrax.RecursiveCheckpointAdjoint(),
        rtol=config["cnf_rtol"],
        atol=config["cnf_atol"],
        max_steps=config.get("cnf_max_steps", 64),
        fixed_steps=config.get("cnf_fixed_steps", None),
        step_callback=step_callback,
    )
    return FlowWavefunction(base_wf=base_wf, bijector=bijector), key


def run_flow_inference(wf, base_sampler, local_energy_calc, config):
    """Energy of wf over inference_num_batches batches of batch_size base samples.

    Opens a fresh sampler epoch, so no configuration is drawn twice; the
    sampler must hold at least batch_size * inference_num_batches samples.

    Returns:
        dict with energy, variance (pooled local-energy variance), stderr
        (sqrt(variance / num_samples)), and num_samples.
    """
    n, dim = config["num_particles"], config["dim"]
    batch_size = config["batch_size"]
    num_devices = config.get("num_gpus", 1)
    sample_chunk_size = config.get("sample_chunk_size")
    inference_num_batches = config.get("inference_num_batches", 25)
    total_inference = batch_size * inference_num_batches
    print(f"\nRunning inference: {inference_num_batches} batches x {batch_size} = {total_inference} samples...")
    base_sampler.start_epoch(total_inference)
    per_device = batch_size // num_devices
    batch_means = []
    batch_vars = []
    inf_progress = tqdm(range(inference_num_batches), desc="Inference", unit="batch")
    for batch_idx in inf_progress:
        inf_base = base_sampler.get_batch(batch_size)
        if jax.process_count() > 1:
            pid = jax.process_index()
            nloc = jax.local_device_count()
            inf_base_sharded = inf_base.reshape(num_devices, per_device, n, dim)[pid * nloc:(pid + 1) * nloc]
            inf_local_batch = nloc * per_device
        else:
            inf_base_sharded = inf_base.reshape(num_devices, per_device, n, dim)
            inf_local_batch = batch_size
        _fwd = _get_forward_samples_multinode() if jax.process_count() > 1 else _forward_samples
        inf_samples = _fwd(wf, inf_base_sharded, sample_chunk_size).reshape(inf_local_batch, n, dim)

        jax.block_until_ready(inf_samples)
        batch_mean, batch_var = _compute_inference_energies(
            wf, local_energy_calc, inf_samples
        )
        batch_means.append(batch_mean)
        batch_vars.append(batch_var)
        inf_progress.set_postfix(E=f"{np.mean(batch_means):.5f}")
    batch_means = np.array(batch_means)
    batch_vars = np.array(batch_vars)
    energy = float(np.mean(batch_means))
    # Pooled variance: mean within-batch variance plus spread of batch means.
    variance = float(np.mean(batch_vars) + np.var(batch_means))
    stderr = float(np.sqrt(variance / total_inference))
    print(f"Inference energy: {energy:.6f}  variance: {variance:.6e}  stderr: {stderr:.2e}")
    return {"energy": energy, "variance": variance, "stderr": stderr, "num_samples": total_inference}


def _setup_flow(config, key, ode_step_counts=None):
    n, dim = config["num_particles"], config["dim"]
    omega, k = config["omega"], config["interaction_strength"]
    samples_dir = _PRECOMPUTE_DIR / "pregenerated_samples"
    jastrow_dir = _PRECOMPUTE_DIR / "jastrow_solutions" / f"harmonic_{dim}d"

    potential_fn = _potential_fn(config)
    local_energy_no_aug = LocalEnergy(
        potential_fn, chunk_size=dim * n, use_augmented_dynamics=False, sample_chunk_size=None
    )
    local_energy_calc = flow_local_energy(config)

    orbitals = harmonic_oscillator_3d(num_orbitals=n, omega=omega)
    slater_wf = SlaterWavefunction(orbitals, num_particles=n, dim=dim)

    system_str = base_system_type(config)
    use_jastrow = config.get("use_jastrow", False)
    jastrow_normalize = config["jastrow_normalize"]

    # Slater samples are needed for a Slater flow, or to normalize a Jastrow base.
    slater_path = None
    if (not use_jastrow) or jastrow_normalize:
        key, subkey = jax.random.split(key)
        slater_path = ensure_pregenerated_samples_mcmc(
            log_prob_fn=lambda x: 2.0 * slater_wf.log_psi(x)[1],
            rng_key=subkey,
            num_particles=n,
            dim=dim,
            num_samples=config["num_pregenerated"],
            system_type=system_str,
            samples_dir=samples_dir,
            step_size=config["mcmc_step_size"],
            min_burn_in=config["mcmc_min_burnin"],
        )

    b_opt = None
    if use_jastrow:
        jastrow_path = jastrow_dir / f"harmonic_n{n}_d{dim}_omega{omega:.2f}_k{k:.2f}.pkl"
        b_opt, _, _ = load_or_compute_jastrow(
            cache_path=jastrow_path,
            base_wf=slater_wf,
            local_energy_fn=local_energy_no_aug,
            interaction_strength=k,
            initial_b=config["initial_b"],
            normalize=jastrow_normalize,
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
            interaction_strength=k,
            b=b_opt,
            normalize=jastrow_normalize,
            samples_path=slater_path,
            num_norm_samples=config.get("jastrow_num_norm_samples", 2**15),
        )
        key, subkey = jax.random.split(key)
        base_path = ensure_pregenerated_samples_mcmc(
            log_prob_fn=lambda x: 2.0 * base_wf.log_psi(x)[1],
            rng_key=subkey,
            num_particles=n,
            dim=dim,
            num_samples=config["num_pregenerated"],
            system_type=base_system_type(config, b_opt),
            samples_dir=samples_dir,
            step_size=config["mcmc_step_size"],
            min_burn_in=config["mcmc_min_burnin"],
            jastrow_params=jastrow_cache_params(config, b_opt),
        )
    else:
        base_wf = slater_wf
        base_path = slater_path

    wf, key = build_flow(config, base_wf, key, ode_step_counts=ode_step_counts)

    base_sampler = PregeneratedSampler(
        filepath=base_path, num_particles=n, dim=dim, seed=config["seed"]
    )
    # jit, or the KE scan recompiles every batch.
    _base_energy_fn = eqx.filter_jit(local_energy_no_aug.__call__)
    _base_energies = []
    for _ in range(config.get("inference_num_batches", 25)):
        _base_energies.append(_base_energy_fn(base_wf, base_sampler.get_batch(config["batch_size"])))
    _base_energies = jnp.concatenate(_base_energies)
    E_base = float(jnp.mean(_base_energies))
    E_base_stderr = float(jnp.sqrt(jnp.var(_base_energies) / _base_energies.shape[0]))

    return wf, base_sampler, local_energy_calc, E_base, E_base_stderr, b_opt, key


def run_path(config, b_opt):
    """(run directory relative to results/, run_suffix) for a flow config. Creates nothing."""
    n, dim = config["num_particles"], config["dim"]
    omega, k = config["omega"], config["interaction_strength"]
    model_name = config["model_name"]
    arch_tag = config.get("arch_tag", "")
    jastrow_sfx = f"_jastrow{b_opt:.2f}" if b_opt is not None else ""
    aug_sfx = "_aug" if config.get("use_augmented_dynamics", True) else ""
    run_suffix = aug_sfx

    prefix = config.get("run_prefix", "")
    gpu_sfx = f"_gpu{config.get('num_gpus', 1)}" if config.get("num_gpus", 1) > 1 else ""
    system_tag = f"harmonic_n{n}_d{dim}_omega{omega:g}_k{k:g}"
    model_tag = f"{prefix}{model_name}{jastrow_sfx}_{arch_tag}{gpu_sfx}" if arch_tag else f"{prefix}{model_name}{jastrow_sfx}{gpu_sfx}"
    subdir = config.get("results_subdir") or f"harmonic_{dim}d"
    return Path(subdir) / system_tag / model_tag, run_suffix


def _output_dirs(config, b_opt):
    rel, run_suffix = run_path(config, b_opt)
    run_dir = _RESULTS_DIR / rel
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir, run_suffix


def run_experiment(config):
    key = jax.random.PRNGKey(config["seed"])
    n, dim = config["num_particles"], config["dim"]
    batch_size = config["batch_size"]
    num_iterations = config["num_iterations"]
    num_devices = config.get("num_gpus", 1)
    sample_chunk_size = config.get("sample_chunk_size")
    assert len(jax.devices()) >= num_devices, f"Config requests {num_devices} GPUs but JAX sees only {len(jax.devices())}"
    assert batch_size % num_devices == 0, f"batch_size {batch_size} must be divisible by num_gpus {num_devices}"
    if sample_chunk_size is not None:
        assert (batch_size // num_devices) >= sample_chunk_size
        assert (batch_size // num_devices) % sample_chunk_size == 0
    if config.get("run_inference", True):
        inference_num_batches = config.get("inference_num_batches", 25)
        total_inference = batch_size * inference_num_batches
        num_pregenerated = config["num_pregenerated"]
        if total_inference > num_pregenerated:
            raise ValueError(
                f"Inference requires {total_inference} samples "
                f"(batch_size={batch_size} x inference_num_batches={inference_num_batches}) "
                f"but the pregenerated cache only holds {num_pregenerated}. "
                f"Reduce inference_num_batches or increase num_pregenerated."
            )

    print(f"\n{'='*70}")
    print(f"EXPERIMENT: {config['model_name']} | N={n}, D={dim}")
    print(f"{'='*70}\n")

    ode_step_counts = []
    wf, base_sampler, local_energy_calc, E_base, E_base_stderr, b_opt, key = _setup_flow(config, key, ode_step_counts=ode_step_counts)
    print(f"Base energy: {E_base:.6f} +/- {E_base_stderr:.2e}\n")

    num_params = sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(wf, eqx.is_array)))
    print(f"Model: {num_params:,} parameters\n")

    run_dir, run_suffix = _output_dirs(config, b_opt)

    initial_lr, lr_t0 = config["initial_lr"], config["lr_t0"]
    lr_schedule = lambda t: initial_lr / (1 + t / lr_t0)

    # SR inverts N_p x N_p, MinSR N_s x N_s; pick the smaller.
    use_sr = batch_size >= num_params
    _step_fn = sr_step if use_sr else minsr_step
    print(f"Optimizer: {'SR' if use_sr else 'MinSR'} (N_samples={batch_size}, N_params={num_params:,})\n")

    energies, local_variances, update_norms, learning_rates, grad_norms = [], [], [], [], []
    iteration_times, sample_times, gradient_and_energy_times, natural_gradient_times = [], [], [], []
    ode_max_steps_history, eigenvalue_max_history = [], []
    iterations = []
    consecutive_converged = 0
    convergence_window = config.get("convergence_window", 100)
    param_buffer = deque(maxlen=convergence_window)

    progress = tqdm(range(num_iterations), desc="Training")
    for iteration in progress:
        t0 = time.perf_counter()
        key, subkey = jax.random.split(key)
        current_lr = lr_schedule(iteration)

        # Sample generation
        t_sample_start = time.perf_counter()
        base_samples = base_sampler.get_batch(batch_size)
        per_device = batch_size // num_devices
        if jax.process_count() > 1:
            pid = jax.process_index()
            nloc = jax.local_device_count()
            base_sharded = base_samples.reshape(num_devices, per_device, n, dim)[pid * nloc:(pid + 1) * nloc]
            local_batch = nloc * per_device
        else:
            base_sharded = base_samples.reshape(num_devices, per_device, n, dim)
            local_batch = batch_size
        sample_chunk_size = config.get("sample_chunk_size")
        _fwd = _get_forward_samples_multinode() if jax.process_count() > 1 else _forward_samples
        samples = _fwd(wf, base_sharded, sample_chunk_size).reshape(local_batch, n, dim)
        jax.block_until_ready(samples)
        sample_kwargs = {"samples": samples}
        sample_times.append(time.perf_counter() - t_sample_start)

        # metrics describe the pre-update wf, so that is what gets buffered.
        wf_evaluated = wf
        wf, metrics = _step_fn(
            wavefunction=wf,
            energy_calculator=local_energy_calc,
            learning_rate=current_lr,
            rpinv=config.get("pinv_rcutoff", 1e-6),
            apinv=config.get("pinv_acutoff", 0.),
            max_update_norm=config.get("max_update_norm", 1.0),
            verbose=config.get("verbose", False),
            **sample_kwargs,
        )
        gradient_and_energy_times.append(metrics.get("gradient_and_energy_time", 0.0))
        natural_gradient_times.append(metrics.get("natural_gradient_time", 0.0))

        iteration_times.append(time.perf_counter() - t0)

        if ode_step_counts is not None and ode_step_counts:
            ode_max_steps_history.append(max(ode_step_counts))
            ode_step_counts.clear()
        else:
            ode_max_steps_history.append(0)

        energy_mean = metrics["energy_mean"]
        local_energy_var = metrics["local_energy_var"]
        update_norm = metrics["update_norm"]
        grad_norm = metrics.get("grad_norm", 0.0)
        eigenvalue_max_history.append(metrics.get("eigenvalue_max", 0.0))
        param_buffer.append((wf_evaluated, energy_mean, local_energy_var))
        iterations.append(iteration)
        energies.append(energy_mean)
        local_variances.append(local_energy_var)
        update_norms.append(update_norm)
        learning_rates.append(float(current_lr))
        grad_norms.append(grad_norm)

        postfix = {
            "e_loc_mean": f"{energy_mean:.4f}",
            "e_loc_var": f"{local_energy_var:.2e}",
            "update_norm": f"{update_norm:.1e}",
            "lr": f"{current_lr:.3e}",
            "ode_steps": ode_max_steps_history[-1],
        }
        progress.set_postfix(postfix)

        if iteration % config.get("save_every", 1) == 0:
            plot_convergence(
                iterations={config["model_name"]: iterations},
                energies={config["model_name"]: energies},
                local_variances={config["model_name"]: local_variances},
                save_path=run_dir / f"training_convergence{run_suffix}.pdf",
                batch_size=batch_size,
                reference_energies=None,
            )

            if ode_max_steps_history:
                plot_ode_steps(
                    iterations=iterations,
                    ode_max_steps=ode_max_steps_history,
                    save_path=run_dir / f"ode_steps{run_suffix}.png",
                )

            eqx.tree_serialise_leaves(run_dir / f"model{run_suffix}.eqx", wf)

            checkpoint_data = {
                "iteration": iteration,
                "iterations": iterations.copy(),
                "energies": energies.copy(),
                "local_energy_variances": local_variances.copy(),
                "update_norms": update_norms.copy(),
                "learning_rates": learning_rates.copy(),
                "grad_norms": grad_norms.copy(),
                "ode_max_steps": ode_max_steps_history.copy(),
                "eigenvalue_max": eigenvalue_max_history.copy(),
                "iteration_times": iteration_times.copy(),
                "sample_times": sample_times.copy(),
                "gradient_and_energy_times": gradient_and_energy_times.copy(),
                "natural_gradient_times": natural_gradient_times.copy(),
                "total_iteration_time": float(np.sum(iteration_times)),
                "config": {k: v for k, v in config.items() if isinstance(v, (int, float, str, bool, type(None)))},
                "num_params": num_params,
            }
            if E_base is not None:
                checkpoint_data["base_energy"] = E_base
                checkpoint_data["base_energy_stderr"] = E_base_stderr
            with open(run_dir / f"checkpoint{run_suffix}.pkl", "wb") as f:
                pickle.dump(checkpoint_data, f)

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

    best_wf = min(param_buffer, key=lambda t: t[2])[0] if param_buffer else wf

    # Inference: energy-only evaluation of best_wf over fixed-size batches.
    inference_energy = inference_variance = None
    if config.get("run_inference", True):
        # Draws from the training cache; inference_heldout.py measures on unseen samples.
        inference = run_flow_inference(best_wf, base_sampler, local_energy_calc, config)
        inference_energy = inference["energy"]
        inference_variance = inference["variance"]
        inference_stderr = inference["stderr"]

    plot_convergence(
        iterations={config["model_name"]: iterations},
        energies={config["model_name"]: energies},
        local_variances={config["model_name"]: local_variances},
        save_path=run_dir / f"training_convergence{run_suffix}.pdf",
        batch_size=batch_size,
        reference_energies=None,
    )

    if ode_max_steps_history:
        plot_ode_steps(
            iterations=iterations,
            ode_max_steps=ode_max_steps_history,
            save_path=run_dir / f"ode_steps{run_suffix}.png",
        )

    eqx.tree_serialise_leaves(run_dir / f"model{run_suffix}.eqx", best_wf)

    checkpoint_data = {
        "iteration": iteration,
        "iterations": iterations.copy(),
        "energies": energies.copy(),
        "local_energy_variances": local_variances.copy(),
        "update_norms": update_norms.copy(),
        "learning_rates": learning_rates.copy(),
        "grad_norms": grad_norms.copy(),
        "ode_max_steps": ode_max_steps_history.copy(),
        "eigenvalue_max": eigenvalue_max_history.copy(),
        "iteration_times": iteration_times.copy(),
        "sample_times": sample_times.copy(),
        "gradient_and_energy_times": gradient_and_energy_times.copy(),
        "natural_gradient_times": natural_gradient_times.copy(),
        "total_iteration_time": float(np.sum(iteration_times)),
        "config": {k: v for k, v in config.items() if isinstance(v, (int, float, str, bool, type(None)))},
        "num_params": num_params,
    }
    if inference_energy is not None:
        checkpoint_data["inference_energy"] = inference_energy
        checkpoint_data["inference_variance"] = inference_variance
        checkpoint_data["inference_stderr"] = inference_stderr
    if E_base is not None:
        checkpoint_data["base_energy"] = E_base
        checkpoint_data["base_energy_stderr"] = E_base_stderr
    with open(run_dir / f"checkpoint{run_suffix}.pkl", "wb") as f:
        pickle.dump(checkpoint_data, f)

    if inference_energy is not None:
        n_inf = batch_size * config.get("inference_num_batches", 25)
        with open(run_dir / f"inference_results{run_suffix}.txt", "w") as f:
            if E_base is not None:
                f.write(f"E_base:            {E_base:.6f} +/- {E_base_stderr:.6e}\n")
            f.write(f"E_inference:       {inference_energy:.6f}\n")
            f.write(f"E_loc_var:         {inference_variance:.6e}\n")
            f.write(f"E_stderr:          {inference_stderr:.6e}\n")
            f.write(f"inference_samples: {n_inf}\n")
            if E_base is not None:
                f.write(f"E_base - E_inf:    {E_base - inference_energy:.6f}\n")

    print(f"\n{'='*70}")
    print("TRAINING COMPLETE")
    if inference_energy is not None:
        if E_base is not None:
            print(f"E_base: {E_base:.6f} +/- {E_base_stderr:.2e} -> E_inference: {inference_energy:.6f} (delta={E_base - inference_energy:.6f})")
        else:
            print(f"E_inference: {inference_energy:.6f}")
        print(f"Inference variance: {inference_variance:.6e}  stderr: {inference_stderr:.2e}  ({n_inf} samples)")
    print(f"Results: {run_dir.relative_to(_PROJECT_ROOT)}")
    print(f"{'='*70}\n")

    return best_wf, energies, local_variances, iteration_times
