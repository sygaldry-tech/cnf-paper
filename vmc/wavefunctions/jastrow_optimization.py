"""Jastrow factor optimization and caching."""

import os
import json
import pickle
import jax
import jax.numpy as jnp
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Callable
from tqdm import tqdm
import matplotlib.pyplot as plt


class _LogPsiWavefunction:
    """Adapts a bare log_psi callable to the wavefunction protocol (an object with .log_psi)."""

    def __init__(self, log_psi_fn: Callable):
        self._log_psi_fn = log_psi_fn

    def log_psi(self, x):
        return self._log_psi_fn(x)


def optimize_jastrow(
    base_wf,
    local_energy_fn: Callable,
    interaction_strength: float = 1.0,
    initial_b: float = .5,
    batch_size: int = 100_000,
    num_iterations: int = 1000,
    learning_rate: float = 0.01,
    convergence_window: int = 20,
    convergence_threshold: float = 1e-2,
    samples_path: str = None,
    mcmc_step_size: float = 0.5,
    mcmc_burn_in: int = 100_000,
    ess_refresh_threshold: float = 0.25,
    mcmc_refresh_burnin: int = 100_000,
    num_chains_per_device: int = None,
    seed: int = 42,
) -> Dict:
    """Optimize the Jastrow decay parameter b by stochastic VMC with Adam.

    The cusp parameter is fixed at a = k/(D+1), D = base_wf.dim. Each
    iteration reuses one MCMC batch drawn from Jastrow(b_refresh), importance
    reweighted to the current b; the batch is redrawn by MCMC at the current b
    when the ESS ratio falls below ess_refresh_threshold.

    Args:
        base_wf: Base Slater wavefunction
        local_energy_fn: Local energy calculator
        interaction_strength: Coulomb strength k
        initial_b: Initial decay parameter for b
        batch_size: Number of samples per iteration
        num_iterations: Maximum optimization iterations
        learning_rate: Adam learning rate
        convergence_window: Window size for convergence check
        convergence_threshold: Convergence threshold on b range
        samples_path: Path to pregenerated base samples memmap (.dat); only its
            first sample is used, as the initial MCMC state
        mcmc_step_size: MCMC step size for sample refresh
        mcmc_burn_in: MCMC burn-in steps for initial sample generation
        ess_refresh_threshold: Minimum ESS ratio (0 to 1) before resampling via MCMC
        mcmc_refresh_burnin: MCMC burn-in steps for an ESS-triggered resample
        num_chains_per_device: MCMC chains per device (None: metropolis_hastings default)
        seed: Random seed for the initial JAX key

    Returns:
        Dict with keys: a, b, final_energy, final_variance,
        final_energy_var, history, converged, convergence_iteration, samples_path.
    """
    from vmc.utils import metropolis_hastings

    a = interaction_strength / (base_wf.dim + 1)

    b = jnp.array(initial_b)

    m_b = jnp.zeros_like(b)
    v_b = jnp.zeros_like(b)
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8

    history = {
        'energies': [],
        'variances': [],
        'energy_vars': [],
        'b': [],
        'gradients': [],
        'eff_sample_sizes': [],
    }

    print("Jastrow optimization via stochastic VMC")
    print(f"Fixed (cusp condition): a={a:.4f}")
    print(f"Optimizing: b (initial={float(b):.4f})")
    print(f"Settings: batch_size={batch_size:,}, up to {num_iterations} iterations")
    print(f"Learning rate: {learning_rate}, convergence window: {convergence_window}")

    # Optimization batches come from MCMC (initial burn-in and ESS refreshes).
    # The pregenerated memmap, if given, supplies only the initial MCMC state.
    if samples_path is not None:
        print(f"Loading pregenerated samples memmap from: {samples_path}")
        if not os.path.exists(samples_path):
            raise FileNotFoundError(f"Samples file not found: {samples_path}")

        meta_path = samples_path.replace('.dat', '.meta')
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Metadata file not found: {meta_path}")
        with open(meta_path, 'r') as f:
            meta = json.load(f)
            num_available = meta['num_samples']
            num_particles = meta['num_particles']
            dim = meta['dim']

        shape = (num_available, num_particles, dim)
        samples_memmap = np.memmap(samples_path, dtype='float64', mode='r', shape=shape)
    else:
        num_particles = base_wf.num_particles
        dim = base_wf.dim
        samples_memmap = None
        print(f"No pregenerated samples: bootstrapping b-optimization from MCMC "
              f"(N={num_particles}, dim={dim}).\n")

    samples_filepath = samples_path

    rng_key = jax.random.PRNGKey(seed)

    def compute_jastrow_factor(x, a, b):
        """Compute Jastrow factor J(x) with given parameters."""
        num_electrons = x.shape[0]
        if num_electrons < 2:
            return 0.0

        diff = x[:, None, :] - x[None, :, :]
        distances = jnp.sqrt(jnp.sum(diff**2, axis=-1) + 1e-20)

        u = a * distances / (1.0 + b * distances)  # Pade-Jastrow form

        upper_tri_mask = jnp.triu(jnp.ones((num_electrons, num_electrons)), k=1)
        J = jnp.sum(upper_tri_mask * u)

        return J

    def compute_jastrow_derivative_b(x, a, b):
        """Compute d(J)/d(b) for the Pade-Jastrow form."""
        num_electrons = x.shape[0]
        if num_electrons < 2:
            return 0.0

        diff = x[:, None, :] - x[None, :, :]
        distances = jnp.sqrt(jnp.sum(diff**2, axis=-1) + 1e-20)

        du_db = -a * distances**2 / (1.0 + b * distances)**2

        upper_tri_mask = jnp.triu(jnp.ones((num_electrons, num_electrons)), k=1)
        dJ_db = jnp.sum(upper_tri_mask * du_db)

        return dJ_db

    def jastrow_log_psi(x, a, b):
        """Compute log|psi| for Jastrow-Slater wavefunction."""
        sign_base, log_abs_base = base_wf.log_psi(x)
        J = compute_jastrow_factor(x, a, b)
        return sign_base, log_abs_base + J

    # b is an explicit argument: a closed-over b would be baked into the jitted function.
    def compute_J_batch(samples, b_param):
        return jax.vmap(lambda x: compute_jastrow_factor(x, a, b_param))(samples)

    def compute_dJ_db_batch(samples, b_param):
        return jax.vmap(lambda x: compute_jastrow_derivative_b(x, a, b_param))(samples)

    def compute_local_energy_batch(samples_batch, b_param):
        """Compute local energies for a batch of samples with given b."""
        wf = _LogPsiWavefunction(lambda x: jastrow_log_psi(x, a, b_param))

        def single_energy(x):
            return local_energy_fn(wf, x)

        return jax.vmap(single_energy)(samples_batch)

    compute_J_batch = jax.jit(compute_J_batch)
    compute_dJ_db_batch = jax.jit(compute_dJ_db_batch)
    compute_local_energy_batch = jax.jit(compute_local_energy_batch)

    print(f"Running initial MCMC burn-in from Jastrow(b={float(b):.4f}) ({mcmc_burn_in:,} steps)...")
    if samples_memmap is not None:
        initial_state = jnp.array(samples_memmap[0])
    else:
        rng_key, subkey = jax.random.split(rng_key)
        initial_state = 0.5 * jax.random.normal(subkey, shape=(num_particles, dim))

    def _log_prob_jastrow(x, b_val):
        _, log_abs = jastrow_log_psi(x, a, b_val)
        return 2.0 * log_abs

    rng_key, subkey = jax.random.split(rng_key)
    init_samples, init_mcmc_info = metropolis_hastings(
        log_prob_fn=lambda x: _log_prob_jastrow(x, b),
        initial_state=initial_state,
        key=subkey,
        num_samples=batch_size,
        step_size=mcmc_step_size,
        min_burn_in=mcmc_burn_in,
        run_pilot=True,
        rhat_threshold=1.05,
        num_chains_per_device=num_chains_per_device,
    )
    refreshed_samples = init_samples  # MCMC samples from Jastrow(b_refresh)
    b_refresh = float(b)
    # Thinning is estimated only on this pilot run; refreshes reuse it and warm-start the step size.
    mcmc_thinning = int(init_mcmc_info["thinning"])
    mcmc_step_size = float(init_mcmc_info["final_step_size"])
    print(f"Initial burn-in complete (step size: {mcmc_step_size:.4f}, thinning: {mcmc_thinning}).\n")

    progress = tqdm(range(num_iterations), desc="Optimizing b")
    converged = False
    convergence_iteration = None

    for iteration in progress:
        batch = refreshed_samples

        # Importance weights w = exp(2*(J(b) - J(b_refresh)))
        J_values = compute_J_batch(batch, b)
        J_ref_values = compute_J_batch(batch, jnp.array(b_refresh))
        log_weights = 2.0 * (J_values - J_ref_values)
        log_weights = log_weights - jnp.max(log_weights)
        weights = jnp.exp(log_weights)

        # Effective sample size: N_eff = (sum w)^2 / sum(w^2)
        sum_w = jnp.sum(weights)
        sum_w2 = jnp.sum(weights**2)
        eff_sample_size = sum_w**2 / sum_w2
        eff_sample_ratio = eff_sample_size / batch_size

        if eff_sample_ratio < ess_refresh_threshold:
            print(f"\n  ESS {eff_sample_ratio:.1%} < {ess_refresh_threshold:.0%}; refreshing samples via MCMC (burnin={mcmc_refresh_burnin:,})...")
            def log_prob_fn(x):
                _, log_abs = jastrow_log_psi(x, a, b)
                return 2.0 * log_abs
            rng_key, subkey = jax.random.split(rng_key)
            new_samples, mcmc_info = metropolis_hastings(
                log_prob_fn=log_prob_fn,
                initial_state=batch[0],
                key=subkey,
                num_samples=batch_size,
                step_size=mcmc_step_size,
                min_burn_in=mcmc_refresh_burnin,
                thinning=mcmc_thinning,
                run_pilot=False,
                rhat_threshold=1.05,
                num_chains_per_device=num_chains_per_device,
            )
            refreshed_samples = new_samples
            b_refresh = float(b)
            mcmc_step_size = float(mcmc_info["final_step_size"])
            print(f"  Refresh complete (step size: {mcmc_step_size:.4f}). ESS reset to 100%.")
            batch = refreshed_samples
            J_values = compute_J_batch(batch, b)
            weights = jnp.ones(batch_size)
            sum_w = jnp.array(float(batch_size))
            eff_sample_ratio = 1.0

        energies = compute_local_energy_batch(batch, b)

        mean_energy = jnp.sum(weights * energies) / sum_w
        variance = jnp.sum(weights * (energies - mean_energy)**2) / sum_w
        # Squared standard error of the self-normalized estimator (delta method):
        # sum_j wn_j^2 (E_j - Ebar)^2, wn = w / sum_w.
        energy_var = jnp.sum((weights / sum_w)**2 * (energies - mean_energy)**2)

        # dE/db = 2 <(E_loc - E) dJ/db>_w
        dJ_db_values = compute_dJ_db_batch(batch, b)
        gradient = 2.0 * jnp.sum(weights * (energies - mean_energy) * dJ_db_values) / sum_w

        m_b = beta1 * m_b + (1 - beta1) * gradient
        v_b = beta2 * v_b + (1 - beta2) * gradient**2
        m_hat = m_b / (1 - beta1**(iteration + 1))
        v_hat = v_b / (1 - beta2**(iteration + 1))
        b = b - learning_rate * m_hat / (jnp.sqrt(v_hat) + eps)
        b = jnp.maximum(b, 0.01)  # b must stay positive

        history['energies'].append(float(mean_energy))
        history['variances'].append(float(variance))
        history['energy_vars'].append(float(energy_var))
        history['b'].append(float(b))
        history['gradients'].append(float(gradient))
        history['eff_sample_sizes'].append(float(eff_sample_ratio))

        if iteration >= convergence_window:
            recent_b = history['b'][-convergence_window:]
            b_range = np.max(recent_b) - np.min(recent_b)

            if b_range < convergence_threshold:
                converged = True
                convergence_iteration = iteration
                progress.close()
                print(f"\nConverged at iteration {iteration}.")
                print(f"  b range over last {convergence_window} iters: {b_range:.2e} < {convergence_threshold:.2e}")
                break

        progress.set_postfix({
            'E': f'{mean_energy:.6f}',
            'var': f'{variance:.6f}',
            'b': f"{float(b):.4f}",
            'grad': f"{gradient:.2e}",
            'N_eff': f"{eff_sample_ratio:.2%}",
        })

    if not converged:
        progress.close()
        print(f"\nDid not converge within {num_iterations} iterations")

    print("\nOptimization complete.")
    print(f"Final: b = {float(b):.6f}")
    print(f"Energy: {history['energies'][-1]:.6f} "
          f"+/- {np.sqrt(history['energy_vars'][-1]):.6f} Ha  "
          f"(Var[E_loc] = {history['variances'][-1]:.6f})")
    if len(history['energies']) > 1:
        print(f"Improvement: {history['energies'][0] - history['energies'][-1]:.6f} Ha")
    print(f"Effective sample size (final): {history['eff_sample_sizes'][-1]:.2%}")

    return {
        'a': a,
        'b': float(b),
        'final_energy': history['energies'][-1],
        'final_variance': history['variances'][-1],
        'final_energy_var': history['energy_vars'][-1],
        'history': history,
        'converged': converged,
        'convergence_iteration': convergence_iteration,
        'samples_path': samples_filepath,
    }


def compute_jastrow_normalization(
    a: float,
    b: float,
    samples_path: str,
    num_samples: int = 10000,
) -> float:
    """Estimate log(N), N = sqrt(<exp(2J)>_base), from pregenerated base samples.

    Args:
        a: Cusp parameter
        b: Decay parameter
        samples_path: Path to pregenerated base samples memmap (.dat)
        num_samples: Number of samples for Monte Carlo integration

    Returns:
        log(N): Log normalization constant
    """
    print(f"\nComputing Jastrow normalization constant with {num_samples:,} samples...")

    meta_path = samples_path.replace('.dat', '.meta')
    with open(meta_path, 'r') as f:
        meta = json.load(f)
        num_available = meta['num_samples']
        num_particles = meta['num_particles']
        dim = meta['dim']

    num_samples = min(num_samples, num_available)
    shape = (num_available, num_particles, dim)
    samples_memmap = np.memmap(samples_path, dtype='float64', mode='r', shape=shape)

    rng = np.random.default_rng(seed=0)
    indices = rng.choice(num_available, size=num_samples, replace=False)
    samples = jnp.array(samples_memmap[indices])

    def jastrow_factor(x):
        diff = x[:, None, :] - x[None, :, :]
        distances = jnp.sqrt(jnp.sum(diff**2, axis=-1) + 1e-20)
        u = a * distances / (1.0 + b * distances)
        upper_tri_mask = jnp.triu(jnp.ones((num_particles, num_particles)), k=1)
        return jnp.sum(upper_tri_mask * u)

    J_values = jax.vmap(jastrow_factor)(samples)

    log_mean_exp_2J = jax.scipy.special.logsumexp(2.0 * J_values) - jnp.log(len(J_values))
    log_N = 0.5 * log_mean_exp_2J

    print(f"Normalization: log(N) = {float(log_N):.6f}, N = {jnp.exp(log_N):.6f}\n")

    return float(log_N)


def save_jastrow_results(results: Dict, cache_path: Path):
    """Save Jastrow results dict to cache file."""
    import datetime

    results['timestamp'] = datetime.datetime.now().isoformat()

    with open(cache_path, 'wb') as f:
        pickle.dump(results, f)


def load_jastrow_results(cache_path: Path) -> Dict:
    """Load Jastrow results dict from cache file."""
    with open(cache_path, 'rb') as f:
        return pickle.load(f)


def plot_jastrow_convergence(history: Dict, save_path: Path, ess_refresh_threshold: float = 0.25):
    """Plot Jastrow optimization convergence (energy, b evolution, gradient, ESS).

    Args:
        history: History dict with keys: energies, variances, energy_vars, b,
            gradients, eff_sample_sizes
        save_path: Output path for the plot
        ess_refresh_threshold: ESS ratio at which batches are redrawn, drawn as a line
    """
    energies = np.array(history['energies'])
    # Standard error of the weighted mean, not sqrt(Var[E_loc])
    std_errors = np.sqrt(np.array(history['energy_vars']))
    b_values = np.array(history['b'])
    iterations = np.arange(len(energies))
    gradients = np.array(history['gradients'])
    eff_sample_sizes = np.array(history['eff_sample_sizes'])
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))

    ax1.errorbar(iterations, energies, yerr=std_errors,
                 fmt='o-', markersize=2, linewidth=1, capsize=2, alpha=0.7, color='C0')
    ax1.set_ylabel('Energy (Ha)', fontsize=12)
    ax1.set_title('Jastrow Parameter Optimization (Correlated Sampling)', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    final_energy = energies[-1]
    final_std = std_errors[-1]
    ax1.axhline(final_energy, color='red', linestyle='--', alpha=0.5, linewidth=1)
    ax1.text(0.98, 0.05, rf'Final: {final_energy:.6f} $\pm$ {final_std:.6f} Ha',
             transform=ax1.transAxes, ha='right', va='bottom',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8), fontsize=10)

    ax2.plot(iterations, b_values, 'o-', markersize=2, linewidth=1, alpha=0.7, color='C2')
    ax2.set_ylabel('Parameter b', fontsize=12)
    ax2.set_title('Decay Parameter Evolution', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.axhline(b_values[-1], color='red', linestyle='--', alpha=0.5, linewidth=1)
    ax2.text(0.98, 0.95, f'Final: b = {b_values[-1]:.4f}',
             transform=ax2.transAxes, ha='right', va='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8), fontsize=10)

    ax3.plot(iterations, np.abs(gradients), 'o-', markersize=2, linewidth=1, alpha=0.7, color='C1')
    ax3.set_xlabel('Iteration', fontsize=12)
    ax3.set_ylabel(r'$|\partial E/\partial b|$', fontsize=12)
    ax3.set_title('Gradient Magnitude', fontsize=12)
    ax3.grid(True, alpha=0.3)
    ax3.set_yscale('log')

    ax4.plot(iterations, eff_sample_sizes * 100, 'o-', markersize=2, linewidth=1, alpha=0.7, color='C3')
    ax4.set_xlabel('Iteration', fontsize=12)
    ax4.set_ylabel('Effective Sample Size (%)', fontsize=12)
    ax4.set_title('Importance Sampling Efficiency', fontsize=12)
    ax4.grid(True, alpha=0.3)
    ax4.axhline(100 * ess_refresh_threshold, color='red', linestyle='--', alpha=0.5, linewidth=1,
                label=f'{100 * ess_refresh_threshold:g}% refresh threshold')
    ax4.legend(fontsize=10)
    ax4.set_ylim([0, 105])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved convergence plot to {save_path}")


def load_or_compute_jastrow(
    cache_path: Path,
    base_wf,
    local_energy_fn: Callable,
    interaction_strength: float = 1.0,
    initial_b: float = 1.0,
    normalize: bool = True,
    force_recompute: bool = False,
    batch_size: int = 5000,
    max_iterations: int = 1000,
    convergence_threshold: float = 5e-3,
    num_norm_samples: int = 10000,
    ess_refresh_threshold: float = 0.25,
    mcmc_refresh_burnin: int = 100_000,
    num_chains_per_device: int = None,
    save_plot: bool = True,
    **metadata,
) -> Tuple[float, float, Dict]:
    """Load optimized Jastrow parameters from cache, or run optimize_jastrow and cache them.

    Args:
        cache_path: Path to cache file (.pkl). Parent directory is created if needed.
        base_wf: Base Slater wavefunction
        local_energy_fn: Local energy calculator
        interaction_strength: Coulomb strength k; the cusp parameter is a = k/(D+1)
        initial_b: Initial decay parameter
        normalize: If True, compute normalization constant log(N)
        force_recompute: Recompute even if cached result exists
        batch_size: Samples per optimization iteration
        max_iterations: Maximum optimization iterations
        convergence_threshold: Converged when b varies by less than this over the window
        ess_refresh_threshold: ESS ratio below which the batch is redrawn by MCMC
        mcmc_refresh_burnin: MCMC burn-in steps for each refresh
        num_norm_samples: Samples used to estimate log(N)
        num_chains_per_device: MCMC chains per device (None: metropolis_hastings default)
        save_plot: Save convergence plot alongside cache file
        **metadata: Extra fields stored in the results dict (e.g. samples_path, system_type)

    Returns:
        (b, log_norm, info)
    """
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists() and not force_recompute:
        print(f"Loading cached Jastrow results from {cache_path}")
        results = load_jastrow_results(cache_path)

        return results['b'], results.get('log_norm', 0.0), results

    print(f"Computing Jastrow parameters and caching to {cache_path}")

    # samples_path is optional for optimize_jastrow but required for normalization.
    samples_path = metadata.get('samples_path', None)
    if samples_path is None and normalize:
        raise ValueError("normalize=True requires samples_path (base samples) in metadata")

    results = optimize_jastrow(
        base_wf=base_wf,
        local_energy_fn=local_energy_fn,
        interaction_strength=interaction_strength,
        initial_b=initial_b,
        batch_size=batch_size,
        num_iterations=max_iterations,
        convergence_threshold=convergence_threshold,
        ess_refresh_threshold=ess_refresh_threshold,
        mcmc_refresh_burnin=mcmc_refresh_burnin,
        num_chains_per_device=num_chains_per_device,
        samples_path=samples_path,
    )

    if normalize:
        log_norm = compute_jastrow_normalization(
            a=results['a'],
            b=results['b'],
            samples_path=samples_path,
            num_samples=num_norm_samples,
        )
        results['log_norm'] = log_norm
    else:
        results['log_norm'] = 0.0

    results['normalize'] = normalize
    results.update(metadata)

    if save_plot:
        plot_path = cache_path.with_suffix('.png')
        plot_jastrow_convergence(results['history'], plot_path, ess_refresh_threshold)
        print(f"Saved convergence plot to {plot_path}")

    save_jastrow_results(results, cache_path)
    print(f"Saved Jastrow results to {cache_path}")

    return results['b'], results['log_norm'], results
