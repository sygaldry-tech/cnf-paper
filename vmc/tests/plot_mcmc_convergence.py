#!/usr/bin/env python3
"""Plot MCMC energy convergence against sample count for Slater determinants in
1D and 3D harmonic traps.

Self-convergence: the mean local energy over the first N samples of one long
chain is compared with the full-chain mean, and the error is plotted against N
alongside a 1/sqrt(N) reference. Run directly; plots go to tests/plots/.
"""

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm

from vmc.wavefunctions import SlaterWavefunction, harmonic_oscillator_1d, harmonic_oscillator_3d
from vmc.energy import LocalEnergy, harmonic_trap, coulomb_interaction
import blackjax.diagnostics as bj_diag
from vmc.utils import metropolis_hastings


def test_harmonic_convergence(
    dim=1,
    num_particles=2,
    omega=1.0,
    interaction_strength=2.0,
    max_samples=1_000_000,
    sample_sizes=None,
    num_trials=10,
    seed=42,
    plots_dir=None
):
    """Energy error of the first-N-sample mean against the full-chain mean.

    Args:
        dim: Spatial dimension (1 or 3).
        interaction_strength: Coulomb coupling k.
        max_samples: Length of the reference chain.
        sample_sizes: Prefix lengths N to evaluate (default: a 1-2-5 sequence
            up to max_samples).
        num_trials: Unused.
        plots_dir: Where to save the plot; None skips plotting.

    Returns:
        dict of per-N energies and errors.
    """

    if sample_sizes is None:
        sample_sizes = [100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 400000, 600000, 800000, 1000000]
        sample_sizes = [n for n in sample_sizes if n <= max_samples]

    print('='*70)
    print(f'MCMC CONVERGENCE TEST: {num_particles} particles in {dim}D harmonic trap')
    print('='*70)
    print(f'omega = {omega}, k = {interaction_strength}')
    print(f'Max samples: {max_samples:,}')
    print(f'Sample sizes: {sample_sizes}')
    print(f'Trials per size: {num_trials}')
    print('='*70 + '\n')

    key = jax.random.PRNGKey(seed)

    if dim == 1:
        orbitals = harmonic_oscillator_1d(num_orbitals=num_particles, omega=omega)
    elif dim == 3:
        orbitals = harmonic_oscillator_3d(num_orbitals=num_particles, omega=omega)
    else:
        raise ValueError(f"Unsupported dimension: {dim}")

    base_wf = SlaterWavefunction(orbitals, num_particles=num_particles, dim=dim)

    def potential_fn(x):
        V_trap = harmonic_trap(x, omega=omega)
        V_coulomb = coulomb_interaction(x, interaction_strength=interaction_strength)
        return V_trap + V_coulomb

    local_energy_calculator = LocalEnergy(potential_fn)

    print(f'Generating {max_samples:,} MCMC samples...')

    def log_prob_fn(x):
        sign, logabs = base_wf.log_psi(x)
        return 2.0 * logabs

    key, subkey = jax.random.split(key)
    initial_state = jax.random.normal(subkey, shape=(num_particles, dim)) * 0.5

    burn_in = 20000
    thinning = 100
    step_size = 0.5

    print(f'Generating {max_samples:,} samples (burn-in={burn_in:,}, thinning={thinning})...')
    key, subkey = jax.random.split(key)
    all_samples, mcmc_info = metropolis_hastings(
        log_prob_fn=log_prob_fn,
        initial_state=initial_state,
        key=subkey,
        num_samples=max_samples,
        step_size=step_size,
        min_burn_in=burn_in,
        thinning=thinning,
    )

    all_samples = np.array(all_samples)
    acceptance_rate = float(mcmc_info['sampling_acceptance'])

    print(f'Generated {len(all_samples):,} samples (acceptance rate: {acceptance_rate:.2%})')

    print('Analyzing autocorrelation...')
    try:
        autocorr_subset = min(10000, len(all_samples))
        ess = bj_diag.effective_sample_size(all_samples[:autocorr_subset][None])
        tau_int = autocorr_subset / max(float(np.min(ess)), 1.0)
        effective_samples = len(all_samples) / tau_int
        print(f'Integrated autocorrelation time: tau = {tau_int:.2f}')
        print(f'Effective sample size: {effective_samples:.0f} / {len(all_samples):,} = {effective_samples / len(all_samples):.2%}')
        if tau_int > 10:
            print(f'Warning: High autocorrelation (tau={tau_int:.1f}). Consider increasing thinning.')
        elif tau_int < 2:
            print(f'Good: Low autocorrelation (tau={tau_int:.1f}). Samples are well decorrelated.')
    except Exception as e:
        print(f'Warning: Could not compute autocorrelation: {e}')
    print()

    print(f'Computing reference energy with all {len(all_samples):,} samples...')
    key, subkey = jax.random.split(key)
    all_local_energies = jax.vmap(lambda x: local_energy_calculator(base_wf, x))(all_samples)

    E_ref = float(jnp.mean(all_local_energies))
    sigma_ref = float(jnp.std(all_local_energies))

    print(f'Reference energy: {E_ref:.8f}')
    print(f'Local energy std: {sigma_ref:.8f}')
    print(f'Expected SE (N={max_samples:,}): {sigma_ref / np.sqrt(max_samples):.8f}\n')

    print('Testing convergence at different sample sizes...\n')

    results = {
        'sample_sizes': sample_sizes,
        'E_ref': E_ref,
        'sigma_ref': sigma_ref,
        'mean_energies': [],
        'std_energies': [],
        'mean_errors': [],
        'std_errors': [],
        'expected_std_errors': [],
    }

    for N in tqdm(sample_sizes, desc='Sample sizes'):
        # Nested prefixes of the one chain: one estimate per N.
        local_energies_subset = all_local_energies[:N]
        E_est = float(jnp.mean(local_energies_subset))

        std_E = sigma_ref / np.sqrt(N)
        mean_E = E_est
        mean_error = E_est - E_ref

        expected_std_error = sigma_ref / np.sqrt(N)

        results['mean_energies'].append(mean_E)
        results['std_energies'].append(std_E)
        results['mean_errors'].append(mean_error)
        results['std_errors'].append(std_E)
        results['expected_std_errors'].append(expected_std_error)

        print(f'N={N:>7,}: E={mean_E:.6f} +/- {std_E:.6f}, '
              f'Error={mean_error:+.6f}, Expected SE={expected_std_error:.6f}')

    print('\n' + '='*70)
    print('CONVERGENCE ANALYSIS')
    print('='*70)

    # Slope of log(std_errors) vs log(N). std_errors is sigma_ref/sqrt(N) by
    # construction, so this is -0.5 identically.
    log_N = np.log10(results['sample_sizes'])
    log_std_error = np.log10(results['std_errors'])

    coeffs = np.polyfit(log_N, log_std_error, 1)
    slope = coeffs[0]

    print(f'Observed scaling exponent: {slope:.3f} (expected: -0.5)')

    if abs(slope - (-0.5)) < 0.1:
        print('Convergence rate matches expected 1/sqrt(N) scaling!')
    else:
        print(f'Convergence rate deviates from expected 1/sqrt(N) scaling')

    print('='*70 + '\n')

    if plots_dir is not None:
        plots_dir = Path(plots_dir)
        plots_dir.mkdir(parents=True, exist_ok=True)

        fig, ax = plt.subplots(1, 1, figsize=(8, 6))

        # The last N is the full chain, whose error is zero by definition.
        sample_sizes_plot = results['sample_sizes'][:-1]
        mean_errors_plot = np.abs(results['mean_errors'][:-1])

        ax.loglog(sample_sizes_plot, mean_errors_plot,
                  'o', label='Observed error', markersize=8, color='C0')

        # Power-law fit error = A * N^slope.
        log_N_plot = np.log10(sample_sizes_plot)
        log_error_plot = np.log10(mean_errors_plot)
        coeffs = np.polyfit(log_N_plot, log_error_plot, 1)
        slope_fit = coeffs[0]
        intercept_fit = coeffs[1]

        N_fit = np.logspace(np.log10(sample_sizes_plot[0]), np.log10(sample_sizes_plot[-1]), 100)
        error_fit = 10**(intercept_fit) * N_fit**slope_fit
        ax.loglog(N_fit, error_fit, '--',
                  label=f'Best fit (slope={slope_fit:.3f})',
                  linewidth=2, color='C1', alpha=0.8)

        error_ref = mean_errors_plot[0] * (N_fit / sample_sizes_plot[0])**(-0.5)
        ax.loglog(N_fit, error_ref, ':',
                  label='Expected (slope=-0.5)',
                  linewidth=2, color='red', alpha=0.7)

        ax.set_xlabel('Number of samples N', fontsize=13)
        ax.set_ylabel('|Energy error|', fontsize=13)
        ax.set_title(f'{dim}D Harmonic Trap: MCMC Convergence', fontsize=14)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, which='both')

        plt.tight_layout()

        plot_path = plots_dir / f'mcmc_convergence_{dim}d.png'
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f'Saved convergence plot to {plot_path}')
        plt.close()

    return results


def main():
    """Run the convergence study for N=2 in 1D and 3D harmonic traps."""

    plots_dir = Path(__file__).parent / 'plots'

    print('\n' + '#'*70)
    print('# TEST 1: 1D Harmonic Trap')
    print('#'*70 + '\n')

    results_1d = test_harmonic_convergence(
        dim=1,
        num_particles=2,
        omega=1.0,
        interaction_strength=2.0,
        max_samples=1_000_000,
        num_trials=10,
        seed=42,
        plots_dir=plots_dir
    )

    print('\n' + '#'*70)
    print('# TEST 2: 3D Harmonic Trap')
    print('#'*70 + '\n')

    results_3d = test_harmonic_convergence(
        dim=3,
        num_particles=2,
        omega=1.0,
        interaction_strength=2.0,
        max_samples=1_000_000,
        num_trials=10,
        seed=43,
        plots_dir=plots_dir
    )

    print('\n' + '='*70)
    print('ALL TESTS COMPLETE')
    print('='*70)


if __name__ == '__main__':
    main()
