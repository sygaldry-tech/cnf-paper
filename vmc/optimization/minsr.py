"""Minimum-step Stochastic Reconfiguration (MinSR) for VMC.

Costs O(N_p N_s^2 + N_s^3) rather than SR's O(N_p^3), for N_p > N_s.

Reference: Chen & Heyl, Nature Physics 20, 1476-1481 (2024),
https://doi.org/10.1038/s41567-024-02566-1
"""

from typing import Tuple, Dict, Any
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from .gradient_utils import compute_grads_and_energy, compute_energy_gradient, log_wf_fn
from .pytree_utils import unflatten_params


@eqx.filter_jit
def compute_natural_gradient_minsr(
    local_energies: Array,
    grad_log_abs: Array,
    rpinv: float = 1e-6,
    apinv: float = 0.0,
) -> Tuple[Array, Dict[str, Array]]:
    """Compute the natural gradient by MinSR.

    Inverts T = O @ O^T (N_s x N_s) in place of S = O^T @ O (N_p x N_p):
        delta_theta = O^T @ T^+ @ epsilon,  epsilon = (E_loc - mean(E_loc)) / sqrt(N_s)
    which equals the SR solution S^+ @ O^T @ epsilon.

    Args:
        local_energies: Local energies E_loc [batch]
        grad_log_abs: Gradients d(log|psi|)/d(theta) [batch, num_params]
        rpinv: Relative pseudo-inverse cutoff
        apinv: Absolute pseudo-inverse cutoff

    Returns:
        natural_grad: Natural gradient delta_theta [num_params]
        info: Dictionary with JAX scalar diagnostics
    """
    N_s = grad_log_abs.shape[0]
    N_p = grad_log_abs.shape[1]


    # O_k = d(log|psi|)/d(theta_k), centered (real for real wavefunctions)
    O_mean = jnp.mean(grad_log_abs, axis=0)
    O_centered = grad_log_abs - O_mean[None, :]
    O = O_centered / jnp.sqrt(N_s)  # [N_s, N_p]


    E_mean = jnp.mean(local_energies)
    E_centered = local_energies - E_mean
    epsilon = E_centered / jnp.sqrt(N_s)  # [N_s]

    T = O @ O.T  # neural tangent kernel, [N_s, N_s], real symmetric

    eigenvalues, eigenvectors = jnp.linalg.eigh(T)

    # Soft cutoff pseudo-inverse (Eq. 23 of the MinSR paper):
    # lambda_i^+ = [lambda_i * (1 + (c / |lambda_i|)^6)]^(-1)
    lambda_max = jnp.max(jnp.abs(eigenvalues))
    cutoff = rpinv * lambda_max + apinv
    abs_evals = jnp.abs(eigenvalues)
    safe_denom = jnp.where(abs_evals > 0,
        eigenvalues * (1.0 + (cutoff / (abs_evals + 1e-30))**6),
        1.0)
    lambda_inv = jnp.where(abs_evals > 0, 1.0 / safe_denom, 0.0)

    # T^+ @ epsilon = V @ diag(lambda_inv) @ V^T @ epsilon
    T_inv_epsilon = eigenvectors @ (lambda_inv * (eigenvectors.T @ epsilon))

    natural_grad = O.T @ T_inv_epsilon  # [N_p]

    # Diagnostics stay JAX scalars to avoid device-to-host stalls
    nat_grad_norm = jnp.linalg.norm(natural_grad)
    grad_E = compute_energy_gradient(local_energies, grad_log_abs)
    grad_norm = jnp.linalg.norm(grad_E)
    n_large_eigenvalues = jnp.sum(jnp.abs(eigenvalues) >= cutoff)
    condition_number = lambda_max / (jnp.min(jnp.abs(eigenvalues)) + 1e-30)

    info = {
        'N_s': N_s,
        'N_p': N_p,
        'eigenvalue_max': lambda_max,
        'eigenvalue_min': jnp.min(jnp.abs(eigenvalues)),
        'condition_number': condition_number,
        'cutoff': cutoff,
        'effective_rank': n_large_eigenvalues,
        'gradient_amplification': nat_grad_norm / (grad_norm + 1e-20),
        'grad_norm': grad_norm,
    }

    return natural_grad, info


def minsr_step(
    wavefunction: Any,
    energy_calculator: Any,
    learning_rate: float,
    rpinv: float = 1e-6,
    apinv: float = 0.0,
    max_update_norm: float = None,
    verbose: bool = False,
    samples: Array = None,
) -> Tuple[Any, Dict[str, float]]:
    """Perform one MinSR optimization step.

    Args:
        wavefunction: Wavefunction with log_psi(x) method
        energy_calculator: Energy calculator (e.g., LocalEnergy)
        learning_rate: Learning rate
        rpinv: Relative pseudo-inverse cutoff; roughly caps the condition number
               of T at 1/rpinv.
        apinv: Absolute pseudo-inverse cutoff, added to rpinv * lambda_max.
        max_update_norm: Clip update norm to this value
        verbose: Print timing and diagnostic information
        samples: Particle configurations [batch, num_particles, dim]; batch must
            be divisible by the local device count

    Returns:
        (new_wavefunction, metrics)
    """
    if samples is None:
        raise ValueError("samples must be provided.")
    import time

    K = jax.local_device_count()

    # Reshape [N_s, N, D] to [K, N_s/K, N, D] for pmap
    N_s_in = samples.shape[0]
    samples = samples.reshape(K, N_s_in // K, *samples.shape[1:])

    if verbose:
        print("  [MinSR] Computing wavefunction gradients and local energies...")
    t0 = time.time()

    grad_log_abs, local_energies = compute_grads_and_energy(
        log_wf_fn, wavefunction, samples, energy_calculator,
    )

    # Multi-process pmap outputs cannot be reshaped directly: fetch the local
    # shards to host first, then allgather.
    if jax.process_count() > 1:
        grad_log_abs   = jax.device_get(grad_log_abs)
        local_energies = jax.device_get(local_energies)
    else:
        local_energies.block_until_ready()

    N_s = grad_log_abs.shape[0] * grad_log_abs.shape[1]
    grad_log_abs   = grad_log_abs.reshape(N_s, -1)   # [K, N_s/K, N_p] to [N_s, N_p]
    local_energies = local_energies.reshape(N_s)      # [K, N_s/K] to [N_s]

    if jax.process_count() > 1:
        from jax.experimental.multihost_utils import process_allgather
        grad_log_abs   = process_allgather(grad_log_abs,   tiled=True)
        local_energies = process_allgather(local_energies, tiled=True)
    t_ge = time.time() - t0
    if verbose:
        print(f"  [MinSR]   Gradients and energies computed in {t_ge:.3f}s")

    if verbose:
        print("  [MinSR] Computing natural gradient...")
    t0 = time.time()

    natural_grad, minsr_info = compute_natural_gradient_minsr(
        local_energies, grad_log_abs,
        rpinv=rpinv,
        apinv=apinv,
    )

    natural_grad.block_until_ready()
    t_ng = time.time() - t0

    update_flat = -learning_rate * natural_grad

    # Clip the update norm on device
    update_norm_jax = jnp.linalg.norm(update_flat)
    if max_update_norm is not None:
        scale = jnp.where(update_norm_jax > max_update_norm,
                          max_update_norm / update_norm_jax, 1.0)
        update_flat = update_flat * scale

    diff_params, static_params = eqx.partition(wavefunction, eqx.is_array)
    update_tree = unflatten_params(update_flat, diff_params)
    new_diff_params = jax.tree.map(lambda p, u: p + u, diff_params, update_tree)
    new_wavefunction = eqx.combine(new_diff_params, static_params)

    batch_size = local_energies.shape[0]
    local_energy_var = jnp.var(local_energies)
    local_energy_std = jnp.std(local_energies)

    # One device_get for all scalars rather than a host transfer per float().
    scalars_jax = {
        'energy_mean': jnp.mean(local_energies),
        'energy_std': local_energy_std / jnp.sqrt(batch_size),
        'energy_var': local_energy_var / batch_size,
        'local_energy_std': local_energy_std,
        'local_energy_var': local_energy_var,
        'natural_grad_norm': jnp.linalg.norm(natural_grad),
        'update_norm': (update_norm_jax if max_update_norm is None
                        else jnp.minimum(update_norm_jax, max_update_norm)),
        **{k: v for k, v in minsr_info.items() if hasattr(v, 'shape')},
    }
    scalars = {k: float(v) for k, v in jax.device_get(scalars_jax).items()}
    # Non-array entries from minsr_info (N_s, N_p) pass through as-is
    for k, v in minsr_info.items():
        if not hasattr(v, 'shape'):
            scalars[k] = v

    if verbose:
        print(f"  [MinSR]   Natural gradient computed in {t_ng:.3f}s")
        print(f"  [MinSR]   Energy: {scalars['energy_mean']:8.4f} +/- {scalars['energy_std']:8.4f}")
        print(f"  [MinSR]   Gradient norms: ||grad_E|| = {scalars['grad_norm']:.2e}, "
              f"||nat_grad|| = {scalars['natural_grad_norm']:.2e}")
        if max_update_norm is not None and scalars['update_norm'] >= max_update_norm:
            print(f"  [MinSR] WARNING: Update clipped to max_update_norm={max_update_norm}")

    metrics = {
        'energy_mean': scalars['energy_mean'],
        'energy_std': scalars['energy_std'],
        'energy_var': scalars['energy_var'],
        'local_energy_std': scalars['local_energy_std'],
        'local_energy_var': scalars['local_energy_var'],
        'grad_norm': scalars['grad_norm'],
        'natural_grad_norm': scalars['natural_grad_norm'],
        'update_norm': scalars['update_norm'],
        'gradient_and_energy_time': t_ge,
        'natural_gradient_time': t_ng,
        'local_energies': np.array(jax.device_get(local_energies)),
        **{k: scalars.get(k, v) for k, v in minsr_info.items()},
    }

    return new_wavefunction, metrics
