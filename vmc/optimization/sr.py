"""Stochastic Reconfiguration (SR) for VMC.

Inverts the quantum geometric tensor S = O^T @ O (N_p x N_p) with the same soft
pseudo-inverse as MinSR. Cheaper than MinSR when N_samples >= N_params.
"""

import time
from typing import Tuple, Dict, Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from .gradient_utils import compute_grads_and_energy, compute_energy_gradient, log_wf_fn
from .pytree_utils import unflatten_params


@eqx.filter_jit
def compute_natural_gradient_sr(
    local_energies: Array,
    grad_log_abs: Array,
    rpinv: float = 1e-6,
    apinv: float = 0.0,
) -> Tuple[Array, Dict[str, Array]]:
    """Compute natural gradient using standard SR (inverts S = O^T @ O, N_p x N_p).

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


    O_mean = jnp.mean(grad_log_abs, axis=0)
    O_centered = grad_log_abs - O_mean[None, :]
    O = O_centered / jnp.sqrt(N_s)  # [N_s, N_p]


    E_mean = jnp.mean(local_energies)
    E_centered = local_energies - E_mean
    epsilon = E_centered / jnp.sqrt(N_s)  # [N_s]

    S = O.T @ O  # quantum geometric tensor, [N_p, N_p]

    eigenvalues, eigenvectors = jnp.linalg.eigh(S)

    lambda_max = jnp.max(jnp.abs(eigenvalues))
    cutoff = rpinv * lambda_max + apinv
    abs_evals = jnp.abs(eigenvalues)
    safe_denom = jnp.where(abs_evals > 0,
        eigenvalues * (1.0 + (cutoff / (abs_evals + 1e-30))**6),
        1.0)
    lambda_inv = jnp.where(abs_evals > 0, 1.0 / safe_denom, 0.0)

    rhs = O.T @ epsilon  # [N_p], grad_theta(E) / 2

    # delta_theta = S^+ @ rhs = V @ diag(lambda_inv) @ V^T @ rhs
    natural_grad = eigenvectors @ (lambda_inv * (eigenvectors.T @ rhs))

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


def sr_step(
    wavefunction: Any,
    energy_calculator: Any,
    learning_rate: float,
    rpinv: float = 1e-6,
    apinv: float = 0.0,
    max_update_norm: float = None,
    verbose: bool = False,
    samples: Array = None,
) -> Tuple[Any, Dict[str, float]]:
    """Perform one SR optimization step.

    Args:
        wavefunction: Wavefunction with log_psi(x) method
        energy_calculator: Energy calculator (e.g., LocalEnergy)
        learning_rate: Learning rate
        rpinv: Relative pseudo-inverse cutoff (shared with MinSR).
        apinv: Absolute pseudo-inverse cutoff (shared with MinSR).
        max_update_norm: Clip update norm to this value
        verbose: Print timing and diagnostic information
        samples: Particle configurations [batch, num_particles, dim]; batch must
            be divisible by the local device count

    Returns:
        (new_wavefunction, metrics)
    """
    if samples is None:
        raise ValueError("samples must be provided.")

    K = jax.local_device_count()
    N_s_in = samples.shape[0]
    samples = samples.reshape(K, N_s_in // K, *samples.shape[1:])

    t0 = time.time()
    grad_log_abs, local_energies = compute_grads_and_energy(
        log_wf_fn, wavefunction, samples, energy_calculator,
    )

    if jax.process_count() > 1:
        grad_log_abs   = jax.device_get(grad_log_abs)
        local_energies = jax.device_get(local_energies)
    else:
        local_energies.block_until_ready()

    N_s = grad_log_abs.shape[0] * grad_log_abs.shape[1]
    grad_log_abs   = grad_log_abs.reshape(N_s, -1)
    local_energies = local_energies.reshape(N_s)

    if jax.process_count() > 1:
        from jax.experimental.multihost_utils import process_allgather
        grad_log_abs   = process_allgather(grad_log_abs,   tiled=True)
        local_energies = process_allgather(local_energies, tiled=True)
    t_ge = time.time() - t0

    t0 = time.time()
    natural_grad, sr_info = compute_natural_gradient_sr(
        local_energies, grad_log_abs, rpinv=rpinv, apinv=apinv,
    )
    natural_grad.block_until_ready()
    t_ng = time.time() - t0

    update_flat = -learning_rate * natural_grad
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

    scalars_jax = {
        'energy_mean': jnp.mean(local_energies),
        'energy_std': local_energy_std / jnp.sqrt(batch_size),
        'energy_var': local_energy_var / batch_size,
        'local_energy_std': local_energy_std,
        'local_energy_var': local_energy_var,
        'natural_grad_norm': jnp.linalg.norm(natural_grad),
        'update_norm': (update_norm_jax if max_update_norm is None
                        else jnp.minimum(update_norm_jax, max_update_norm)),
        **{k: v for k, v in sr_info.items() if hasattr(v, 'shape')},
    }
    scalars = {k: float(v) for k, v in jax.device_get(scalars_jax).items()}
    for k, v in sr_info.items():
        if not hasattr(v, 'shape'):
            scalars[k] = v

    if verbose:
        print(f"  [SR] Energy: {scalars['energy_mean']:8.4f} +/- {scalars['energy_std']:8.4f}")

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
        **{k: scalars.get(k, v) for k, v in sr_info.items()},
    }

    return new_wavefunction, metrics
