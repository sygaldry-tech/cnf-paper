"""Gradient computation utilities for VMC optimization."""

from typing import Callable
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array

from .pytree_utils import flatten_params


def log_wf_fn(params, coords):
    """Module-level (params, x) -> log_psi, so its identity is stable and jit caches hit."""
    return params.log_psi(coords)


def check_normalization(wavefunction, base_samples: Array, prefix: str, warn_threshold: float = 5.0) -> float:
    """Estimate the integral of |psi_flow|^2, which should be 1, by importance sampling.

    Averages |psi_flow(z)|^2 / |psi_base(z)|^2 over base samples z ~ |psi_base|^2.

    Args:
        wavefunction: FlowWavefunction with .log_psi() and .base_wf.log_psi()
        base_samples: Samples from base distribution [batch, num_particles, dim]
        prefix: Log prefix string (e.g. "[SR]" or "[MinSR]")
        warn_threshold: Deviation percentage above which a warning is printed

    Returns:
        norm_estimate: Estimated normalization integral (should be approximately 1)
    """
    import time
    t0 = time.time()
    print(f"  {prefix} Checking normalization (importance sampling)...")

    _, log_abs_flow = jax.vmap(wavefunction.log_psi)(base_samples)
    _, log_abs_base = jax.vmap(lambda x: wavefunction.base_wf.log_psi(x))(base_samples)

    log_weight = 2 * (log_abs_flow - log_abs_base)
    norm_estimate = float(jnp.mean(jnp.exp(log_weight)))

    t1 = time.time()
    deviation_pct = abs(norm_estimate - 1.0) * 100
    status = "OK" if deviation_pct <= warn_threshold else "WARN"
    print(f"  {prefix}   Normalization check in {t1 - t0:.3f}s")
    print(f"  {prefix}   [{status}] Normalization: {norm_estimate:.6f} (deviation: {deviation_pct:.2f}%)")
    if deviation_pct > warn_threshold:
        print(f"  {prefix}   WARNING: Large normalization deviation! Check ODE solver tolerances.")

    return norm_estimate


def _vmap_over_samples(fn, xs, sample_chunk_size):
    """vmap fn over the leading axis of xs, sample_chunk_size at a time (None: all at once).

    xs.shape[0] must be divisible by sample_chunk_size.
    """
    if sample_chunk_size is None:
        return jax.vmap(fn)(xs)
    batch = xs.shape[0]
    xs_c = xs.reshape(batch // sample_chunk_size, sample_chunk_size, *xs.shape[1:])
    out_c = jax.lax.map(jax.vmap(fn), xs_c)
    return jax.tree.map(lambda r: r.reshape(batch, *r.shape[2:]), out_c)


def compute_log_wf_gradients(
    log_wf_fn: Callable[[Array, Array], tuple[Array, Array]],
    params: Array,
    samples: Array,
    sample_chunk_size: int = None,
) -> Array:
    """Compute gradients of log|psi| with respect to parameters.

    Wavefunctions are real (sign is +1 or -1), so there is no phase gradient.

    Args:
        log_wf_fn: Function (params, sample) -> (sign, logabs)
        params: Neural network parameters (Equinox pytree)
        samples: Particle configurations [batch, num_particles, dim]
        sample_chunk_size: If not None, process this many samples at a time

    Returns:
        grad_log_abs: Gradients of log|psi| [batch, num_params]
    """
    diff_params, static_params = eqx.partition(params, eqx.is_array)

    def log_abs_single_sample(sample):
        def log_abs_fn(p_diff):
            p = eqx.combine(p_diff, static_params)
            sign, logabs = log_wf_fn(p, sample)
            return logabs
        return jax.grad(log_abs_fn)(diff_params)

    return flatten_params(_vmap_over_samples(log_abs_single_sample, samples, sample_chunk_size))


@eqx.filter_pmap(axis_name='devices', in_axes=(None, None, 0, None))
def compute_grads_and_energy(
    log_wf_fn: Callable,
    wavefunction,
    samples: Array,
    energy_calculator,
) -> tuple[Array, Array]:
    """Compute log|psi| parameter gradients and local energies in one compiled call.

    pmapped over the 'devices' axis; sample chunking follows
    energy_calculator.sample_chunk_size.

    Args:
        log_wf_fn: Function (params, sample) -> (sign, logabs)
        wavefunction: Neural network parameters (Equinox pytree)
        samples: Particle configurations [K, batch/K, num_particles, dim], K local devices
        energy_calculator: LocalEnergy instance

    Returns:
        grad_log_abs: Gradients of log|psi| [K, batch/K, num_params]
        local_energies: Local energies [K, batch/K]
    """
    sample_chunk_size = getattr(energy_calculator, 'sample_chunk_size', None)
    local_energies = energy_calculator(wavefunction, samples)
    grad_log_abs = compute_log_wf_gradients(
        log_wf_fn, wavefunction, samples,
        sample_chunk_size=sample_chunk_size,
    )
    return grad_log_abs, local_energies


def compute_energy_gradient(
    local_energies: Array,
    grad_log_abs: Array,
) -> Array:
    """Compute gradient of energy expectation with respect to parameters.

    For real wavefunctions:
        d(E)/d(theta_k) = 2 * mean((E_local - mean(E)) * d(log|psi|)/d(theta_k))

    Args:
        local_energies: Local energies E_local [batch]
        grad_log_abs: Gradients d(log|psi|)/d(theta) [batch, num_params]

    Returns:
        Energy gradient [num_params]
    """
    E_mean = jnp.mean(local_energies)
    E_centered = local_energies - E_mean  # [batch]
    return 2.0 * jnp.mean(E_centered[:, None] * grad_log_abs, axis=0)
