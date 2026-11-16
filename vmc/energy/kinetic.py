"""Local kinetic energy T_loc(x) = -1/2 sum_i (laplacian_i(psi)(x)) / psi(x)."""

import folx
import jax
import jax.numpy as jnp
from folx.api import FwdJacobian, FwdLaplArray as _FwdLaplArray
from jaxtyping import Array


def laplacian_of_scalar(fn, x: Array, chunk_size: int = None) -> tuple[Array, Array]:
    """Compute gradient and Laplacian of a scalar function at x.

    Uses forward-over-reverse AD: one VJP for the gradient, then chunked
    vmap over basis vectors for the Laplacian. chunk_size controls the
    parallelism/memory tradeoff:
      - chunk_size=1: fully sequential (equivalent to lax.scan), O(ND) memory
      - chunk_size=ND: fully parallel (nested vmap), O((ND)^2) memory
      - chunk_size=k: vmap k basis vectors at a time, O(k*ND) memory

    Args:
        fn: Scalar-valued function of x with shape [N, D]
        x: Input array of shape [N, D]
        chunk_size: Number of basis vectors to process in parallel.

    Returns:
        grad: Gradient of fn w.r.t. x, shape [N, D]
        laplacian: Scalar Laplacian, sum_i d^2(fn)/d(x_i)^2
    """
    x_flat = x.ravel()
    n_dims = x_flat.shape[0]
    if chunk_size is None:
        chunk_size = n_dims

    def fn_flat(x_flat_):
        return fn(x_flat_.reshape(x.shape))

    grad_fn = jax.grad(fn_flat)
    grad_flat, grad_fn_jvp = jax.linearize(grad_fn, x_flat)

    # Pad basis to a multiple of chunk_size
    pad = (-n_dims) % chunk_size
    basis = jnp.eye(n_dims, dtype=x_flat.dtype)
    if pad > 0:
        basis = jnp.concatenate([basis, jnp.zeros((pad, n_dims), dtype=x_flat.dtype)], axis=0)

    n_padded = n_dims + pad
    num_chunks = n_padded // chunk_size
    basis_chunked = basis.reshape(num_chunks, chunk_size, n_dims)

    def process_chunk(chunk):
        return jax.vmap(grad_fn_jvp)(chunk)  # [chunk_size, n_dims]

    hvps = jax.lax.map(process_chunk, basis_chunked)  # [num_chunks, chunk_size, n_dims]
    hvps_flat = hvps.reshape(n_padded, n_dims)[:n_dims]  # [n_dims, n_dims]

    laplacian = jnp.trace(hvps_flat)

    return grad_flat.reshape(x.shape), laplacian


def map_over_batch(single_fn, x: Array, sample_chunk_size: int = None):
    """Apply single_fn to x [N, D], or over a batch x [B, N, D].

    single_fn should be a closure of one argument (any other arguments already
    bound), returning a scalar for a single configuration [N, D].

    Args:
        sample_chunk_size: Samples processed at a time via lax.map(vmap(...)).
            None = full vmap over the whole batch at once.
    """
    if x.ndim != 3:
        return single_fn(x)

    batch = x.shape[0]
    if sample_chunk_size is None:
        return jax.vmap(single_fn)(x)
    x_c = x.reshape(batch // sample_chunk_size, sample_chunk_size, *x.shape[1:])
    return jax.lax.map(jax.vmap(single_fn), x_c).reshape(batch)


def kinetic_and_grad_augmented(wavefunction, x: Array) -> tuple[Array, Array]:
    """Kinetic energy and grad_x log|psi| for a FlowWavefunction via the augmented ODE.

    Runs inverse_with_laplacian to obtain (z, S, c, log_det, g_ld, c_ld) in a
    single ODE solve, then applies the chain rule algebraically. All ODE outputs
    are stop_gradient'd so training gradients do not flow through the ODE.

    The gradient is returned alongside T_loc because it is available from the
    same solve at no extra cost.
    """
    N, D = x.shape

    z, S, c, log_det, g_ld, c_ld = jax.lax.stop_gradient(
        wavefunction.bijector.inverse_with_laplacian(x)
    )

    def log_abs_base(z_flat):
        _, logabs = wavefunction.base_wf.log_psi(z_flat.reshape(N, D))
        return logabs

    fwd_in_base = _FwdLaplArray(
        x=z.ravel(),
        jacobian=FwdJacobian.from_dense(S.T),
        laplacian=c,
    )
    fwd_base = folx.forward_laplacian(log_abs_base)(fwd_in_base)

    # Chain rule: gradient and Laplacian of log|psi_flow| with respect to x
    grad_log_psi      = fwd_base.jacobian.dense_array.ravel() + 0.5 * g_ld
    laplacian_log_psi = fwd_base.laplacian                    + 0.5 * c_ld

    T_loc = -0.5 * (laplacian_log_psi + jnp.sum(grad_log_psi ** 2))
    return T_loc, grad_log_psi.reshape(N, D)


def kinetic_energy_augmented(wavefunction, x: Array) -> Array:
    """Kinetic energy for a FlowWavefunction via the augmented ODE.

    See kinetic_and_grad_augmented for details; this discards the gradient.
    """
    T_loc, _ = kinetic_and_grad_augmented(wavefunction, x)
    return T_loc


def _kinetic_energy_single(wavefunction, x: Array, chunk_size: int = 1) -> Array:
    """Kinetic energy for a single configuration [N, D] via AD through log|psi|."""
    def log_abs_psi(x_):
        _, logabs = wavefunction.log_psi(x_)
        return logabs

    grad_log_psi, laplacian_log_psi = laplacian_of_scalar(log_abs_psi, x, chunk_size)
    return -0.5 * (laplacian_log_psi + jnp.sum(grad_log_psi ** 2))


def kinetic_energy(wavefunction, x: Array, chunk_size: int = 1, sample_chunk_size: int = None) -> Array:
    """Compute local kinetic energy for x [N, D] or a batch [B, N, D].

    T_loc = -1/2 * sum_i [laplacian_i(log|psi|) + (grad_i(log|psi|))^2]

    Args:
        chunk_size: Basis vectors vmapped in parallel for the Laplacian (1=sequential, N*D=full parallel).
        sample_chunk_size: Samples processed at a time via lax.map. None = full vmap.
    """
    fn = lambda xi: _kinetic_energy_single(wavefunction, xi, chunk_size)
    return map_over_batch(fn, x, sample_chunk_size)
