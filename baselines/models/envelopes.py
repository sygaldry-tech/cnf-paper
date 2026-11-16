"""Orbital envelopes for FermiNet orbitals in a harmonic trap.

Follows FermiNet (https://github.com/google-deepmind/ferminet).
"""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array


class OrbitalEnvelope(eqx.Module):
    """Anisotropic envelope, one per (determinant, orbital), applied inside the determinant.

    env_{k,i}(x_j) = exp(-|Sigma_{k,i} x_j|^2)

    Sigma is a trained [dim, dim] matrix per (k, i), centered on the trap. The
    exponent is squared, giving Gaussian decay under harmonic confinement.

    Args:
        num_determinants: Number of determinants k.
        num_orbitals: Orbitals i per determinant.
        dim: Spatial dimension.
        omega: Trap frequency, setting the initial scale Sigma = sqrt(omega/2) I,
            which reproduces the single-particle decay exp(-omega r^2 / 2).
    """

    sigma: Array  # [num_det, num_orb, dim, dim]

    def __init__(
        self,
        num_determinants: int,
        num_orbitals: int,
        dim: int,
        omega: float,
    ):
        eye = jnp.eye(dim) * jnp.sqrt(omega / 2.0)
        self.sigma = jnp.broadcast_to(
            eye, (num_determinants, num_orbitals, dim, dim)
        )

    def __call__(self, x: Array) -> Array:
        """Positions [N, D] -> envelope values [num_det, N, num_orb]."""
        u = jnp.einsum("kide,je->kijd", self.sigma, x)  # [num_det, num_orb, N, dim]
        u_squared = jnp.sum(u**2, axis=-1)  # [num_det, num_orb, N]
        return jnp.transpose(jnp.exp(-u_squared), (0, 2, 1))  # [num_det, N, num_orb]
