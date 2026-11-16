"""Potential energy terms for quantum systems."""

import jax.numpy as jnp
from jaxtyping import Array


def harmonic_trap(x: Array, omega: float = 1.0) -> Array:
    """Compute harmonic trap potential energy.

    For N particles in D dimensions:
        V(x) = 0.5 * omega^2 * sum_i |x_i|^2

    Args:
        x: Particle positions [N, D]
        omega: Harmonic oscillator frequency
    """
    return 0.5 * omega**2 * jnp.sum(x**2)


def coulomb_interaction(x: Array, interaction_strength: float = 1.0) -> Array:
    """Compute Coulomb interaction energy between particles.

    Uses dimensionally appropriate form:
        - 1D: V(x) = sum(i<j) k |xi - xj|       (linear)
        - 2D: V(x) = sum(i<j) -k ln(|xi - xj|)  (logarithmic)
        - 3D: V(x) = sum(i<j) k / |xi - xj|     (inverse, standard Coulomb)

    where k is the interaction strength.

    Args:
        x: Particle positions [N, D]
        interaction_strength: Coulomb strength k. Set to 0 for non-interacting systems.
    """
    N, D = x.shape

    if N < 2:
        return 0.0

    diff = x[:, None, :] - x[None, :, :]  # [N, N, D]

    if D == 1:
        distances = jnp.abs(diff[:, :, 0])  # [N, N]
    else:
        distances = jnp.linalg.norm(diff, axis=-1)  # [N, N]

    upper_tri_mask = jnp.triu(jnp.ones((N, N)), k=1)  # i < j, avoids double counting

    if D == 1:
        potential = distances  # V(r) = k * r, no singularity
    elif D == 2:
        distances_safe = distances + jnp.eye(N) * 1e-10  # avoid log(0) on the diagonal
        potential = -jnp.log(distances_safe)  # V(r) = -k * ln(r)
    elif D == 3:
        distances_safe = distances + jnp.eye(N) * 1e-8  # avoid division by zero on the diagonal
        potential = 1.0 / distances_safe  # V(r) = k / r
    else:
        raise ValueError(f"Coulomb interaction not implemented for D={D} dimensions")

    energy = interaction_strength * jnp.sum(upper_tri_mask * potential)

    return energy

