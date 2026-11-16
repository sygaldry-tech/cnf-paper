"""Slater determinant wavefunction for fermionic systems."""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray

from vmc.utils import metropolis_hastings


class SlaterWavefunction(eqx.Module):
    """Slater determinant wavefunction.

    For N fermions, the wavefunction is:
        psi(x_1, ..., x_N) = det[orbital_i(x_j)]

    where orbital_i are single-particle orbitals.
    """

    orbitals: list
    num_particles: int = eqx.field(static=True)
    dim: int = eqx.field(static=True)

    def __init__(self, orbitals: list, num_particles: int, dim: int):
        """Initialize Slater wavefunction.

        Args:
            orbitals: List of N single-particle orbital functions, each taking a
                position [D] and returning a scalar.
            num_particles: Number of particles N
            dim: Spatial dimensionality
        """
        self.orbitals = orbitals
        self.num_particles = num_particles
        self.dim = dim

    def _build_slater_matrix(self, x: Array) -> Array:
        """Build Slater matrix [N, N] where entry (i, j) = orbital_i(x_j)."""
        slater = jnp.stack([jax.vmap(orb)(x) for orb in self.orbitals])
        return slater

    def log_psi(self, x: Array) -> tuple[Array, Array]:
        """Compute (sign, log|psi(x)|) for particle positions x [N, D]."""
        slater_matrix = self._build_slater_matrix(x)
        sign, logabsdet = jnp.linalg.slogdet(slater_matrix)
        log_norm = -0.5 * jnp.sum(jnp.log(jnp.arange(1, self.num_particles + 1)))  # 1/sqrt(N!)
        return sign, logabsdet + log_norm

    def log_prob(self, x: Array) -> Array:
        """Compute log |psi(x)|^2 for MCMC sampling."""
        _, logabs = self.log_psi(x)
        return 2.0 * logabs

    def sample(
        self,
        key: PRNGKeyArray,
        num_samples: int,
        step_size: float = None,
        min_burn_in: int = None,
    ) -> Array:
        """Sample from the Born distribution |psi(x)|^2 using MCMC.

        step_size and min_burn_in default to the values set in metropolis_hastings.

        Returns:
            Samples of shape [num_samples, num_particles, dim]
        """
        key, subkey = jax.random.split(key)
        initial_state = 0.5 * jax.random.normal(subkey, shape=(self.num_particles, self.dim))
        kwargs = {k: v for k, v in dict(step_size=step_size, min_burn_in=min_burn_in).items() if v is not None}

        samples, _ = metropolis_hastings(
            log_prob_fn=self.log_prob,
            initial_state=initial_state,
            key=key,
            num_samples=num_samples,
            **kwargs,
        )
        return samples
