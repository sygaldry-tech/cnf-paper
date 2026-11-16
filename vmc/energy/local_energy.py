"""Local energy computation for VMC."""

import equinox as eqx
import jax
from jaxtyping import Array

from vmc.energy import kinetic_energy, kinetic_energy_augmented, map_over_batch


class LocalEnergy(eqx.Module):
    """Local energy E_loc(x) = (H psi)(x) / psi(x) = T_loc(x) + V(x).

    Accepts a single configuration [N, D] or a batch [batch, N, D].
    """

    potential_fn: callable = eqx.field(static=True)
    chunk_size: int = eqx.field(static=True)
    use_augmented_dynamics: bool = eqx.field(static=True)
    sample_chunk_size: int = eqx.field(static=True)

    def __init__(self, potential_fn, chunk_size: int = 1, use_augmented_dynamics: bool = False, sample_chunk_size: int = None):
        """Initialize local energy calculator.

        Args:
            potential_fn: Function that computes V(x) for configuration x.
                Should take x: Array[N, D] and return scalar energy.
            chunk_size: Number of basis vectors to vmap over in parallel when
                computing the kinetic energy Laplacian. chunk_size=1 is fully
                sequential; chunk_size=N*D is fully parallel (most memory).
                Not used when use_augmented_dynamics=True.
            use_augmented_dynamics: If True, compute T_loc by the augmented ODE
                (kinetic_energy_augmented); requires a FlowWavefunction.
            sample_chunk_size: Number of samples to process in parallel when
                vmapping over the batch. None means all samples at once.
                batch_size must be divisible by sample_chunk_size.
        """
        self.potential_fn = potential_fn
        self.chunk_size = chunk_size
        self.use_augmented_dynamics = use_augmented_dynamics
        self.sample_chunk_size = sample_chunk_size

    def __call__(self, wavefunction, x: Array) -> Array:
        """Compute local energy E_loc(x) = T_loc(x) + V(x).

        Args:
            wavefunction: Wavefunction object with log_psi method
            x: Configuration of shape [N, D] or batch of shape [batch, N, D]

        Returns:
            Local energy as a scalar or array of shape [batch]
        """
        if x.ndim == 3 and self.sample_chunk_size is not None:
            assert x.shape[0] % self.sample_chunk_size == 0, (
                f"batch size {x.shape[0]} must be divisible by sample_chunk_size {self.sample_chunk_size}"
            )

        if self.use_augmented_dynamics:
            T = map_over_batch(lambda xi: kinetic_energy_augmented(wavefunction, xi), x, self.sample_chunk_size)
        else:
            T = kinetic_energy(wavefunction, x, self.chunk_size, self.sample_chunk_size)

        V = map_over_batch(self.potential_fn, x, self.sample_chunk_size)

        return T + V