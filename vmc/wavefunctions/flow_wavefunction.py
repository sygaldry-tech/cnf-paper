"""Flow-transformed wavefunction using normalizing flows."""

import equinox as eqx
from jaxtyping import Array

from vmc.models import CNF


class FlowWavefunction(eqx.Module):
    """Wavefunction transformed by a normalizing flow.

    psi(x) = psi_base(z) * |det(dz/dx)|^(1/2),  z = f^-1(x)

    base_wf is static, so its parameters (e.g. the Jastrow b) are never trained:
    the pregenerated base samples are drawn from it and would go stale.
    """

    base_wf: eqx.Module = eqx.field(static=True)  # frozen: never optimized
    bijector: CNF
    num_particles: int = eqx.field(static=True)
    dim: int = eqx.field(static=True)

    def __init__(self, base_wf: eqx.Module, bijector: CNF):
        self.base_wf = base_wf
        self.bijector = bijector
        self.num_particles = base_wf.num_particles
        self.dim = base_wf.dim

    def log_psi(self, x: Array) -> tuple[Array, Array]:
        """Compute (sign, log|psi(x)|)."""
        z, logdet_inv = self.bijector.inverse_and_log_det(x)
        sign, logabs_base = self.base_wf.log_psi(z)
        logabs = logabs_base + 0.5 * logdet_inv
        return sign, logabs

    def log_prob(self, x: Array) -> Array:
        """Compute log |psi(x)|^2."""
        _, logabs = self.log_psi(x)
        return 2.0 * logabs

    def sample(
        self,
        base_samples: Array,
        return_log_det: bool = False,
    ) -> Array | tuple[Array, Array]:
        """Transform base samples through the flow. Returns x, or (x, logdet) if return_log_det."""
        if return_log_det:
            return self.bijector.forward_and_log_det(base_samples)
        return self.bijector.forward(base_samples)

    def sample_and_log_psi(self, base_samples: Array) -> tuple[Array, Array, Array]:
        """Transform base samples and compute (x, sign, log|psi|) in one forward ODE pass."""
        z = base_samples
        x, logdet_fwd = self.bijector.forward_and_log_det(z)

        sign, logabs_base = self.base_wf.log_psi(z)

        # logdet_fwd = log|det dx/dz| = -log|det dz/dx|
        logabs = logabs_base - 0.5 * logdet_fwd

        return x, sign, logabs
