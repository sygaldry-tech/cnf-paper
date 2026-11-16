"""FermiNet wavefunction: psi(x) = sum_k det(Phi^k(x))."""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array


class FermiNetWavefunction(eqx.Module):
    """FermiNet wavefunction: a sum of determinants.

    psi(x) = sum_k det(Phi^k(x))

    Orbitals Phi^k depend on all electron positions, and include the envelope
    (applied in FermiNetCore).
    """

    network: eqx.Module  # FermiNetCore; returns orbitals [num_det, N, num_orb]

    def log_psi(self, x: Array) -> tuple[Array, Array]:
        """Returns (sign, log|psi(x)|) for electron positions x [N, D]."""
        orbitals = self.network(x)  # [num_det, N, num_orb]

        num_electrons = x.shape[0]
        num_orbitals = orbitals.shape[2]

        if num_electrons > num_orbitals:
            raise ValueError(
                f"More electrons ({num_electrons}) than orbitals ({num_orbitals}). "
                "Set num_orbitals >= num_electrons in FermiNetCore."
            )
        orbitals_square = orbitals[:, :, :num_electrons]  # [num_det, N, N]

        signs, log_abs_dets = jnp.linalg.slogdet(orbitals_square)  # [num_det,]

        if orbitals.shape[0] == 1:
            return signs[0], log_abs_dets[0]

        # Signed logsumexp over determinants. Returns (0.0, -inf) on exact
        # cancellation rather than log(0).
        max_log_det = jnp.max(log_abs_dets)
        sum_signed = jnp.sum(signs * jnp.exp(log_abs_dets - max_log_det))
        sign_total = jnp.sign(sum_signed)
        log_abs_psi = jnp.where(
            sum_signed == 0.0,
            -jnp.inf,
            jnp.log(jnp.abs(sum_signed)) + max_log_det,
        )

        return sign_total, log_abs_psi
