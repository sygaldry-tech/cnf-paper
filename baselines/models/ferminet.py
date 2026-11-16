"""FermiNet wavefunction network, a minimal reimplementation used as a baseline.

FermiNet was introduced in D. Pfau, J. S. Spencer, A. G. de G. Matthews and
W. M. C. Foulkes, "Ab initio solution of the many-electron Schroedinger
equation with deep neural networks", Phys. Rev. Research 2, 033429 (2020),
https://doi.org/10.1103/PhysRevResearch.2.033429. The reference
implementation, https://github.com/google-deepmind/ferminet, is far more
complete (spin channels, molecules and solids, KFAC, and later architectures)
and is the version to use for FermiNet itself.

This module is a simple baseline for comparison with the flow models. It is
written in Equinox from the 2020 paper, not built on the reference code, so
that FermiNet runs on the same harmonic-trap Hamiltonian, MinSR optimizer,
convergence criterion and inference routine as the flows.

Departures from the paper:
- Fully spin-polarized systems only: one spin channel, so the symmetric
  features are [h_i, mean_j h_j, mean_j h_ij].
- No nuclei: the one-electron inputs are [x_i, |x_i|], measured from the trap
  center, and the two-electron inputs are [r_ij, |r_ij|].
- Gaussian orbital envelopes suited to the harmonic trap (envelopes.py), in
  place of exponential envelopes around nuclei.
- Two details follow the reference implementation's defaults rather than the
  paper: residual updates are scaled by 1/sqrt(2), and the orbital layer has
  no bias.
"""

from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray

from baselines.models.envelopes import OrbitalEnvelope


def construct_input_features(x: Array) -> tuple[Array, Array]:
    """Construct electron-electron pairwise features.

    Args:
        x: Electron positions [N, D]

    Returns:
        ee_vectors: Electron-electron displacement vectors [N, N, D],
            r_ij = x_i - x_j, zero on the diagonal
        ee_distances: Electron-electron distances [N, N, 1], zero on the diagonal
    """
    num_electrons = x.shape[0]
    eye = jnp.eye(num_electrons)

    r_ij = x[:, None, :] - x[None, :, :]  # [N, N, D]
    # Add the identity before taking the norm so the diagonal is never
    # differentiated at zero, then mask it back out.
    d_ij = jnp.linalg.norm(r_ij + eye[..., None], axis=-1) * (1.0 - eye)

    r_ij = jnp.where(~eye.astype(bool)[:, :, None], r_ij, 0.0)
    return r_ij, d_ij[..., None]


def _residual(x: Array, y: Array) -> Array:
    """FermiNet's residual: (x + y) / sqrt(2) when shapes match, else y."""
    return (x + y) / jnp.sqrt(2.0) if x.shape == y.shape else y


def symmetric_features(h_one: Array, h_two: Array) -> Array:
    """Permutation-equivariant features [h_i, mean_j h_j, mean_j h_ij].

    Args:
        h_one: one-electron features [N, n1]
        h_two: two-electron features [N, N, n2]

    Returns:
        [N, 2*n1 + n2]
    """
    mean_one = jnp.broadcast_to(jnp.mean(h_one, axis=0, keepdims=True), h_one.shape)
    mean_two = jnp.mean(h_two, axis=1)  # over partners j, matching h_two[i, j] ~ x_i - x_j
    return jnp.concatenate([h_one, mean_one, mean_two], axis=-1)


class FermiNetLayer(eqx.Module):
    """One FermiNet layer.

    The one-electron stream maps the symmetric features through a linear layer
    and tanh; the two-electron stream maps h_two[i, j] alone. Both carry a
    residual connection where the shapes allow. w_two is None on the final layer.
    """

    w_one: eqx.nn.Linear
    w_two: Optional[eqx.nn.Linear]

    def __init__(
        self,
        key: PRNGKeyArray,
        in_dim_one: int,
        in_dim_two: int,
        hidden_dim_one: int,
        hidden_dim_two: Optional[int],
    ):
        key_one, key_two = jax.random.split(key)

        # Input is [h_one, mean(h_one), mean_j h_two]
        self.w_one = eqx.nn.Linear(
            2 * in_dim_one + in_dim_two, hidden_dim_one, key=key_one
        )
        self.w_two = (
            None if hidden_dim_two is None
            else eqx.nn.Linear(in_dim_two, hidden_dim_two, key=key_two)
        )

    def __call__(self, h_one: Array, h_two: Array) -> tuple[Array, Array]:
        """Update both streams. h_one [N, n1], h_two [N, N, n2]."""
        h_one_next = jax.nn.tanh(jax.vmap(self.w_one)(symmetric_features(h_one, h_two)))
        h_one = _residual(h_one, h_one_next)

        if self.w_two is not None:
            h_two_next = jax.nn.tanh(jax.vmap(jax.vmap(self.w_two))(h_two))
            h_two = _residual(h_two, h_two_next)

        return h_one, h_two


class FermiNetCore(eqx.Module):
    """FermiNet core: permutation-equivariant streams producing orbitals.

    The two-electron stream is not updated on the final layer, and the orbitals
    are a linear map of the one-electron stream.
    """

    layers: list
    orbital_linear: eqx.nn.Linear
    envelope: OrbitalEnvelope

    num_electrons: int = eqx.field(static=True)
    dim: int = eqx.field(static=True)
    num_determinants: int = eqx.field(static=True)
    num_orbitals: int = eqx.field(static=True)

    def __init__(
        self,
        key: PRNGKeyArray,
        num_electrons: int,
        dim: int = 3,
        num_layers: int = 4,
        hidden_dim_one: int = 256,
        hidden_dim_two: int = 32,
        num_determinants: int = 16,
        num_orbitals: int = None,
        omega: float = 1.0,
    ):
        """Initialize FermiNet core network.

        Args:
            key: PRNG key
            num_electrons: Number of electrons
            dim: Spatial dimension
            num_layers: Number of layers, counting the one that consumes the
                raw input features
            hidden_dim_one: One-electron stream width
            hidden_dim_two: Two-electron stream width
            num_determinants: Number of determinants to sum
            num_orbitals: Orbitals per determinant (defaults to num_electrons)
            omega: Trap frequency, setting the envelope's initial scale
        """
        self.num_electrons = num_electrons
        self.dim = dim
        self.num_determinants = num_determinants
        self.num_orbitals = num_orbitals if num_orbitals is not None else num_electrons

        keys = jax.random.split(key, num_layers + 1)

        # Raw features: [x_i, |x_i|] and [r_ij, |r_ij|], both dim + 1 wide.
        in_one, in_two = dim + 1, dim + 1
        self.layers = []
        for i in range(num_layers):
            is_last = i == num_layers - 1
            layer = FermiNetLayer(
                keys[i],
                in_dim_one=in_one,
                in_dim_two=in_two,
                hidden_dim_one=hidden_dim_one,
                hidden_dim_two=None if is_last else hidden_dim_two,
            )
            self.layers.append(layer)
            in_one = hidden_dim_one
            if not is_last:
                in_two = hidden_dim_two

        # No bias, matching bias_orbitals = False.
        self.orbital_linear = eqx.nn.Linear(
            hidden_dim_one,
            num_determinants * self.num_orbitals,
            use_bias=False,
            key=keys[-1],
        )

        self.envelope = OrbitalEnvelope(
            num_determinants, self.num_orbitals, dim, omega
        )

    def __call__(self, x: Array) -> Array:
        """Forward pass: electron positions [N, D] -> orbitals [num_det, N, num_orb]."""
        num_electrons = x.shape[0]

        ee_vectors, ee_distances = construct_input_features(x)
        h_two = jnp.concatenate([ee_vectors, ee_distances], axis=-1)  # [N, N, D+1]
        h_one = jnp.concatenate(
            [x, jnp.linalg.norm(x, axis=-1, keepdims=True)], axis=-1
        )  # [N, D+1]

        for layer in self.layers:
            h_one, h_two = layer(h_one, h_two)

        orbitals = jax.vmap(self.orbital_linear)(h_one)  # [N, num_det * num_orb]
        orbitals = orbitals.reshape(
            num_electrons, self.num_determinants, self.num_orbitals
        )
        orbitals = jnp.transpose(orbitals, (1, 0, 2))  # [num_det, N, num_orb]

        # Envelope multiplies each orbital inside the determinant
        return orbitals * self.envelope(x)
