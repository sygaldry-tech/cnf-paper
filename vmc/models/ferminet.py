"""FermiNet layer and input features used by FermiNetVectorField.

Follows FermiNet (Pfau et al., Phys. Rev. Research 2, 033429, 2020):
https://doi.org/10.1103/PhysRevResearch.2.033429
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray


def ferminet_input_features(x: Array, eps: float = 1e-10) -> tuple[Array, Array]:
    """Construct electron-electron pairwise features.

    Args:
        x: Electron positions [N, D]
        eps: Small constant for numerical stability

    Returns:
        ee_vectors: Electron-electron displacement vectors [N, N, D], zero on the diagonal
        ee_distances: Electron-electron distances [N, N, 1]
    """
    num_electrons = x.shape[0]

    r_ij = x[:, None, :] - x[None, :, :]  # [N, N, D], r_ij = x_i - x_j
    d_ij = jnp.sqrt(jnp.sum(r_ij**2, axis=-1, keepdims=True) + eps**2)  # safe norm

    mask = ~jnp.eye(num_electrons, dtype=bool)[:, :, None]
    r_ij = jnp.where(mask, r_ij, 0.0)  # zero self-interaction on the diagonal

    return r_ij, d_ij


class FermiNetLayer(eqx.Module):
    """Single FermiNet layer with one-electron and two-electron streams.

    Following Algorithm 1 of the FermiNet paper, with widths constant across layers:
        h_i  <- h_i  + tanh(W_one [h_i, mean_j h_j, mean_j h_ij])
        h_ij <- h_ij + tanh(W_two h_ij)
    """

    w_one: eqx.nn.Linear  # one-electron stream
    w_two: eqx.nn.Linear  # two-electron stream

    hidden_dim_one: int = eqx.field(static=True)
    hidden_dim_two: int = eqx.field(static=True)

    def __init__(
        self,
        key: PRNGKeyArray,
        hidden_dim_one: int,
        hidden_dim_two: int,
    ):
        key_one, key_two = jax.random.split(key)

        self.hidden_dim_one = hidden_dim_one
        self.hidden_dim_two = hidden_dim_two

        # Input is [h_one, mean(h_one), aggregated h_two]
        one_input_dim = 2 * hidden_dim_one + hidden_dim_two
        self.w_one = eqx.nn.Linear(one_input_dim, hidden_dim_one, key=key_one)
        self.w_two = eqx.nn.Linear(hidden_dim_two, hidden_dim_two, key=key_two)

    def __call__(
        self,
        h_one: Array,
        h_two: Array
    ) -> tuple[Array, Array]:
        """Update one- and two-electron streams.

        Args:
            h_one: One-electron features [N, hidden_dim_one]
            h_two: Two-electron features [N, N, hidden_dim_two]
        """
        two_to_one = jnp.mean(h_two, axis=1)  # [N, hidden_dim_two]
        mean_one = jnp.broadcast_to(jnp.mean(h_one, axis=0, keepdims=True), h_one.shape)

        h_one_input = jnp.concatenate([h_one, mean_one, two_to_one], axis=-1)
        h_one_update = jax.nn.tanh(jax.vmap(self.w_one)(h_one_input))
        h_one_new = h_one + h_one_update

        h_two_update = jax.nn.tanh(jax.vmap(jax.vmap(self.w_two))(h_two))
        h_two_new = h_two + h_two_update

        return h_one_new, h_two_new
