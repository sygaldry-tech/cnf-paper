"""FermiNet-style permutation-equivariant vector field v(x): [N, D] -> [N, D] for CNFs.

Follows FermiNet (Pfau et al., Phys. Rev. Research 2, 033429, 2020). The
forward pass costs O(N^2 * H) from the two-electron stream.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray

from vmc.models import FermiNetLayer, ferminet_input_features


class FermiNetVectorField(eqx.Module):
    """FermiNet-style permutation-equivariant vector field.

    Architecture:
        x [N, D]
          -> init projections (tanh)
        h_one [N, hidden_dim_one], h_two [N, N, hidden_dim_two]
          -> L x FermiNetLayer (residual, cross-stream communication)
        h_one [N, hidden_dim_one]
          -> Linear(hidden_dim_one, D)  [small init for near-identity CNF]
        v(x) [N, D]

    Inputs are positions x_i and displacements r_ij only; distances |r_ij| are
    not used.
    """

    init_one: eqx.nn.Linear
    init_two: eqx.nn.Linear
    layers: list
    output_linear: eqx.nn.Linear

    num_electrons: int = eqx.field(static=True)
    dim: int = eqx.field(static=True)
    hidden_dim_one: int = eqx.field(static=True)
    hidden_dim_two: int = eqx.field(static=True)

    def __init__(
        self,
        key: PRNGKeyArray,
        num_electrons: int,
        dim: int,
        num_layers: int = 3,
        hidden_dim_one: int = 64,
        hidden_dim_two: int = 16,
        final_layer_init_std: float = 1e-6,
    ):
        """Initialize FermiNetVectorField.

        Args:
            key: PRNG key
            num_electrons: Number of particles
            dim: Spatial dimension
            num_layers: Number of FermiNet interaction layers
            hidden_dim_one: One-electron stream width
            hidden_dim_two: Two-electron stream width
            final_layer_init_std: Output weight init std. Small values give near-zero
                vector field at init, starting the CNF close to the identity.
        """
        self.num_electrons = num_electrons
        self.dim = dim
        self.hidden_dim_one = hidden_dim_one
        self.hidden_dim_two = hidden_dim_two

        keys = jax.random.split(key, num_layers + 3)

        self.init_one = eqx.nn.Linear(dim, hidden_dim_one, key=keys[0])   # r_i -> H1
        self.init_two = eqx.nn.Linear(dim, hidden_dim_two, key=keys[1])   # r_ij -> H2

        self.layers = [
            FermiNetLayer(keys[2 + i], hidden_dim_one, hidden_dim_two)
            for i in range(num_layers)
        ]

        # Small init on the output projection for a near-identity CNF at start
        self.output_linear = eqx.tree_at(
            lambda l: (l.weight, l.bias),
            eqx.nn.Linear(hidden_dim_one, dim, key=keys[-1]),
            (
                jax.random.normal(keys[-1], (dim, hidden_dim_one)) * final_layer_init_std,
                jnp.zeros(dim),
            ),
        )

    def __call__(self, x: Array) -> Array:
        """Evaluate vector field v(x): [N, D] -> [N, D]."""
        ee_vectors, _ = ferminet_input_features(x)  # r_ij [N, N, D]

        h_one = jax.nn.tanh(jax.vmap(self.init_one)(x))                  # [N, H1]
        h_two = jax.nn.tanh(jax.vmap(jax.vmap(self.init_two))(ee_vectors))  # [N, N, H2]

        for layer in self.layers:
            h_one, h_two = layer(h_one, h_two)

        return jax.vmap(self.output_linear)(h_one)  # [N, D]

    def trace_jacobian(self, x: Array) -> Array:
        """Compute tr(dv/dx) exactly by hand-written forward-mode tangents.

        h_two updates use only h_two, and pairs never mix, so perturbing x_k
        touches only row k and column k of h_two at every layer. For each k the
        D tangent directions are propagated tracking only those 2N slices, for
        a total cost of O(N^2 * D * H) rather than O(N^3 * D * H).

        Args:
            x: Particle positions [N, D]

        Returns:
            Scalar trace value
        """
        N, D = x.shape

        # Forward pass, caching pre-tanh activations for the sech^2 factors below.
        ee_vectors, _ = ferminet_input_features(x)  # r_ij [N, N, D]

        pre_h_one_init = jax.vmap(self.init_one)(x)                      # [N, H1]
        pre_h_two_init = jax.vmap(jax.vmap(self.init_two))(ee_vectors)   # [N, N, H2]

        h_one = jax.nn.tanh(pre_h_one_init)
        h_two = jax.nn.tanh(pre_h_two_init)

        pre_h_two_updates = []  # pre-tanh of w_two(h_two) per layer, shape [N, N, H2]
        pre_h_one_updates = []  # pre-tanh of w_one(h_one_input) per layer, shape [N, H1]

        for layer in self.layers:
            two_to_one = jnp.mean(h_two, axis=1)
            mean_one = jnp.broadcast_to(jnp.mean(h_one, axis=0, keepdims=True), h_one.shape)
            h_one_input = jnp.concatenate([h_one, mean_one, two_to_one], axis=-1)

            pre_one_upd = jax.vmap(layer.w_one)(h_one_input)
            pre_two_upd = jax.vmap(jax.vmap(layer.w_two))(h_two)
            pre_h_one_updates.append(pre_one_upd)
            pre_h_two_updates.append(pre_two_upd)

            h_one = h_one + jax.nn.tanh(pre_one_upd)
            h_two = h_two + jax.nn.tanh(pre_two_upd)

        # Tangents of x_k in its D directions; returns tr(d(v_k)/d(x_k)).
        def trace_k(k):
            particle_mask = (jnp.arange(N) == k)[None, :, None]   # [1, N, 1]
            not_self_pair = ~particle_mask                          # [1, N, 1]

            # Tangent e_d maps through init_one to column d of its weight: [D, H1].
            delta_pre_one_k = self.init_one.weight.T  # [D, H1]
            sech2_one_k = 1.0 - jax.nn.tanh(pre_h_one_init[k]) ** 2  # [H1]
            delta_h_one_k = delta_pre_one_k * sech2_one_k  # [D, H1]
            delta_h_one = jnp.where(particle_mask, delta_h_one_k[:, None, :], 0.0)  # [D, N, H1]

            # r_ij = x_i - x_j, so perturbing x_k gives opposite-sign tangents on
            # row k (pairs k,j) and column k (pairs i,k), with the self pair zeroed.
            spatial = self.init_two.weight.T  # [D, H2]

            pre_row = jnp.broadcast_to(spatial[:, None, :], (D, N, self.hidden_dim_two))
            sech2_row = 1.0 - jax.nn.tanh(pre_h_two_init[k]) ** 2   # [N, H2]
            delta_h_two_row = pre_row * sech2_row[None] * not_self_pair

            pre_col = -jnp.broadcast_to(spatial[:, None, :], (D, N, self.hidden_dim_two))
            sech2_col = 1.0 - jax.nn.tanh(pre_h_two_init[:, k]) ** 2  # [N, H2]
            delta_h_two_col = pre_col * sech2_col[None] * not_self_pair

            for l, layer in enumerate(self.layers):
                W2 = layer.w_two.weight  # [H2, H2]
                W1 = layer.w_one.weight  # [H1, 2*H1+H2]

                # two_to_one uses h_two before this layer's update. For i == k its
                # tangent is the mean over row k; for i != k only the j = k term survives.
                mean_row = jnp.mean(delta_h_two_row, axis=1, keepdims=True)  # [D, 1, H2]
                delta_two_to_one = jnp.where(particle_mask, mean_row, delta_h_two_col / N)

                sech2_row_l = 1.0 - jax.nn.tanh(pre_h_two_updates[l][k]) ** 2   # [N, H2]
                delta_h_two_row = delta_h_two_row + sech2_row_l[None] * (delta_h_two_row @ W2.T)

                sech2_col_l = 1.0 - jax.nn.tanh(pre_h_two_updates[l][:, k]) ** 2  # [N, H2]
                delta_h_two_col = delta_h_two_col + sech2_col_l[None] * (delta_h_two_col @ W2.T)

                delta_mean_one = jnp.mean(delta_h_one, axis=1, keepdims=True)  # [D, 1, H1]
                delta_mean_one_bc = jnp.broadcast_to(delta_mean_one, (D, N, self.hidden_dim_one))
                delta_h_one_input = jnp.concatenate(
                    [delta_h_one, delta_mean_one_bc, delta_two_to_one], axis=-1
                )  # [D, N, 2*H1+H2]

                sech2_one_l = 1.0 - jax.nn.tanh(pre_h_one_updates[l]) ** 2  # [N, H1]
                delta_h_one = delta_h_one + sech2_one_l[None] * (delta_h_one_input @ W1.T)

            # Diagonal block d(v_k)/d(x_k)
            W_out = self.output_linear.weight  # [D, H1]
            delta_v_k = delta_h_one[:, k, :] @ W_out.T  # [D, D]
            return jnp.trace(delta_v_k)

        return jnp.sum(jax.vmap(trace_k)(jnp.arange(N)))

    def field_and_trace_jacobian(self, x: Array) -> tuple[Array, Array]:
        return self(x), self.trace_jacobian(x)
