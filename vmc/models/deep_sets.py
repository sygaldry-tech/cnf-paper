"""Deep Sets equivariant networks: DeepSets, PairwiseDeepSets, PairwiseDeepSetsGradient."""

import equinox as eqx
import folx
import jax
import jax.numpy as jnp
from folx.api import FwdJacobian, FwdLaplArray as _FwdLaplArray
from jaxtyping import Array, PRNGKeyArray
from vmc.models import MLP


class DeepSets(eqx.Module):
    """Permutation equivariant vector field: f(X)_i = g(x_i) + sum_{j != i} h(x_j)."""

    g_net: MLP
    h_net: MLP

    def __init__(
        self,
        key: PRNGKeyArray,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_hidden_layers: int = 2,
        activation=jax.nn.tanh,
        final_layer_init_std: float = 1e-6,
    ):
        key_g, key_h = jax.random.split(key)

        self.g_net = MLP(
            key=key_g,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_hidden_layers=num_hidden_layers,
            activation=activation,
            final_layer_init_std=final_layer_init_std,
        )

        self.h_net = MLP(
            key=key_h,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_hidden_layers=num_hidden_layers,
            activation=activation,
            final_layer_init_std=final_layer_init_std,
        )

    def __call__(self, x: Array) -> Array:
        g_output = jax.vmap(self.g_net, in_axes=-2, out_axes=-2)(x)
        h_output = jax.vmap(self.h_net, in_axes=-2, out_axes=-2)(x)

        h_sum = jnp.sum(h_output, axis=-2)
        # sum_{j!=i} = sum_j - self
        h_interaction = h_sum[..., None, :] - h_output

        return g_output + h_interaction

    def trace_jacobian(self, x: Array) -> Array:
        """Compute tr(d(f)/d(x)).

        Only the diagonal blocks d(f_i)/d(x_i) = d(g)/d(x_i) contribute, so this
        takes N*D JVPs through g rather than the full Jacobian.
        """
        def trace_g_single(x_i):
            def g_of_xi(xi):
                return self.g_net(xi)
            basis = jnp.eye(x_i.shape[0])
            def jvp_diag_j(e_j):
                _, jvp_val = jax.jvp(g_of_xi, (x_i,), (e_j,))
                return jnp.dot(e_j, jvp_val)
            return jnp.sum(jax.vmap(jvp_diag_j)(basis))

        return jnp.sum(jax.vmap(trace_g_single)(x))

    def field_and_trace_jacobian(self, x: Array) -> tuple[Array, Array]:
        return self(x), self.trace_jacobian(x)


class PairwiseDeepSets(DeepSets):
    """DeepSets with a pairwise stream for two-body correlations.

    f(X)_i = g(x_i) + sum_{j!=i} h(x_j) + sum_{j!=i} p(r_ij),  r_ij = x_j - x_i
    """

    p_net: MLP

    def __init__(
        self,
        key: PRNGKeyArray,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_hidden_layers: int = 2,
        pair_hidden_dim: int = None,
        pair_num_hidden_layers: int = None,
        activation=jax.nn.tanh,
        final_layer_init_std: float = 1e-6,
    ):
        key_base, key_p = jax.random.split(key)
        super().__init__(
            key=key_base,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_hidden_layers=num_hidden_layers,
            activation=activation,
            final_layer_init_std=final_layer_init_std,
        )

        pair_hidden_dim = pair_hidden_dim if pair_hidden_dim is not None else hidden_dim
        pair_num_hidden_layers = pair_num_hidden_layers if pair_num_hidden_layers is not None else num_hidden_layers

        self.p_net = MLP(
            key=key_p,
            input_dim=input_dim,
            hidden_dim=pair_hidden_dim,
            output_dim=output_dim,
            num_hidden_layers=pair_num_hidden_layers,
            activation=activation,
            final_layer_init_std=final_layer_init_std,
        )

    def _pairwise_features(self, x_i: Array, x_j: Array) -> Array:
        return x_j - x_i

    def __call__(self, x: Array) -> Array:
        g_output = jax.vmap(self.g_net)(x)
        h_output = jax.vmap(self.h_net)(x)
        h_interaction = jnp.sum(h_output, axis=0)[None, :] - h_output

        # sum_{j!=i} via "sum minus self" to avoid masking
        all_pairs = jax.vmap(
            jax.vmap(self._pairwise_features, in_axes=(None, 0)),
            in_axes=(0, None),
        )(x, x)
        p_all = jax.vmap(jax.vmap(self.p_net))(all_pairs)
        N = x.shape[0]
        p_interaction = jnp.sum(p_all, axis=1) - p_all[jnp.arange(N), jnp.arange(N)]

        return g_output + h_interaction + p_interaction

    def trace_jacobian(self, x: Array) -> Array:
        """Compute tr(d(f)/d(x)).

        h enters only off-diagonal blocks, so
        tr = sum_i tr(d(g)/d(x_i)) + sum_i sum_{j!=i} tr(d(p(r_ij))/d(x_i)).
        """
        N = x.shape[0]

        def trace_g_single(x_i):
            def g_of_xi(xi):
                return self.g_net(xi)
            basis = jnp.eye(x_i.shape[0])
            def jvp_diag_j(e_j):
                _, jvp_val = jax.jvp(g_of_xi, (x_i,), (e_j,))
                return jnp.dot(e_j, jvp_val)
            return jnp.sum(jax.vmap(jvp_diag_j)(basis))

        trace_g = jnp.sum(jax.vmap(trace_g_single)(x))

        def trace_p_pair(x_i, x_j):
            def p_of_xi(xi):
                return self.p_net(self._pairwise_features(xi, x_j))
            basis = jnp.eye(x_i.shape[0])
            def jvp_diag_j(e_j):
                _, jvp_val = jax.jvp(p_of_xi, (x_i,), (e_j,))
                return jnp.dot(e_j, jvp_val)
            return jnp.sum(jax.vmap(jvp_diag_j)(basis))

        trace_p_all = jax.vmap(
            jax.vmap(trace_p_pair, in_axes=(None, 0)),
            in_axes=(0, None),
        )(x, x)                                      # [N, N]
        mask = 1.0 - jnp.eye(N)
        trace_p = jnp.sum(trace_p_all * mask)

        return trace_g + trace_p

    def field_and_trace_jacobian(self, x: Array) -> tuple[Array, Array]:
        return self(x), self.trace_jacobian(x)


class PairwiseDeepSetsGradient(eqx.Module):
    """Gradient vector field v = grad phi of a permutation-invariant scalar.

    phi(X) = output_net(mean_i embed(x_i))
           + pair_output_net(mean_{i!=j} pair_net(r_ij)),  r_ij = x_j - x_i

    v is permutation equivariant and div(v) = laplacian(phi).
    """

    embed_net: MLP
    output_net: MLP
    pair_net: MLP
    pair_output_net: MLP
    dim: int = eqx.field(static=True)

    def __init__(
        self,
        key: PRNGKeyArray,
        input_dim: int,
        hidden_dim: int,
        num_hidden_layers: int,
        pair_hidden_dim: int = None,
        pair_num_hidden_layers: int = None,
        output_num_hidden_layers: int = 1,
        activation=jax.nn.tanh,
        final_layer_init_std: float = 1e-6,
    ):
        key_embed, key_out, key_pair, key_pair_out = jax.random.split(key, 4)
        self.dim = input_dim
        pair_hidden_dim = pair_hidden_dim if pair_hidden_dim is not None else hidden_dim
        pair_num_hidden_layers = pair_num_hidden_layers if pair_num_hidden_layers is not None else num_hidden_layers
        if num_hidden_layers < 1 or pair_num_hidden_layers < 1:
            raise ValueError(
                "PairwiseDeepSetsGradient requires num_hidden_layers >= 1 and "
                "pair_num_hidden_layers >= 1 (embed/pair nets use num_hidden_layers - 1 "
                f"tanh layers plus a linear readout); got {num_hidden_layers}, {pair_num_hidden_layers}."
            )

        # embed/pair nets end at a tanh (final_activation=True): a trailing linear
        # layer would fold into the first linear layer of output_net/pair_output_net.
        self.embed_net = MLP(
            key=key_embed,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            num_hidden_layers=num_hidden_layers - 1,
            activation=activation,
            final_activation=True,
        )
        self.output_net = MLP(
            key=key_out,
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            output_dim=1,
            num_hidden_layers=output_num_hidden_layers,
            activation=activation,
            final_layer_init_std=final_layer_init_std,
        )
        self.pair_net = MLP(
            key=key_pair,
            input_dim=input_dim,
            hidden_dim=pair_hidden_dim,
            output_dim=pair_hidden_dim,
            num_hidden_layers=pair_num_hidden_layers - 1,
            activation=activation,
            final_activation=True,
        )
        self.pair_output_net = MLP(
            key=key_pair_out,
            input_dim=pair_hidden_dim,
            hidden_dim=pair_hidden_dim,
            output_dim=1,
            num_hidden_layers=output_num_hidden_layers,
            activation=activation,
            final_layer_init_std=final_layer_init_std,
        )

    def _embed_particle(self, x_i: Array) -> Array:
        return self.embed_net(x_i)

    def _pair_embed(self, r: Array) -> Array:
        return self.pair_net(r)

    def _phi(self, x_flat: Array) -> Array:
        x = x_flat.reshape(-1, self.dim)
        N = x.shape[0]

        agg = jnp.mean(jax.vmap(self.embed_net)(x), axis=0)
        phi1 = self.output_net(agg).squeeze()

        r_all = x[None, :, :] - x[:, None, :]  # r_all[i,j] = x_j - x_i
        h_all = jax.vmap(jax.vmap(self.pair_net))(r_all)
        mask = 1.0 - jnp.eye(N)
        agg_pair = jnp.sum(h_all * mask[:, :, None], axis=(0, 1)) / (N * (N - 1))
        phi2 = self.pair_output_net(agg_pair).squeeze()

        return phi1 + phi2

    def __call__(self, x: Array) -> Array:
        return jax.grad(self._phi)(x.ravel()).reshape(x.shape)

    def _phi_folx(self, x: Array) -> tuple[Array, Array]:
        """Return (grad phi, laplacian(phi)) = (v, div v) via folx, shapes [N, D] and scalar."""
        N, D = x.shape

        fwd_particles = _FwdLaplArray(
            x=x,
            jacobian=FwdJacobian.from_dense(jnp.broadcast_to(jnp.eye(D), (N, D, D))),
            laplacian=jnp.zeros((N, D)),
        )
        res1 = jax.vmap(folx.forward_laplacian(self._embed_particle))(fwd_particles)
        w_N = jnp.ones(N) / N
        fwd_agg = _FwdLaplArray(
            x=w_N @ res1.x,
            jacobian=FwdJacobian.from_dense(res1.jacobian.dense_array.reshape(N * D, -1) / N),
            laplacian=w_N @ res1.laplacian,
        )
        res_out = folx.forward_laplacian(lambda a: self.output_net(a).squeeze())(fwd_agg)
        grad_phi1 = res_out.jacobian.dense_array.reshape(N, D)
        lapl_phi1 = res_out.laplacian

        # Pairwise term: propagate folx through r_ij = x_j - x_i
        r_all = (x[None, :, :] - x[:, None, :]).reshape(N * N, D)
        fwd_pairs = _FwdLaplArray(
            x=r_all,
            jacobian=FwdJacobian.from_dense(jnp.broadcast_to(jnp.eye(D), (N * N, D, D))),
            laplacian=jnp.zeros((N * N, D)),
        )
        res2 = jax.vmap(folx.forward_laplacian(self._pair_embed))(fwd_pairs)

        H_pair = res2.x.shape[-1]
        h_all = res2.x.reshape(N, N, H_pair)                        # [N, N, H_pair]
        J_h = res2.jacobian.dense_array.reshape(N, N, D, H_pair)    # [N, N, D, H_pair]
        lapl_h = res2.laplacian.reshape(N, N, H_pair)               # [N, N, H_pair]
        mask = 1.0 - jnp.eye(N)                                     # [N, N]

        n_pairs = N * (N - 1)
        agg_pair = jnp.einsum('ij,ijh->h', mask, h_all) / n_pairs    # [H_pair]

        # d agg_h / d x_{k,d} = (sum_{i!=k} J_h[i,k,d,h] - sum_{j!=k} J_h[k,j,d,h]) / n_pairs
        term1 = jnp.einsum('ik,ikdh->kdh', mask, J_h)                # [N, D, H_pair]
        term2 = jnp.einsum('kj,kjdh->kdh', mask, J_h)                # [N, D, H_pair]
        J_agg_pair = (term1 - term2).reshape(N * D, H_pair) / n_pairs # [N*D, H_pair]

        # Each pair (i,j) contributes its r-Laplacian twice, once via x_i and once via x_j
        lapl_agg_pair = 2.0 * jnp.einsum('ij,ijh->h', mask, lapl_h) / n_pairs  # [H_pair]

        fwd_agg_pair = _FwdLaplArray(
            x=agg_pair,
            jacobian=FwdJacobian.from_dense(J_agg_pair),
            laplacian=lapl_agg_pair,
        )
        res_pair_out = folx.forward_laplacian(
            lambda a: self.pair_output_net(a).squeeze()
        )(fwd_agg_pair)
        grad_phi2 = res_pair_out.jacobian.dense_array.reshape(N, D)
        lapl_phi2 = res_pair_out.laplacian

        return grad_phi1 + grad_phi2, lapl_phi1 + lapl_phi2

    def trace_jacobian(self, x: Array) -> Array:
        _, div_v = self._phi_folx(x)
        return div_v

    def field_and_trace_jacobian(self, x: Array) -> tuple[Array, Array]:
        return self._phi_folx(x)
