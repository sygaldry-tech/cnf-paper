"""Tests for MLP and the vector fields (DeepSets, PairwiseDeepSets,
FermiNetVectorField, PairwiseDeepSetsGradient): output shape, permutation
equivariance, and trace_jacobian against the trace of the full Jacobian.
"""

import jax
import jax.numpy as jnp
import equinox as eqx

from vmc.models import MLP, DeepSets, PairwiseDeepSets, PairwiseDeepSetsGradient
from vmc.models import FermiNetVectorField


def randomize_weights(model, key, scale: float = 5.0, shift: float = 0.25):
    leaves, treedef = jax.tree.flatten(model)
    keys = jax.random.split(key, len(leaves))
    new_leaves = []
    for leaf, k in zip(leaves, keys):
        if eqx.is_array(leaf):
            new_leaves.append(leaf * scale + jax.random.normal(k, leaf.shape) * shift)
        else:
            new_leaves.append(leaf)
    return jax.tree.unflatten(treedef, new_leaves)


def exact_laplacian(scalar_fn, x_flat):
    """Exact Laplacian of a scalar function via diagonal Hessian (JVPs through grad)."""
    grad_fn = jax.grad(scalar_fn)
    def hess_diag(e_j):
        _, d = jax.jvp(grad_fn, (x_flat,), (e_j,))
        return jnp.dot(e_j, d)
    return jnp.sum(jax.vmap(hess_diag)(jnp.eye(x_flat.shape[0])))


# MLP

class TestMLP:

    def test_output_shape(self):
        mlp = MLP(jax.random.PRNGKey(0), input_dim=3, hidden_dim=16, output_dim=5, num_hidden_layers=2)
        assert mlp(jnp.ones((3,))).shape == (5,)

    def test_batched_input(self):
        mlp = MLP(jax.random.PRNGKey(0), input_dim=3, hidden_dim=16, output_dim=5, num_hidden_layers=2)
        assert jax.vmap(mlp)(jnp.ones((10, 3))).shape == (10, 5)


# DeepSets

class TestDeepSets:
    """Tests for the permutation-equivariant Deep Sets vector field."""

    def test_output_shape(self):
        key = jax.random.PRNGKey(0)
        ds = DeepSets(key, input_dim=3, hidden_dim=16, output_dim=3, num_hidden_layers=2)
        x = jnp.ones((4, 3))
        assert ds(x).shape == (4, 3)

    def test_permutation_equivariance(self):
        """f(Px) = P f(x) for a non-trivial permutation."""
        key = jax.random.PRNGKey(0)
        ds = DeepSets(key, input_dim=3, hidden_dim=16, output_dim=3, num_hidden_layers=2)
        ds = randomize_weights(ds, key)

        x = jax.random.normal(jax.random.PRNGKey(1), (4, 3))
        perm = jnp.array([2, 1, 0, 3])

        y = ds(x)
        y_perm = ds(x[perm])

        assert jnp.linalg.norm(y) > 0.2, "Output should be non-trivial"
        assert jnp.linalg.norm(y - x) > 0.2, "Output should differ from input"
        assert jnp.allclose(y_perm, y[perm], atol=1e-2), \
            f"Equivariance failed: max diff = {jnp.max(jnp.abs(y_perm - y[perm])):.2e}"

    def test_trace_jacobian_matches_full(self):
        """trace_jacobian() equals tr(df/dx) from the full Jacobian."""
        N, D = 3, 3
        net = DeepSets(jax.random.PRNGKey(0), input_dim=D, hidden_dim=8, output_dim=D, num_hidden_layers=1)
        net = randomize_weights(net, jax.random.PRNGKey(1))
        x = jax.random.normal(jax.random.PRNGKey(2), (N, D))

        trace_fast = net.trace_jacobian(x)
        trace_full = jnp.trace(jax.jacrev(lambda x_: net(x_.reshape(N, D)).ravel())(x.ravel()))

        assert jnp.allclose(trace_fast, trace_full, atol=1e-4), \
            f"trace_jacobian mismatch: fast={trace_fast:.6f}, full={trace_full:.6f}"


# PairwiseDeepSets

class TestPairwiseDeepSets:
    """Tests for PairwiseDeepSets equivariant network with explicit pairwise stream."""

    def test_output_shape(self):
        key = jax.random.PRNGKey(0)
        net = PairwiseDeepSets(key, input_dim=3, hidden_dim=16, output_dim=3, num_hidden_layers=2)
        assert net(jnp.ones((4, 3))).shape == (4, 3)

    def test_output_shape_1d(self):
        key = jax.random.PRNGKey(0)
        net = PairwiseDeepSets(key, input_dim=1, hidden_dim=8, output_dim=1, num_hidden_layers=1)
        assert net(jnp.ones((5, 1))).shape == (5, 1)

    def test_permutation_equivariance(self):
        """f(Px) = P f(x) in 3D."""
        net = PairwiseDeepSets(jax.random.PRNGKey(0), input_dim=3, hidden_dim=16, output_dim=3, num_hidden_layers=2)
        net = randomize_weights(net, jax.random.PRNGKey(1))

        x = jax.random.normal(jax.random.PRNGKey(2), (4, 3))
        perm = jnp.array([2, 1, 0, 3])

        y = net(x)
        y_perm = net(x[perm])

        assert jnp.linalg.norm(y) > 0.2, "Output should be non-trivial"
        assert jnp.allclose(y_perm, y[perm], atol=1e-5), \
            f"Equivariance failed: max diff = {jnp.max(jnp.abs(y_perm - y[perm])):.2e}"

    def test_permutation_equivariance_1d(self):
        """Equivariance holds in 1D."""
        net = PairwiseDeepSets(jax.random.PRNGKey(0), input_dim=1, hidden_dim=8, output_dim=1, num_hidden_layers=1)
        net = randomize_weights(net, jax.random.PRNGKey(1))

        x = jax.random.normal(jax.random.PRNGKey(2), (5, 1))
        perm = jnp.array([4, 1, 3, 0, 2])

        assert jnp.allclose(net(x[perm]), net(x)[perm], atol=1e-5)

    def test_permutation_equivariance_two_particles(self):
        """Equivariance holds for the minimal N=2 case."""
        net = PairwiseDeepSets(jax.random.PRNGKey(0), input_dim=3, hidden_dim=8, output_dim=3, num_hidden_layers=1)
        net = randomize_weights(net, jax.random.PRNGKey(1))

        x = jax.random.normal(jax.random.PRNGKey(2), (2, 3))
        perm = jnp.array([1, 0])

        assert jnp.allclose(net(x[perm]), net(x)[perm], atol=1e-5)

    def test_trace_jacobian_matches_full_3d(self):
        """trace_jacobian() equals tr(df/dx) from the full Jacobian (3D)."""
        N, D = 3, 3
        net = PairwiseDeepSets(jax.random.PRNGKey(0), input_dim=D, hidden_dim=8, output_dim=D, num_hidden_layers=1)
        net = randomize_weights(net, jax.random.PRNGKey(1))
        x = jax.random.normal(jax.random.PRNGKey(2), (N, D))

        trace_fast = net.trace_jacobian(x)
        trace_full = jnp.trace(jax.jacrev(lambda x_: net(x_.reshape(N, D)).ravel())(x.ravel()))

        assert jnp.allclose(trace_fast, trace_full, atol=1e-4), \
            f"trace_jacobian mismatch: fast={trace_fast:.6f}, full={trace_full:.6f}"

    def test_trace_jacobian_matches_full_1d(self):
        """trace_jacobian() equals tr(df/dx) from the full Jacobian (1D)."""
        N, D = 4, 1
        net = PairwiseDeepSets(jax.random.PRNGKey(0), input_dim=D, hidden_dim=8, output_dim=D, num_hidden_layers=1)
        net = randomize_weights(net, jax.random.PRNGKey(1))
        x = jax.random.normal(jax.random.PRNGKey(2), (N, D))

        trace_fast = net.trace_jacobian(x)
        trace_full = jnp.trace(jax.jacrev(lambda x_: net(x_.reshape(N, D)).ravel())(x.ravel()))

        assert jnp.allclose(trace_fast, trace_full, atol=1e-4), \
            f"trace_jacobian 1D mismatch: fast={trace_fast:.6f}, full={trace_full:.6f}"

    def test_pairwise_stream_affects_output(self):
        """Pairwise stream causes output to differ from plain DeepSets."""
        key = jax.random.PRNGKey(0)
        rand_key = jax.random.PRNGKey(99)
        x = jax.random.normal(jax.random.PRNGKey(2), (3, 3))

        net_pairs = randomize_weights(PairwiseDeepSets(key, input_dim=3, hidden_dim=8, output_dim=3, num_hidden_layers=1), rand_key)
        net_base  = randomize_weights(DeepSets(key, input_dim=3, hidden_dim=8, output_dim=3, num_hidden_layers=1), rand_key)

        assert not jnp.allclose(net_pairs(x), net_base(x), atol=1e-6)

    def test_pairwise_stream_affects_trace(self):
        """Pairwise stream causes trace to differ from plain DeepSets."""
        key = jax.random.PRNGKey(0)
        rand_key = jax.random.PRNGKey(99)
        x = jax.random.normal(jax.random.PRNGKey(2), (3, 3))

        net_pairs = randomize_weights(PairwiseDeepSets(key, input_dim=3, hidden_dim=8, output_dim=3, num_hidden_layers=1), rand_key)
        net_base  = randomize_weights(DeepSets(key, input_dim=3, hidden_dim=8, output_dim=3, num_hidden_layers=1), rand_key)

        assert not jnp.allclose(net_pairs.trace_jacobian(x), net_base.trace_jacobian(x), atol=1e-6)

    def test_custom_pair_dims(self):
        """pair_hidden_dim and pair_num_hidden_layers kwargs are accepted and run."""
        net = PairwiseDeepSets(
            jax.random.PRNGKey(0), input_dim=3, hidden_dim=8, output_dim=3, num_hidden_layers=1,
            pair_hidden_dim=32, pair_num_hidden_layers=3,
        )
        net = randomize_weights(net, jax.random.PRNGKey(1))
        assert net(jax.random.normal(jax.random.PRNGKey(2), (3, 3))).shape == (3, 3)


# FermiNetVectorField

class TestFermiNetVectorField:
    """Tests for FermiNetVectorField."""

    def test_output_shape(self):
        net = FermiNetVectorField(jax.random.PRNGKey(0), num_electrons=4, dim=3)
        assert net(jnp.ones((4, 3))).shape == (4, 3)

    def test_output_shape_1d(self):
        net = FermiNetVectorField(jax.random.PRNGKey(0), num_electrons=3, dim=1)
        assert net(jnp.ones((3, 1))).shape == (3, 1)

    def test_permutation_equivariance(self):
        """f(Px) = P f(x) for a non-trivial permutation."""
        net = FermiNetVectorField(jax.random.PRNGKey(0), num_electrons=4, dim=3, num_layers=2)
        net = randomize_weights(net, jax.random.PRNGKey(1))

        x = jax.random.normal(jax.random.PRNGKey(2), (4, 3))
        perm = jnp.array([2, 0, 3, 1])

        y = net(x)
        y_perm = net(x[perm])

        assert jnp.linalg.norm(y) > 0.2, "Output should be non-trivial"
        assert jnp.allclose(y_perm, y[perm], atol=1e-4), \
            f"Equivariance failed: max diff = {jnp.max(jnp.abs(y_perm - y[perm])):.2e}"

    def test_trace_jacobian_matches_full_3d(self):
        """Sparse trace_jacobian equals tr(df/dx) from the full Jacobian (3D)."""
        N, D = 3, 3
        net = FermiNetVectorField(jax.random.PRNGKey(0), num_electrons=N, dim=D,
                                  num_layers=1, hidden_dim_one=8, hidden_dim_two=4)
        net = randomize_weights(net, jax.random.PRNGKey(1))
        x = jax.random.normal(jax.random.PRNGKey(2), (N, D))

        trace_fast = net.trace_jacobian(x)
        trace_full = jnp.trace(jax.jacrev(lambda x_: net(x_.reshape(N, D)).ravel())(x.ravel()))

        assert jnp.allclose(trace_fast, trace_full, atol=1e-4), \
            f"trace_jacobian mismatch: fast={trace_fast:.6f}, full={trace_full:.6f}"

    def test_trace_jacobian_matches_full_1d(self):
        """Sparse trace_jacobian equals tr(df/dx) from the full Jacobian (1D)."""
        N, D = 4, 1
        net = FermiNetVectorField(jax.random.PRNGKey(0), num_electrons=N, dim=D,
                                  num_layers=1, hidden_dim_one=8, hidden_dim_two=4)
        net = randomize_weights(net, jax.random.PRNGKey(1))
        x = jax.random.normal(jax.random.PRNGKey(2), (N, D))

        trace_fast = net.trace_jacobian(x)
        trace_full = jnp.trace(jax.jacrev(lambda x_: net(x_.reshape(N, D)).ravel())(x.ravel()))

        assert jnp.allclose(trace_fast, trace_full, atol=1e-4), \
            f"trace_jacobian 1D mismatch: fast={trace_fast:.6f}, full={trace_full:.6f}"

    def test_trace_jacobian_multilayer(self):
        """Sparse trace_jacobian equals tr(df/dx) with three layers."""
        N, D = 3, 3
        net = FermiNetVectorField(jax.random.PRNGKey(0), num_electrons=N, dim=D,
                                  num_layers=3, hidden_dim_one=8, hidden_dim_two=4)
        net = randomize_weights(net, jax.random.PRNGKey(1))
        x = jax.random.normal(jax.random.PRNGKey(2), (N, D))

        trace_fast = net.trace_jacobian(x)
        trace_full = jnp.trace(jax.jacrev(lambda x_: net(x_.reshape(N, D)).ravel())(x.ravel()))

        assert jnp.allclose(trace_fast, trace_full, atol=1e-4), \
            f"trace_jacobian multilayer mismatch: fast={trace_fast:.6f}, full={trace_full:.6f}"

    def test_field_and_trace_jacobian_consistent(self):
        """field_and_trace_jacobian returns same values as __call__ and trace_jacobian separately."""
        N, D = 3, 3
        net = FermiNetVectorField(jax.random.PRNGKey(0), num_electrons=N, dim=D,
                                  num_layers=2, hidden_dim_one=8, hidden_dim_two=4)
        net = randomize_weights(net, jax.random.PRNGKey(1))
        x = jax.random.normal(jax.random.PRNGKey(2), (N, D))

        field, div = net.field_and_trace_jacobian(x)

        assert jnp.allclose(field, net(x), atol=1e-6)
        assert jnp.allclose(div, net.trace_jacobian(x), atol=1e-6)


# PairwiseDeepSetsGradient

class TestPairwiseDeepSetsGradient:
    """Tests for PairwiseDeepSetsGradient, v = grad phi with one-body and pairwise terms in phi."""

    def test_output_shape(self):
        net = PairwiseDeepSetsGradient(jax.random.PRNGKey(0), input_dim=3, hidden_dim=16, num_hidden_layers=2)
        assert net(jnp.ones((4, 3))).shape == (4, 3)

    def test_output_shape_1d(self):
        net = PairwiseDeepSetsGradient(jax.random.PRNGKey(0), input_dim=1, hidden_dim=8, num_hidden_layers=1)
        assert net(jnp.ones((5, 1))).shape == (5, 1)

    def test_permutation_equivariance(self):
        """v(PX) = P v(X) for the pairwise gradient VF."""
        net = PairwiseDeepSetsGradient(jax.random.PRNGKey(0), input_dim=3, hidden_dim=16, num_hidden_layers=2)
        net = randomize_weights(net, jax.random.PRNGKey(1))
        x = jax.random.normal(jax.random.PRNGKey(2), (4, 3))
        perm = jnp.array([2, 1, 0, 3])
        y = net(x)
        y_perm = net(x[perm])
        assert jnp.linalg.norm(y) > 1e-3, "Output should be non-trivial"
        assert jnp.allclose(y_perm, y[perm], atol=1e-5), \
            f"Equivariance failed: max diff = {jnp.max(jnp.abs(y_perm - y[perm])):.2e}"

    def test_phi_permutation_invariant(self):
        """phi(PX) == phi(X)."""
        net = PairwiseDeepSetsGradient(jax.random.PRNGKey(0), input_dim=3, hidden_dim=16, num_hidden_layers=2)
        net = randomize_weights(net, jax.random.PRNGKey(1))
        x = jax.random.normal(jax.random.PRNGKey(2), (4, 3))
        perm = jnp.array([2, 1, 0, 3])
        assert jnp.allclose(net._phi(x.ravel()), net._phi(x[perm].ravel()), atol=1e-5)

    def test_divergence_equals_laplacian_of_phi(self):
        """div(v) = Laplacian(phi) via exact diagonal Hessian."""
        N, D = 3, 3
        net = PairwiseDeepSetsGradient(jax.random.PRNGKey(0), input_dim=D, hidden_dim=8, num_hidden_layers=1)
        net = randomize_weights(net, jax.random.PRNGKey(1))
        x = jax.random.normal(jax.random.PRNGKey(2), (N, D))

        div_v = net.trace_jacobian(x)
        lapl_phi = exact_laplacian(net._phi, x.ravel())
        assert jnp.allclose(div_v, lapl_phi, atol=1e-4), \
            f"div mismatch: trace_jacobian={div_v:.6f}, exact laplacian={lapl_phi:.6f}"

    def test_pairwise_term_affects_output(self):
        """Zeroing the pair stream's output layer changes the field."""
        x = jax.random.normal(jax.random.PRNGKey(2), (3, 3))
        net = randomize_weights(
            PairwiseDeepSetsGradient(jax.random.PRNGKey(0), input_dim=3, hidden_dim=8, num_hidden_layers=1),
            jax.random.PRNGKey(99),
        )
        last = net.pair_output_net.layers[-1]
        no_pair = eqx.tree_at(
            lambda n: (n.pair_output_net.layers[-1].weight, n.pair_output_net.layers[-1].bias),
            net,
            (jnp.zeros_like(last.weight), jnp.zeros_like(last.bias)),
        )
        assert not jnp.allclose(net(x), no_pair(x), atol=1e-6)

    def test_field_and_trace_jacobian_consistent(self):
        N, D = 3, 3
        net = PairwiseDeepSetsGradient(jax.random.PRNGKey(0), input_dim=D, hidden_dim=8, num_hidden_layers=1)
        net = randomize_weights(net, jax.random.PRNGKey(1))
        x = jax.random.normal(jax.random.PRNGKey(2), (N, D))
        field, div = net.field_and_trace_jacobian(x)
        assert jnp.allclose(field, net(x), atol=1e-5)
        assert jnp.allclose(div, net.trace_jacobian(x), atol=1e-5)

    def test_custom_pair_dims(self):
        """pair_hidden_dim / pair_num_hidden_layers kwargs accepted and run."""
        net = PairwiseDeepSetsGradient(
            jax.random.PRNGKey(0), input_dim=3, hidden_dim=8, num_hidden_layers=1,
            pair_hidden_dim=32, pair_num_hidden_layers=3,
        )
        net = randomize_weights(net, jax.random.PRNGKey(1))
        assert net(jax.random.normal(jax.random.PRNGKey(2), (3, 3))).shape == (3, 3)
