
"""Tests for the forward Laplacian and the augmented ODE.

1. folx.forward_laplacian on the vector fields, on trace_jacobian, and on a
   Slater log|psi| matches jax.jacobian / jax.grad / exact Hessian diagonals.
2. CNF.inverse_with_laplacian: z matches cnf.inverse(x), S matches
   jax.jacobian(cnf.inverse), log_det matches inverse_and_log_det.
3. kinetic_energy_augmented matches T_loc from AD through a fixed-step Euler
   solver.

T_loc is compared at x drawn from |psi_flow|^2 by MCMC: at low-amplitude points
it is large and numerically unstable.
"""

import jax
import jax.numpy as jnp
import equinox as eqx

from vmc.models import CNF, DeepSets, PairwiseDeepSets, PairwiseDeepSetsGradient
from vmc.wavefunctions import SlaterWavefunction, FlowWavefunction, harmonic_oscillator_1d
from vmc.energy import kinetic_energy_augmented
from vmc.utils import metropolis_hastings


# Helpers

def randomize_weights(model, key, scale: float = 2.0, shift: float = .2):
    """Scale every array leaf by `scale` and add Gaussian noise of std `shift`."""
    leaves, treedef = jax.tree.flatten(model)
    keys = jax.random.split(key, len(leaves))
    new_leaves = []
    for leaf, k in zip(leaves, keys):
        if eqx.is_array(leaf):
            noise = jax.random.normal(k, leaf.shape)
            new_leaves.append(leaf * scale + noise * shift)
        else:
            new_leaves.append(leaf)
    return jax.tree.unflatten(treedef, new_leaves)


def make_cnf(key, N=2, D=1, hidden_dim=2, scale=2.0, shift=.2):
    """Build a small randomized CNF using DeepSets as the (time-independent) vector field."""
    k1, k2 = jax.random.split(key)
    net = DeepSets(k1, input_dim=D, hidden_dim=hidden_dim, output_dim=D, num_hidden_layers=2)
    net = randomize_weights(net, k2, scale=scale, shift=shift)
    return CNF(net, rtol=1e-3, atol=1e-6)


def make_cnf_pairs(key, N=2, D=3, hidden_dim=2, scale=2.0, shift=.2):
    """Build a small randomized CNF using PairwiseDeepSets as the vector field."""
    k1, k2 = jax.random.split(key)
    net = PairwiseDeepSets(k1, input_dim=D, hidden_dim=hidden_dim, output_dim=D, num_hidden_layers=2)
    net = randomize_weights(net, k2, scale=scale, shift=shift)
    return CNF(net, rtol=1e-3, atol=1e-6)


def make_cnf_pair_gradient(key, N=2, D=3, hidden_dim=2, scale=0.0, shift=.5):
    """Build a small randomized CNF using PairwiseDeepSetsGradient as the vector field."""
    k1, k2 = jax.random.split(key)
    net = PairwiseDeepSetsGradient(k1, input_dim=D, hidden_dim=hidden_dim, num_hidden_layers=2)
    net = randomize_weights(net, k2, scale=scale, shift=shift)
    return CNF(net, rtol=1e-3, atol=1e-6)


def assert_nontrivial(bijector, N, D, key, atol=0.01):
    """Assert the bijector produces a non-trivial transformation."""
    z_test = jax.random.normal(key, (N, D))
    x_test = bijector.forward(z_test)
    assert not bool(jnp.allclose(x_test, z_test, atol=atol)), (
        f"Bijector should be non-trivial: max diff = {jnp.max(jnp.abs(x_test - z_test)):.4f}"
    )


def sample_from_wf(wf, N, D, key, burn_in=1_000, step_size=0.5):
    """Draw one sample from |psi|^2 with metropolis_hastings."""
    key, subkey = jax.random.split(key)
    initial_state = jax.random.normal(subkey, (N, D)) * 0.5

    def log_prob(x):
        _, logabs = wf.log_psi(x)
        return 2.0 * logabs

    samples, _ = metropolis_hastings(
        log_prob_fn=log_prob,
        initial_state=initial_state,
        key=key,
        num_samples=1,
        min_burn_in=burn_in,
        step_size=step_size,
    )
    return samples[0]


def _euler_inverse_and_log_det(vf, x, n_steps=1000):
    """Fixed-step Euler inverse (t: 1 -> 0) and log det, for time-independent vf(y).

    Uses lax.scan rather than diffrax's adaptive while_loop so that
    forward-over-reverse AD (jax.jvp of jax.grad) works through it.
    """
    dt = -1.0 / n_steps  # integrate t: 1 -> 0

    def step(carry, _):
        y, logdet = carry
        dy = vf(y)
        trace = vf.trace_jacobian(y)
        return (y + dt * dy, logdet + dt * trace), None

    (y, logdet), _ = jax.lax.scan(step, (x, jnp.array(0.0)), None, length=n_steps)
    return y, logdet


def reference_T_loc(bijector, base_wf, x):
    """Reference T_loc by direct AD on log|psi_flow| through a 2000-step Euler
    inverse; the Laplacian is the trace of jacfwd(grad)."""
    N, D = x.shape

    def log_abs_flow(y_flat):
        y_ = y_flat.reshape(N, D)
        z_, logdet_ = _euler_inverse_and_log_det(bijector.vector_field, y_, n_steps=2000)
        _, logabs_ = base_wf.log_psi(z_)
        return logabs_ + 0.5 * logdet_

    x_flat = x.ravel()
    grad_fn = jax.grad(log_abs_flow)
    grad_y = grad_fn(x_flat)

    laplacian = jnp.trace(jax.jacfwd(grad_fn)(x_flat))

    return -0.5 * (laplacian + jnp.sum(grad_y ** 2))


# 1. folx compatibility: vector field Jacobian and Laplacian

class TestFolxVectorField:
    """folx.forward_laplacian on DeepSets / PairwiseDeepSets matches exact references."""

    def test_deep_sets_jacobian(self):
        """folx Jacobian of DeepSets (at S=I) matches jax.jacobian."""
        import folx
        from folx.api import FwdJacobian, FwdLaplArray as _FwdLaplArray

        key = jax.random.PRNGKey(0)
        N, D = 2, 2
        N_D = N * D
        k1, k2 = jax.random.split(key)
        net = DeepSets(k1, input_dim=D, hidden_dim=2, output_dim=D, num_hidden_layers=2)
        net = randomize_weights(net, k2, scale=2.0, shift=0.2)

        x = jax.random.normal(jax.random.PRNGKey(1), (N, D))
        v_fn = lambda p_flat: net(p_flat.reshape(N, D)).ravel()

        fwd_in = _FwdLaplArray(
            x=x.ravel(),
            jacobian=FwdJacobian.from_dense(jnp.eye(N_D)),
            laplacian=jnp.zeros(N_D),
        )
        fwd_out = folx.forward_laplacian(v_fn)(fwd_in)
        # With S=I, dense_array[k, i] = J_v[i, k].
        J_folx = fwd_out.jacobian.dense_array.T
        J_exact = jax.jacobian(v_fn)(x.ravel())

        assert jnp.allclose(J_folx, J_exact, atol=1e-4), (
            f"DeepSets folx Jacobian mismatch: max diff = {jnp.max(jnp.abs(J_folx - J_exact)):.2e}"
        )

    def test_deep_sets_laplacian(self):
        """folx Laplacian of DeepSets (at S=I, c=0) matches exact diagonal Hessian sum."""
        import folx
        from folx.api import FwdJacobian, FwdLaplArray as _FwdLaplArray

        key = jax.random.PRNGKey(2)
        N, D = 2, 2
        N_D = N * D
        k1, k2 = jax.random.split(key)
        net = DeepSets(k1, input_dim=D, hidden_dim=2, output_dim=D, num_hidden_layers=2)
        net = randomize_weights(net, k2, scale=2.0, shift=0.2)

        x = jax.random.normal(jax.random.PRNGKey(3), (N, D))
        v_fn = lambda p_flat: net(p_flat.reshape(N, D)).ravel()

        fwd_in = _FwdLaplArray(
            x=x.ravel(),
            jacobian=FwdJacobian.from_dense(jnp.eye(N_D)),
            laplacian=jnp.zeros(N_D),
        )
        fwd_out = folx.forward_laplacian(v_fn)(fwd_in)
        laplacian_folx = fwd_out.laplacian  # (N_D,)

        def exact_laplacian_component(i):
            vi_fn = lambda p_flat: v_fn(p_flat)[i]
            grad_vi = jax.grad(vi_fn)
            def hess_diag(e_j):
                _, d = jax.jvp(grad_vi, (x.ravel(),), (e_j,))
                return jnp.dot(e_j, d)
            return jnp.sum(jax.vmap(hess_diag)(jnp.eye(N_D)))

        laplacian_exact = jax.vmap(exact_laplacian_component)(jnp.arange(N_D))

        assert jnp.allclose(laplacian_folx, laplacian_exact, atol=1e-4), (
            f"DeepSets folx Laplacian mismatch:\n  folx:  {laplacian_folx}\n  exact: {laplacian_exact}"
        )

    def test_pair_deep_sets_jacobian(self):
        """folx Jacobian of PairwiseDeepSets (at S=I) matches jax.jacobian."""
        import folx
        from folx.api import FwdJacobian, FwdLaplArray as _FwdLaplArray

        key = jax.random.PRNGKey(4)
        N, D = 2, 3
        N_D = N * D
        k1, k2 = jax.random.split(key)
        net = PairwiseDeepSets(k1, input_dim=D, hidden_dim=2, output_dim=D, num_hidden_layers=2)
        net = randomize_weights(net, k2, scale=2.0, shift=0.2)

        x = jax.random.normal(jax.random.PRNGKey(5), (N, D))
        v_fn = lambda p_flat: net(p_flat.reshape(N, D)).ravel()

        fwd_in = _FwdLaplArray(
            x=x.ravel(),
            jacobian=FwdJacobian.from_dense(jnp.eye(N_D)),
            laplacian=jnp.zeros(N_D),
        )
        fwd_out = folx.forward_laplacian(v_fn)(fwd_in)
        J_folx = fwd_out.jacobian.dense_array.T
        J_exact = jax.jacobian(v_fn)(x.ravel())

        assert jnp.allclose(J_folx, J_exact, atol=1e-4), (
            f"PairwiseDeepSets folx Jacobian mismatch: max diff = {jnp.max(jnp.abs(J_folx - J_exact)):.2e}"
        )

    def test_pair_deep_sets_laplacian(self):
        """folx Laplacian of PairwiseDeepSets (at S=I, c=0) matches exact diagonal Hessian."""
        import folx
        from folx.api import FwdJacobian, FwdLaplArray as _FwdLaplArray

        key = jax.random.PRNGKey(6)
        N, D = 2, 3
        N_D = N * D
        k1, k2 = jax.random.split(key)
        net = PairwiseDeepSets(k1, input_dim=D, hidden_dim=2, output_dim=D, num_hidden_layers=2)
        net = randomize_weights(net, k2, scale=2.0, shift=0.2)

        x = jax.random.normal(jax.random.PRNGKey(7), (N, D))
        v_fn = lambda p_flat: net(p_flat.reshape(N, D)).ravel()

        fwd_in = _FwdLaplArray(
            x=x.ravel(),
            jacobian=FwdJacobian.from_dense(jnp.eye(N_D)),
            laplacian=jnp.zeros(N_D),
        )
        fwd_out = folx.forward_laplacian(v_fn)(fwd_in)
        laplacian_folx = fwd_out.laplacian

        def exact_laplacian_component(i):
            vi_fn = lambda p_flat: v_fn(p_flat)[i]
            grad_vi = jax.grad(vi_fn)
            def hess_diag(e_j):
                _, d = jax.jvp(grad_vi, (x.ravel(),), (e_j,))
                return jnp.dot(e_j, d)
            return jnp.sum(jax.vmap(hess_diag)(jnp.eye(N_D)))

        laplacian_exact = jax.vmap(exact_laplacian_component)(jnp.arange(N_D))

        assert jnp.allclose(laplacian_folx, laplacian_exact, atol=1e-4), (
            f"PairwiseDeepSets folx Laplacian mismatch:\n  folx:  {laplacian_folx}\n  exact: {laplacian_exact}"
        )

    def test_trace_jacobian_folx_compatible(self):
        """folx.forward_laplacian can trace through trace_jacobian; gradient matches jax.grad."""
        import folx
        from folx.api import FwdJacobian, FwdLaplArray as _FwdLaplArray

        key = jax.random.PRNGKey(8)
        N, D = 2, 2
        N_D = N * D
        k1, k2 = jax.random.split(key)
        net = DeepSets(k1, input_dim=D, hidden_dim=2, output_dim=D, num_hidden_layers=2)
        net = randomize_weights(net, k2, scale=2.0, shift=0.2)

        x = jax.random.normal(jax.random.PRNGKey(9), (N, D))

        trace_fn = lambda p_flat: net.trace_jacobian(p_flat.reshape(N, D))
        fwd_in = _FwdLaplArray(
            x=x.ravel(),
            jacobian=FwdJacobian.from_dense(jnp.eye(N_D)),
            laplacian=jnp.zeros(N_D),
        )
        fwd_out = folx.forward_laplacian(trace_fn)(fwd_in)

        assert jnp.allclose(fwd_out.x, net.trace_jacobian(x), atol=1e-5), (
            f"fwd_out.x={fwd_out.x:.6f} != trace_jacobian={net.trace_jacobian(x):.6f}"
        )

        # With S=I, gradient of div v matches jax.grad
        grad_div = jax.grad(lambda p_: net.trace_jacobian(p_.reshape(N, D)))(x.ravel())
        assert jnp.allclose(fwd_out.jacobian.dense_array.ravel(), grad_div, atol=1e-4), (
            f"folx gradient of div v mismatch: max diff = "
            f"{jnp.max(jnp.abs(fwd_out.jacobian.dense_array.ravel() - grad_div)):.2e}"
        )

    def test_pair_deep_sets_gradient_combined_jacobian_laplacian(self):
        """folx value, Jacobian, and Laplacian of [v, div v] from
        PairwiseDeepSetsGradient.field_and_trace_jacobian match exact references."""
        import folx
        from folx.api import FwdJacobian, FwdLaplArray as _FwdLaplArray

        key = jax.random.PRNGKey(42)
        N, D = 2, 3
        N_D = N * D
        k1, k2 = jax.random.split(key)
        net = PairwiseDeepSetsGradient(k1, input_dim=D, hidden_dim=2, num_hidden_layers=2)
        net = randomize_weights(net, k2, scale=2.0, shift=0.2)

        x = jax.random.normal(jax.random.PRNGKey(43), (N, D))

        def combined(p_flat):
            v, div_v = net.field_and_trace_jacobian(p_flat.reshape(N, D))
            return jnp.append(v.ravel(), div_v)

        fwd_in = _FwdLaplArray(
            x=x.ravel(),
            jacobian=FwdJacobian.from_dense(jnp.eye(N_D)),
            laplacian=jnp.zeros(N_D),
        )
        fwd_out = folx.forward_laplacian(combined)(fwd_in)

        v_ref, div_ref = net.field_and_trace_jacobian(x)
        combined_ref = jnp.append(v_ref.ravel(), div_ref)
        assert jnp.allclose(fwd_out.x, combined_ref, atol=1e-5), \
            f"combined value mismatch: max diff = {jnp.max(jnp.abs(fwd_out.x - combined_ref)):.2e}"

        J_folx = fwd_out.jacobian.dense_array.T
        J_exact = jax.jacobian(combined)(x.ravel())
        assert jnp.allclose(J_folx, J_exact, atol=1e-4), \
            f"PairwiseDeepSetsGradient combined Jacobian mismatch: max diff = {jnp.max(jnp.abs(J_folx - J_exact)):.2e}"

        def exact_laplacian_component(i):
            ci_fn = lambda p_flat: combined(p_flat)[i]
            grad_ci = jax.grad(ci_fn)
            def hess_diag(e_j):
                _, d = jax.jvp(grad_ci, (x.ravel(),), (e_j,))
                return jnp.dot(e_j, d)
            return jnp.sum(jax.vmap(hess_diag)(jnp.eye(N_D)))

        n_out = N_D + 1
        laplacian_exact = jax.vmap(exact_laplacian_component)(jnp.arange(n_out))
        assert jnp.allclose(fwd_out.laplacian, laplacian_exact, atol=1e-4), \
            f"PairwiseDeepSetsGradient combined Laplacian mismatch:\n  folx:  {fwd_out.laplacian}\n  exact: {laplacian_exact}"

    def test_pair_deep_sets_gradient_trace_jacobian_folx_compatible(self):
        """folx traces through PairwiseDeepSetsGradient.trace_jacobian (the Laplacian of phi); gradient matches jax.grad."""
        import folx
        from folx.api import FwdJacobian, FwdLaplArray as _FwdLaplArray

        key = jax.random.PRNGKey(44)
        N, D = 2, 3
        N_D = N * D
        k1, k2 = jax.random.split(key)
        net = PairwiseDeepSetsGradient(k1, input_dim=D, hidden_dim=2, num_hidden_layers=2)
        net = randomize_weights(net, k2, scale=2.0, shift=0.2)

        x = jax.random.normal(jax.random.PRNGKey(45), (N, D))

        trace_fn = lambda p_flat: net.trace_jacobian(p_flat.reshape(N, D))
        fwd_in = _FwdLaplArray(
            x=x.ravel(),
            jacobian=FwdJacobian.from_dense(jnp.eye(N_D)),
            laplacian=jnp.zeros(N_D),
        )
        fwd_out = folx.forward_laplacian(trace_fn)(fwd_in)

        assert jnp.allclose(fwd_out.x, net.trace_jacobian(x), atol=1e-5), \
            f"fwd_out.x={fwd_out.x:.6f} != trace_jacobian={net.trace_jacobian(x):.6f}"

        grad_div = jax.grad(lambda p_: net.trace_jacobian(p_.reshape(N, D)))(x.ravel())
        assert jnp.allclose(fwd_out.jacobian.dense_array.ravel(), grad_div, atol=1e-4), \
            f"folx gradient of div_v mismatch: max diff = " \
            f"{jnp.max(jnp.abs(fwd_out.jacobian.dense_array.ravel() - grad_div)):.2e}"

    def test_slater_wf_folx_compatible(self):
        """folx.forward_laplacian through log_abs_base (SlaterWavefunction) matches exact references."""
        import folx
        from folx.api import FwdJacobian, FwdLaplArray as _FwdLaplArray

        N, D = 2, 1
        N_D = N * D

        orbitals = harmonic_oscillator_1d(num_orbitals=N, omega=1.0)
        base_wf = SlaterWavefunction(orbitals, num_particles=N, dim=D)

        z = sample_from_wf(base_wf, N, D, jax.random.PRNGKey(10))

        def log_abs_fn(z_flat):
            _, logabs = base_wf.log_psi(z_flat.reshape(N, D))
            return logabs

        fwd_in = _FwdLaplArray(
            x=z.ravel(),
            jacobian=FwdJacobian.from_dense(jnp.eye(N_D).T),
            laplacian=jnp.zeros(N_D),
        )
        fwd_out = folx.forward_laplacian(log_abs_fn)(fwd_in)

        grad_ref = jax.grad(log_abs_fn)(z.ravel())
        assert jnp.allclose(fwd_out.jacobian.dense_array.ravel(), grad_ref, atol=1e-5), (
            f"Slater folx gradient mismatch: max diff = "
            f"{jnp.max(jnp.abs(fwd_out.jacobian.dense_array.ravel() - grad_ref)):.2e}"
        )

        grad_fn = jax.grad(log_abs_fn)
        laplacian_ref = sum(
            jax.jvp(grad_fn, (z.ravel(),), (jnp.eye(N_D)[i],))[1][i]
            for i in range(N_D)
        )
        assert jnp.allclose(fwd_out.laplacian, laplacian_ref, atol=1e-5), (
            f"Slater folx Laplacian mismatch: folx={fwd_out.laplacian:.6f}, ref={laplacian_ref:.6f}"
        )


# 2. Augmented ODE: z, S, log_det consistency

class TestAugmentedODE:
    """z, S, and log_det from CNF.inverse_with_laplacian match independent references."""

    def test_augmented_ode_deep_sets_1d(self):
        """z, S, log_det from augmented ODE match references for DeepSets CNF (N=2, D=1)."""
        N, D = 2, 1
        orbitals = harmonic_oscillator_1d(num_orbitals=N, omega=1.0)
        base_wf = SlaterWavefunction(orbitals, num_particles=N, dim=D)
        cnf = make_cnf(jax.random.PRNGKey(10), N=N, D=D, scale=2., shift=.2)
        flow_wf = FlowWavefunction(base_wf, cnf)
        assert_nontrivial(cnf, N, D, jax.random.PRNGKey(12))

        x = sample_from_wf(flow_wf, N, D, jax.random.PRNGKey(11))
        z_aug, S, _, log_det_aug, _, _ = cnf.inverse_with_laplacian(x)

        z_ref = cnf.inverse(x)
        assert jnp.allclose(z_aug, z_ref, atol=1e-4), (
            f"z mismatch: max diff = {jnp.max(jnp.abs(z_aug - z_ref)):.2e}"
        )

        S_ref = jax.jacobian(
            lambda x_flat: cnf.inverse(x_flat.reshape(N, D)).ravel()
        )(x.ravel())
        assert jnp.allclose(S, S_ref, atol=1e-2), (
            f"S mismatch: max diff = {jnp.max(jnp.abs(S - S_ref)):.2e}"
        )

        _, log_det_ref = cnf.inverse_and_log_det(x)
        assert jnp.allclose(log_det_aug, log_det_ref, atol=1e-2), (
            f"log_det mismatch: augmented={log_det_aug:.6f}, ref={log_det_ref:.6f}"
        )

    def test_augmented_ode_pair_gradient_1d(self):
        """z, S, log_det from augmented ODE match references for PairwiseDeepSetsGradient CNF (N=2, D=1)."""
        N, D = 2, 1
        orbitals = harmonic_oscillator_1d(num_orbitals=N, omega=1.0)
        base_wf = SlaterWavefunction(orbitals, num_particles=N, dim=D)
        cnf = make_cnf_pair_gradient(jax.random.PRNGKey(60), N=N, D=D, shift=1.5)
        flow_wf = FlowWavefunction(base_wf, cnf)
        assert_nontrivial(cnf, N, D, jax.random.PRNGKey(62))

        x = sample_from_wf(flow_wf, N, D, jax.random.PRNGKey(61))
        z_aug, S, _, log_det_aug, _, _ = cnf.inverse_with_laplacian(x)

        z_ref = cnf.inverse(x)
        assert jnp.allclose(z_aug, z_ref, atol=1e-4), \
            f"z mismatch (pair gradient VF): max diff = {jnp.max(jnp.abs(z_aug - z_ref)):.2e}"

        S_ref = jax.jacobian(
            lambda x_flat: cnf.inverse(x_flat.reshape(N, D)).ravel()
        )(x.ravel())
        assert jnp.allclose(S, S_ref, atol=1e-2), \
            f"S mismatch (pair gradient VF): max diff = {jnp.max(jnp.abs(S - S_ref)):.2e}"

        _, log_det_ref = cnf.inverse_and_log_det(x)
        assert jnp.allclose(log_det_aug, log_det_ref, atol=1e-2), \
            f"log_det mismatch (pair gradient VF): augmented={log_det_aug:.6f}, ref={log_det_ref:.6f}"


# 3. T_loc: kinetic_energy_augmented vs reference (single CNF)

class TestKineticEnergyAugmented:
    """T_loc from kinetic_energy_augmented matches the Euler AD reference at x ~ |psi_flow|^2."""

    def test_T_loc_single_cnf_3d(self):
        """kinetic_energy_augmented matches reference T_loc for PairwiseDeepSets (N=2, D=3)."""
        N, D = 2, 3

        def phi_0(x):
            return jnp.exp(-0.5 * jnp.sum(x ** 2))

        def phi_1(x):
            return x[0] * jnp.exp(-0.5 * jnp.sum(x ** 2))

        base_wf = SlaterWavefunction([phi_0, phi_1], num_particles=N, dim=D)
        cnf = make_cnf_pairs(jax.random.PRNGKey(50), N=N, D=D)
        flow_wf = FlowWavefunction(base_wf, cnf)
        assert_nontrivial(cnf, N, D, jax.random.PRNGKey(52))

        x = sample_from_wf(flow_wf, N, D, jax.random.PRNGKey(51))

        T_aug = kinetic_energy_augmented(flow_wf, x)
        T_ref = reference_T_loc(cnf, base_wf, x)

        assert jnp.isfinite(T_aug), f"T_aug is not finite: {T_aug}"
        assert jnp.allclose(T_aug, T_ref, atol=1e-2), (
            f"T_loc (3D) mismatch: aug={T_aug:.6f}, ref={T_ref:.6f}"
        )

    def test_T_loc_pair_gradient_vf_3d(self):
        """kinetic_energy_augmented matches reference T_loc for PairwiseDeepSetsGradient (N=2, D=3)."""
        N, D = 2, 3

        def phi_0(x):
            return jnp.exp(-0.5 * jnp.sum(x ** 2))

        def phi_1(x):
            return x[0] * jnp.exp(-0.5 * jnp.sum(x ** 2))

        base_wf = SlaterWavefunction([phi_0, phi_1], num_particles=N, dim=D)
        cnf = make_cnf_pair_gradient(jax.random.PRNGKey(90), N=N, D=D)
        flow_wf = FlowWavefunction(base_wf, cnf)
        assert_nontrivial(cnf, N, D, jax.random.PRNGKey(92))

        x = sample_from_wf(flow_wf, N, D, jax.random.PRNGKey(91))

        T_aug = kinetic_energy_augmented(flow_wf, x)
        T_ref = reference_T_loc(cnf, base_wf, x)

        assert jnp.isfinite(T_aug), f"T_aug is not finite: {T_aug}"
        assert jnp.allclose(T_aug, T_ref, atol=1e-2), \
            f"T_loc (pair gradient VF, 3D) mismatch: aug={T_aug:.6f}, ref={T_ref:.6f}"
