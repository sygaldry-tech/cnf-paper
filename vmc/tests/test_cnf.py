"""Tests for the CNF bijector and related components."""

import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx
import pytest

from vmc.models import DeepSets, CNF
from vmc.wavefunctions import SlaterWavefunction, FlowWavefunction, harmonic_oscillator_1d


@pytest.fixture(scope="session")
def verbose_mode(request):
    """Check if pytest is running in verbose mode."""
    return request.config.getoption("verbose") > 0


def randomize_weights(model, key, scale: float = 5., shift: float = .25):
    """Scale every array leaf by `scale` and add Gaussian noise of std `shift`,
    so the flow is far from the identity."""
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


class TestCNF:
    """Tests for the CNF bijector and the Slater base wavefunction."""

    def test_forward_shape(self):
        key = jax.random.PRNGKey(0)
        key1, key2 = jax.random.split(key)

        net = DeepSets(key1, input_dim=3, hidden_dim=16, output_dim=3, num_hidden_layers=2)
        vf = net
        cnf = CNF(vf)

        z = jax.random.normal(jax.random.PRNGKey(1), (4, 3))
        x = cnf.forward(z)
        assert x.shape == (4, 3)

    def test_inverse_shape(self):
        key = jax.random.PRNGKey(0)
        key1, key2 = jax.random.split(key)

        net = DeepSets(key1, input_dim=3, hidden_dim=16, output_dim=3, num_hidden_layers=2)
        vf = net
        cnf = CNF(vf)

        x = jax.random.normal(jax.random.PRNGKey(1), (4, 3))
        z = cnf.inverse(x)
        assert z.shape == (4, 3)

    def test_forward_inverse_consistency(self):
        """inverse(forward(z)) recovers z for a non-trivial flow."""
        key = jax.random.PRNGKey(0)
        key1, key2, key3 = jax.random.split(key, 3)

        net = DeepSets(key1, input_dim=3, hidden_dim=8, output_dim=3, num_hidden_layers=1)
        vf = net

        vf = randomize_weights(vf, key3)

        cnf = CNF(vf)

        z = jax.random.normal(jax.random.PRNGKey(1), (4, 3))
        x = cnf.forward(z)
        z_reconstructed = cnf.inverse(x)

        assert not bool(jnp.allclose(x, z, atol=1)), "Flow should be non-trivial"

        assert bool(jnp.allclose(z, z_reconstructed, atol=1e-2))

    def test_forward_and_log_det_shape(self):
        key = jax.random.PRNGKey(0)
        key1, key2, key3 = jax.random.split(key, 3)

        net = DeepSets(key1, input_dim=3, hidden_dim=16, output_dim=3, num_hidden_layers=2)
        vf = net
        cnf = CNF(vf)

        z = jax.random.normal(jax.random.PRNGKey(1), (4, 3))
        x, logdet = cnf.forward_and_log_det(z)

        assert x.shape == (4, 3)
        assert logdet.shape == ()

    def test_permutation_equivariance(self):
        """Permuting the particles of z permutes the rows of forward(z)."""
        key = jax.random.PRNGKey(0)
        key1, key2, key3 = jax.random.split(key, 3)

        net = DeepSets(key1, input_dim=3, hidden_dim=16, output_dim=3, num_hidden_layers=2)
        vf = net

        vf = randomize_weights(vf, key3)

        cnf = CNF(vf)

        z = jax.random.normal(jax.random.PRNGKey(1), (4, 3))
        perm = jnp.array([2, 1, 0, 3])
        z_perm = z[perm]

        x = cnf.forward(z)
        x_perm = cnf.forward(z_perm)

        assert not bool(jnp.allclose(x, z, atol=1)), "Flow should be non-trivial"

        assert bool(jnp.allclose(x_perm, x[perm], atol=5e-2))

    def test_antisymmetry(self):
        """A Slater determinant changes sign under odd permutations and not under even ones."""
        orbitals_list = harmonic_oscillator_1d(num_orbitals=3, omega=1.0)
        wf = SlaterWavefunction(orbitals_list, num_particles=3, dim=1)

        key = jax.random.PRNGKey(42)
        x = jax.random.normal(key, (3, 1))

        sign_x, logabs_x = wf.log_psi(x)

        # Odd: swap particles 0 and 1.
        perm_odd = jnp.array([1, 0, 2])
        x_perm_odd = x[perm_odd]
        sign_perm_odd, logabs_perm_odd = wf.log_psi(x_perm_odd)

        assert jnp.allclose(logabs_perm_odd, logabs_x, rtol=1e-5), \
            f"Magnitude changed: {logabs_perm_odd} vs {logabs_x}"
        assert jnp.allclose(sign_perm_odd, -sign_x, rtol=1e-5), \
            f"Sign should flip for odd permutation: {sign_perm_odd} vs {-sign_x}"

        # Even: a 3-cycle.
        perm_even = jnp.array([1, 2, 0])
        x_perm_even = x[perm_even]
        sign_perm_even, logabs_perm_even = wf.log_psi(x_perm_even)

        assert jnp.allclose(logabs_perm_even, logabs_x, rtol=1e-5), \
            f"Magnitude changed: {logabs_perm_even} vs {logabs_x}"
        assert jnp.allclose(sign_perm_even, sign_x, rtol=1e-5), \
            f"Sign should be preserved for even permutation: {sign_perm_even} vs {sign_x}"

    def test_log_psi_shape(self):
        # Gaussian orbitals phi_i(x) = exp(-|x - i|^2).
        def make_orbitals(num_particles, dim):
            orbitals = []
            for i in range(num_particles):
                center = i * jnp.ones(dim)
                def phi(x, c=center):
                    return jnp.exp(-jnp.sum((x - c)**2))
                orbitals.append(phi)
            return orbitals

        orbitals_list = make_orbitals(4, 3)
        wf = SlaterWavefunction(orbitals_list, num_particles=4, dim=3)
        x = jax.random.normal(jax.random.PRNGKey(0), (4, 3))
        sign, logabs = wf.log_psi(x)

        assert sign.shape == ()
        assert logabs.shape == ()
        assert bool(jnp.isin(sign, jnp.array([-1.0, 1.0])))

    def test_log_prob(self):
        def make_orbitals(num_particles, dim):
            orbitals = []
            for i in range(num_particles):
                center = i * jnp.ones(dim)
                def phi(x, c=center):
                    return jnp.exp(-jnp.sum((x - c)**2))
                orbitals.append(phi)
            return orbitals

        orbitals_list = make_orbitals(4, 3)
        wf = SlaterWavefunction(orbitals_list, num_particles=4, dim=3)
        x = jax.random.normal(jax.random.PRNGKey(0), (4, 3))

        _, logabs = wf.log_psi(x)
        log_prob = wf.log_prob(x)

        assert bool(jnp.allclose(log_prob, 2.0 * logabs))

    def test_normalization_1d_harmonic(self, verbose_mode):
        """The 1D HO ground state psi(x) = (1/pi)^(1/4) exp(-x^2/2) is normalized."""
        orbitals = harmonic_oscillator_1d(num_orbitals=1, omega=1.0)
        wf = SlaterWavefunction(orbitals, num_particles=1, dim=1)

        lower = np.array([-6.0])
        upper = np.array([6.0])

        x_origin = jnp.array([[0.0]])
        _, logabs = wf.log_psi(x_origin)
        psi_origin = jnp.exp(logabs)
        expected_psi_origin = (1.0 / jnp.pi) ** 0.25

        if verbose_mode:
            print(f"\npsi(0) = {psi_origin:.6f} (expected: {expected_psi_origin:.6f})", flush=True)
            print(f"Error: {jnp.abs(psi_origin - expected_psi_origin):.6e}", flush=True)

        assert jnp.allclose(psi_origin, expected_psi_origin, rtol=1e-3)

        # Uniform Monte Carlo: integral(|psi|^2) dx ~ volume * mean(|psi(x_i)|^2).
        key_mc = jax.random.PRNGKey(999)
        n_mc_samples = 50000
        uniform_samples = jax.random.uniform(
            key_mc,
            shape=(n_mc_samples, 1, 1),  # [n_samples, 1 particle, 1 dimension]
            minval=lower,
            maxval=upper
        )

        log_probs = jax.vmap(lambda x: wf.log_prob(x))(uniform_samples)
        probs = jnp.exp(log_probs)

        volume = jnp.prod(upper - lower)
        normalization_estimate = volume * jnp.mean(probs)
        error = jnp.abs(normalization_estimate - 1.0)
        rel_error = error / 1.0

        if verbose_mode:
            print(f"\n{'='*60}", flush=True)
            print("1D Harmonic Oscillator Normalization Test", flush=True)
            print(f"{'='*60}", flush=True)
            print(f"Domain: [{lower[0]:.1f}, {upper[0]:.1f}]", flush=True)
            print(f"Volume: {volume:.1f}", flush=True)
            print(f"MC samples: {n_mc_samples:,}", flush=True)
            print(f"Normalization estimate: {normalization_estimate:.6f}", flush=True)
            print("Expected: 1.0", flush=True)
            print(f"Absolute error: {error:.6f}", flush=True)
            print(f"Relative error: {rel_error:.2%}", flush=True)
            print(f"{'='*60}\n", flush=True)

        assert jnp.allclose(normalization_estimate, 1.0, rtol=5e-2)

    def test_normalization_2d_harmonic(self, verbose_mode):
        """The 2D HO ground state psi(x, y) = (1/pi)^(1/2) exp(-(x^2+y^2)/2) is normalized."""
        norm = (1.0 / jnp.pi) ** 0.5

        def phi_0(x):
            return norm * jnp.exp(-0.5 * jnp.sum(x**2))

        wf = SlaterWavefunction([phi_0], num_particles=1, dim=2)

        x_origin = jnp.array([[0.0, 0.0]])
        _, logabs = wf.log_psi(x_origin)
        psi_origin = jnp.exp(logabs)
        expected_psi_origin = norm

        if verbose_mode:
            print(f"\npsi(0,0) = {psi_origin:.6f} (expected: {expected_psi_origin:.6f})", flush=True)
            print(f"Error: {jnp.abs(psi_origin - expected_psi_origin):.6e}", flush=True)

        assert jnp.allclose(psi_origin, expected_psi_origin, rtol=1e-3)

        lower = np.array([-6.0, -6.0])
        upper = np.array([6.0, 6.0])

        # Uniform Monte Carlo: integral(|psi|^2) dx ~ volume * mean(|psi(x_i)|^2).
        key_mc = jax.random.PRNGKey(888)
        n_mc_samples = 50000
        uniform_samples = jax.random.uniform(
            key_mc,
            shape=(n_mc_samples, 1, 2),  # [n_samples, 1 particle, 2 dimensions]
            minval=lower,
            maxval=upper
        )

        log_probs = jax.vmap(lambda x: wf.log_prob(x))(uniform_samples)
        probs = jnp.exp(log_probs)

        volume = jnp.prod(upper - lower)
        normalization_estimate = volume * jnp.mean(probs)
        error = jnp.abs(normalization_estimate - 1.0)
        rel_error = error / 1.0

        if verbose_mode:
            print(f"\n{'='*60}", flush=True)
            print("2D Harmonic Oscillator Normalization Test", flush=True)
            print(f"{'='*60}", flush=True)
            print(f"Domain: [{lower[0]:.1f}, {upper[0]:.1f}] x [{lower[1]:.1f}, {upper[1]:.1f}]", flush=True)
            print(f"Volume: {volume:.1f}", flush=True)
            print(f"MC samples: {n_mc_samples:,}", flush=True)
            print(f"Normalization estimate: {normalization_estimate:.6f}", flush=True)
            print("Expected: 1.0", flush=True)
            print(f"Absolute error: {error:.6f}", flush=True)
            print(f"Relative error: {rel_error:.2%}", flush=True)
            print(f"{'='*60}\n", flush=True)

        # 5% tolerance covers Monte Carlo noise.
        assert jnp.allclose(normalization_estimate, 1.0, rtol=5e-2)

    def test_normalization_two_particle_slater(self, verbose_mode):
        """A 2-particle 1D Slater determinant of normalized orbitals is normalized."""
        num_particles = 2
        dim = 1
        orbitals = harmonic_oscillator_1d(num_orbitals=2, omega=1.0)
        wf = SlaterWavefunction(orbitals, num_particles=num_particles, dim=1)

        lower = np.array([-6.0])
        upper = np.array([6.0])

        # Uniform Monte Carlo: integral(|psi|^2) dx ~ volume * mean(|psi(x_i)|^2).
        key_mc = jax.random.PRNGKey(888)
        n_mc_samples = 50000
        uniform_samples = jax.random.uniform(
            key_mc,
            shape=(n_mc_samples, num_particles, dim),
            minval=lower,
            maxval=upper
        )

        log_probs = jax.vmap(lambda x: wf.log_prob(x))(uniform_samples)
        probs = jnp.exp(log_probs)

        # Box volume in the num_particles * dim configuration space.
        volume = jnp.prod(upper - lower) ** num_particles
        normalization_estimate = volume * jnp.mean(probs)
        error = jnp.abs(normalization_estimate - 1.0)
        rel_error = error / 1.0

        if verbose_mode:
            print(f"\n{'='*60}", flush=True)
            print("2-Particle 1D Slater Determinant Normalization Test", flush=True)
            print(f"{'='*60}", flush=True)
            print(f"Domain: x1, x2 in [{lower[0]:.1f}, {upper[0]:.1f}]", flush=True)
            print(f"Volume: {volume:.1f}", flush=True)
            print(f"MC samples: {n_mc_samples:,}", flush=True)
            print(f"Normalization estimate: {normalization_estimate:.6f}", flush=True)
            print("Expected: 1.0", flush=True)
            print(f"Absolute error: {error:.6f}", flush=True)
            print(f"Relative error: {rel_error:.2%}", flush=True)
            print(f"{'='*60}\n", flush=True)

        # 5% tolerance covers Monte Carlo noise.
        assert jnp.allclose(normalization_estimate, 1.0, rtol=5e-2)


class TestFlowWavefunction:
    """Tests for flow-transformed wavefunction."""

    def test_sample_and_log_psi(self):
        key = jax.random.PRNGKey(0)
        keys = jax.random.split(key, 4)

        def make_orbitals(num_particles, dim):
            orbitals = []
            for i in range(num_particles):
                center = i * jnp.ones(dim)
                def phi(x, c=center):
                    return jnp.exp(-jnp.sum((x - c)**2))
                orbitals.append(phi)
            return orbitals

        orbitals_list = make_orbitals(4, 3)
        base_wf = SlaterWavefunction(orbitals_list, num_particles=4, dim=3)

        net = DeepSets(keys[0], input_dim=3, hidden_dim=16, output_dim=3, num_hidden_layers=2)
        vf = net
        vf = randomize_weights(vf, keys[2])
        cnf = CNF(vf)

        flow_wf = FlowWavefunction(base_wf, cnf)

        z = jax.random.normal(keys[2], (4, 3))
        x, sign, logabs = flow_wf.sample_and_log_psi(z)

        assert x.shape == (4, 3)
        assert sign.shape == ()
        assert logabs.shape == ()
        assert bool(jnp.isin(sign, jnp.array([-1.0, 1.0])))

    def test_sample(self):
        key = jax.random.PRNGKey(0)
        keys = jax.random.split(key, 3)

        def make_orbitals(num_particles, dim):
            orbitals = []
            for i in range(num_particles):
                center = i * jnp.ones(dim)
                def phi(x, c=center):
                    return jnp.exp(-jnp.sum((x - c)**2))
                orbitals.append(phi)
            return orbitals

        orbitals_list = make_orbitals(4, 3)
        base_wf = SlaterWavefunction(orbitals_list, num_particles=4, dim=3)

        net = DeepSets(keys[0], input_dim=3, hidden_dim=16, output_dim=3, num_hidden_layers=2)
        vf = net
        cnf = CNF(vf)

        flow_wf = FlowWavefunction(base_wf, cnf)

        z = jax.random.normal(keys[2], (4, 3))
        x = flow_wf.sample(z)

        assert x.shape == (4, 3)

    def test_normalization_preserved(self, verbose_mode):
        """The flow wavefunction stays normalized, checked by importance sampling.

        With proposal |psi_base|^2,
            integral(|psi_flow|^2) dx = E_{z~base}[exp(log_prob_flow(z) - log_prob_base(z))],
        which tests the log-det term. Weights are only moderately randomized so
        the importance weights stay well-conditioned.
        """
        key = jax.random.PRNGKey(0)
        keys = jax.random.split(key, 3)

        orbitals = harmonic_oscillator_1d(num_orbitals=2, omega=1.0)
        base_wf = SlaterWavefunction(orbitals, num_particles=2, dim=1)

        net = DeepSets(keys[0], input_dim=1, hidden_dim=8, output_dim=1, num_hidden_layers=2)
        vf = randomize_weights(net, keys[1], shift=.25)
        cnf = CNF(vf)
        flow_wf = FlowWavefunction(base_wf, cnf)

        z_test = jax.random.normal(keys[2], (2, 1))
        x_test = cnf.forward(z_test)
        assert not jnp.allclose(x_test, z_test, atol=.25), "Flow should be non-trivial"

        n_samples = 1_000_000
        z_samples = base_wf.sample(keys[2], num_samples=n_samples, min_burn_in=100_000)

        log_weights = (
            jax.vmap(flow_wf.log_prob)(z_samples)
            - jax.vmap(base_wf.log_prob)(z_samples)
        )
        norm_estimate = jnp.mean(jnp.exp(log_weights))

        if verbose_mode:
            print(f"\n{'='*60}", flush=True)
            print("Flow Wavefunction Normalization Test (IS, 2-Particle 1D)", flush=True)
            print(f"{'='*60}", flush=True)
            print(f"MC samples: {n_samples:,}", flush=True)
            print(f"Normalization estimate: {norm_estimate:.6f}", flush=True)
            print(f"Error: {jnp.abs(norm_estimate - 1.0):.6f}", flush=True)
            print(f"{'='*60}\n", flush=True)

        assert jnp.allclose(norm_estimate, 1.0, rtol=0.1)

    def test_antisymmetry_preserved(self):
        """With an equivariant CNF, psi_flow changes sign under odd permutations
        and not under even ones."""
        key = jax.random.PRNGKey(0)
        keys = jax.random.split(key, 4)

        orbitals_list = harmonic_oscillator_1d(num_orbitals=3, omega=1.0)
        base_wf = SlaterWavefunction(orbitals_list, num_particles=3, dim=1)

        net = DeepSets(keys[0], input_dim=1, hidden_dim=8, output_dim=1, num_hidden_layers=2)
        vf = net
        vf = randomize_weights(vf, keys[2])
        cnf = CNF(vf)

        flow_wf = FlowWavefunction(base_wf, cnf)

        x = jax.random.normal(keys[3], (3, 1))

        sign_x, logabs_x = flow_wf.log_psi(x)

        # Odd: swap particles 0 and 1.
        perm_odd = jnp.array([1, 0, 2])
        x_perm_odd = x[perm_odd]
        sign_perm_odd, logabs_perm_odd = flow_wf.log_psi(x_perm_odd)

        assert jnp.allclose(logabs_perm_odd, logabs_x, atol=5e-2), \
            f"Magnitude changed under odd permutation: {logabs_perm_odd} vs {logabs_x}"
        assert jnp.allclose(sign_perm_odd, -sign_x, rtol=1e-4), \
            f"Sign should flip for odd permutation: {sign_perm_odd} vs {-sign_x}"

        # Even: a 3-cycle.
        perm_even = jnp.array([1, 2, 0])
        x_perm_even = x[perm_even]
        sign_perm_even, logabs_perm_even = flow_wf.log_psi(x_perm_even)

        assert jnp.allclose(logabs_perm_even, logabs_x, atol=5e-2), \
            f"Magnitude changed under even permutation: {logabs_perm_even} vs {logabs_x}"
        assert jnp.allclose(sign_perm_even, sign_x, rtol=1e-4), \
            f"Sign should be preserved for even permutation: {sign_perm_even} vs {sign_x}"
