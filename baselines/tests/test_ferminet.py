"""Tests for the FermiNet baseline."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from baselines.models.envelopes import OrbitalEnvelope
from baselines.models.ferminet import FermiNetCore
from baselines.utils.sampler import (
    adapt_step_size,
    burn_in,
    initialize_walkers,
    mh_sweep,
)
from baselines.wavefunctions.ferminet_wavefunction import FermiNetWavefunction

N, DIM, NUM_DET = 4, 3, 4


def make_wf(seed=0, num_determinants=NUM_DET, omega=1.0):
    core = FermiNetCore(
        key=jax.random.PRNGKey(seed),
        num_electrons=N,
        dim=DIM,
        num_layers=2,
        hidden_dim_one=16,
        hidden_dim_two=8,
        num_determinants=num_determinants,
        omega=omega,
    )
    return FermiNetWavefunction(core)


def positions(seed=1, n=N):
    return jax.random.normal(jax.random.PRNGKey(seed), (n, DIM))


# --- Wavefunction ---------------------------------------------------------


def test_exchange_flips_sign_and_preserves_magnitude():
    wf = make_wf()
    x = positions()
    swapped = x.at[jnp.array([0, 1])].set(x[jnp.array([1, 0])])

    sign, log_abs = wf.log_psi(x)
    sign_swapped, log_abs_swapped = wf.log_psi(swapped)

    assert float(sign) == pytest.approx(-float(sign_swapped))
    assert float(log_abs) == pytest.approx(float(log_abs_swapped), rel=1e-10)


def test_orbitals_are_permutation_equivariant():
    """Permuting electrons permutes the rows of every orbital matrix."""
    wf = make_wf()
    x = positions()
    perm = jnp.array([2, 0, 3, 1])

    orbitals = wf.network(x)
    orbitals_permuted = wf.network(x[perm])

    np.testing.assert_allclose(
        np.asarray(orbitals[:, perm, :]), np.asarray(orbitals_permuted), rtol=1e-10
    )


def test_single_determinant_matches_slogdet():
    wf = make_wf(num_determinants=1)
    x = positions()

    orbitals = wf.network(x)[:, :, :N]
    expected_sign, expected_log = jnp.linalg.slogdet(orbitals[0])
    sign, log_abs = wf.log_psi(x)

    assert float(sign) == pytest.approx(float(expected_sign))
    assert float(log_abs) == pytest.approx(float(expected_log), rel=1e-10)


def test_exact_determinant_cancellation_gives_minus_inf():
    """Two determinants of equal magnitude and opposite sign must not log(0)."""

    class Cancelling(eqx.Module):
        """Orbitals whose two determinants cancel exactly."""

        def __call__(self, x):
            block = jnp.eye(N)
            flipped = block[jnp.array([1, 0] + list(range(2, N)))]  # determinant -1
            return jnp.stack([block, flipped])

    wf = FermiNetWavefunction(Cancelling())
    sign, log_abs = wf.log_psi(positions())

    assert float(sign) == 0.0
    assert float(log_abs) == -np.inf


def test_more_electrons_than_orbitals_raises():
    wf = make_wf()
    with pytest.raises(ValueError, match="More electrons"):
        wf.log_psi(positions(n=N + 1))


# --- Envelope -------------------------------------------------------------


def test_envelope_shape_and_positivity():
    envelope = OrbitalEnvelope(NUM_DET, N, DIM, omega=1.0)
    values = envelope(positions())

    assert values.shape == (NUM_DET, N, N)
    assert bool(jnp.all(values > 0))


def test_envelope_matches_the_harmonic_decay_at_initial_scale():
    """At Sigma = sqrt(omega/2) I the envelope is the single-particle exp(-omega r^2 / 2)."""
    omega = 2.0
    envelope = OrbitalEnvelope(1, 1, DIM, omega=omega)
    x = jnp.array([[0.3, -0.7, 1.1]])

    expected = jnp.exp(-omega * jnp.sum(x[0] ** 2) / 2.0)
    assert float(envelope(x)[0, 0, 0]) == pytest.approx(float(expected), rel=1e-10)


def test_envelope_is_monotone_in_distance():
    envelope = OrbitalEnvelope(1, 1, DIM, omega=1.0)
    values = [
        float(envelope(jnp.array([[r, 0.0, 0.0]]))[0, 0, 0])
        for r in (0.5, 1.0, 2.0, 4.0)
    ]

    assert all(b < a for a, b in zip(values, values[1:]))


def test_envelope_is_trainable():
    """Sigma must be a leaf, not a static field, or the envelope cannot learn."""
    envelope = OrbitalEnvelope(NUM_DET, N, DIM, omega=1.0)
    leaves = jax.tree_util.tree_leaves(eqx.filter(envelope, eqx.is_array))

    assert len(leaves) == 1
    assert leaves[0].shape == (NUM_DET, N, DIM, DIM)


# --- Sampler --------------------------------------------------------------


class GaussianWavefunction(eqx.Module):
    """log|psi| = -|x|^2 / (4 s^2), so |psi|^2 is a Gaussian of std s."""

    s: float

    def log_psi(self, x):
        return jnp.array(1.0), -jnp.sum(x**2) / (4.0 * self.s**2)


def test_sampler_reproduces_a_known_gaussian():
    target = GaussianWavefunction(s=1.5)
    walkers = initialize_walkers(jax.random.PRNGKey(0), 4096, N, DIM, init_width=1.5)
    walkers, _ = mh_sweep(target, walkers, jax.random.PRNGKey(1), 1.0, 400)

    assert float(jnp.std(walkers)) == pytest.approx(1.5, rel=0.05)
    assert float(jnp.mean(walkers)) == pytest.approx(0.0, abs=0.05)


def test_acceptance_falls_as_step_size_grows():
    target = GaussianWavefunction(s=1.0)
    walkers = initialize_walkers(jax.random.PRNGKey(0), 512, N, DIM, init_width=1.0)

    _, low = mh_sweep(target, walkers, jax.random.PRNGKey(1), 0.1, 20)
    _, high = mh_sweep(target, walkers, jax.random.PRNGKey(1), 3.0, 20)

    assert float(low) > float(high)


def test_adapt_step_size_moves_toward_target():
    assert adapt_step_size(1.0, acceptance=0.9, target_acceptance=0.234) > 1.0
    assert adapt_step_size(1.0, acceptance=0.05, target_acceptance=0.234) < 1.0


def test_burn_in_stabilizes_near_the_target_acceptance():
    target = GaussianWavefunction(s=1.0)
    walkers = initialize_walkers(jax.random.PRNGKey(0), 1024, N, DIM, init_width=1.0)

    walkers, step_size = burn_in(
        target, walkers, jax.random.PRNGKey(1),
        step_size=0.05, num_steps=50, target_acceptance=0.234, verbose=False,
    )
    _, acceptance = mh_sweep(target, walkers, jax.random.PRNGKey(2), step_size, 200)

    assert float(acceptance) == pytest.approx(0.234, abs=0.1)


def test_burn_in_raises_if_it_cannot_stabilize():
    target = GaussianWavefunction(s=1.0)
    walkers = initialize_walkers(jax.random.PRNGKey(0), 128, N, DIM, init_width=1.0)

    with pytest.raises(RuntimeError, match="without stabilizing"):
        burn_in(
            target, walkers, jax.random.PRNGKey(1),
            step_size=1e-6, num_steps=10, target_acceptance=0.234,
            max_chunks=2, verbose=False,
        )
