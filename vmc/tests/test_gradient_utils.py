"""Tests for compute_energy_gradient against hand-computed values of
d(E)/d(theta_k) = 2 * mean((E_local - mean(E)) * d(log|psi|)/d(theta_k)).
"""

import jax.numpy as jnp
import pytest

from vmc.optimization import compute_energy_gradient


def test_matches_hand_computed_value_single_param():
    local_energies = jnp.array([1.0, 3.0, 5.0])
    grad_log_abs = jnp.array([[1.0], [2.0], [-1.0]])

    # mean(E) = 3; E_centered = [-2, 0, 2]
    # term = E_centered * grad = [-2, 0, -2]; mean = -4/3; result = 2 * -4/3 = -8/3
    result = compute_energy_gradient(local_energies, grad_log_abs)

    assert result.shape == (1,)
    assert result[0] == pytest.approx(-8.0 / 3.0, rel=1e-6)


def test_matches_hand_computed_value_multi_param():
    local_energies = jnp.array([2.0, 4.0])
    grad_log_abs = jnp.array([[1.0, 0.0], [0.0, 1.0]])

    # mean(E) = 3; E_centered = [-1, 1]
    # column 0: [-1*1, 1*0] = [-1, 0]; mean=-0.5; *2 = -1.0
    # column 1: [-1*0, 1*1] = [0, 1];  mean=0.5;  *2 = 1.0
    result = compute_energy_gradient(local_energies, grad_log_abs)

    assert result.shape == (2,)
    assert result[0] == pytest.approx(-1.0, rel=1e-6)
    assert result[1] == pytest.approx(1.0, rel=1e-6)


def test_zero_gradient_when_grad_log_abs_uncorrelated_with_energy_sign():
    # E_centered = [-1, 1] against a constant grad = [1, 1] cancels exactly.
    local_energies = jnp.array([2.0, 4.0])
    grad_log_abs = jnp.array([[1.0], [1.0]])
    result = compute_energy_gradient(local_energies, grad_log_abs)
    assert result[0] == pytest.approx(0.0, abs=1e-8)


def test_constant_local_energies_give_zero_gradient():
    local_energies = jnp.array([5.0, 5.0, 5.0])
    grad_log_abs = jnp.array([[1.0], [2.0], [3.0]])
    result = compute_energy_gradient(local_energies, grad_log_abs)
    assert result[0] == pytest.approx(0.0, abs=1e-8)
