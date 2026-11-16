"""Tests for check_convergence.

Histories have an exact linear (energy) or log-linear (variance) trend, so the
fitted slopes are known in closed form.
"""

import numpy as np
import pytest

from vmc.optimization import check_convergence


def _linear_energy(window, intercept, slope):
    x = np.arange(window, dtype=float)
    return list(intercept + slope * x)


def _log_linear_variance(window, log_intercept, log_slope):
    x = np.arange(window, dtype=float)
    return list(np.exp(log_intercept + log_slope * x))


def test_too_short_history_returns_not_converged():
    converged, info = check_convergence([1.0, 2.0], [1.0, 2.0], window=10)
    assert converged is False
    assert info == {}


def test_flat_energy_and_variance_converges():
    energy = _linear_energy(20, intercept=-5.0, slope=0.0)
    variance = _log_linear_variance(20, log_intercept=0.0, log_slope=0.0)
    converged, info = check_convergence(energy, variance, window=20, lower_tol=0.01, upper_tol=0.01)
    assert converged is True
    assert info["energy_scaled"] == pytest.approx(0.0, abs=1e-8)
    assert info["variance_scaled"] == pytest.approx(0.0, abs=1e-8)


def test_still_decreasing_energy_does_not_converge():
    # energy_scaled = slope * window / (|mean(energy)| / num_particles); a steep
    # negative slope must fall below -lower_tol.
    energy = _linear_energy(20, intercept=-5.0, slope=-0.1)
    variance = _log_linear_variance(20, log_intercept=0.0, log_slope=0.0)
    converged, info = check_convergence(energy, variance, window=20, lower_tol=0.01, upper_tol=0.01)
    assert converged is False
    assert info["energy_scaled"] < -0.01


def test_spiking_energy_does_not_converge_with_upper_tol():
    energy = _linear_energy(20, intercept=-5.0, slope=0.1)
    variance = _log_linear_variance(20, log_intercept=0.0, log_slope=0.0)
    converged, info = check_convergence(energy, variance, window=20, lower_tol=0.01, upper_tol=0.01)
    assert converged is False
    assert info["energy_scaled"] > 0.01


def test_no_upper_tol_means_only_lower_bound_applies():
    energy = _linear_energy(20, intercept=-5.0, slope=0.1)
    variance = _log_linear_variance(20, log_intercept=0.0, log_slope=0.0)
    converged, _ = check_convergence(energy, variance, window=20, lower_tol=0.01, upper_tol=None)
    assert converged is True


def test_num_particles_scales_down_the_energy_denominator():
    """For a fixed history, energy_scaled is proportional to num_particles."""
    energy = _linear_energy(20, intercept=-5.0, slope=-0.01)
    variance = _log_linear_variance(20, log_intercept=0.0, log_slope=0.0)

    _, info_n1 = check_convergence(energy, variance, window=20, lower_tol=0.05,
                                   upper_tol=0.05, num_particles=1)
    _, info_n10 = check_convergence(energy, variance, window=20, lower_tol=0.05,
                                    upper_tol=0.05, num_particles=10)
    assert info_n10["energy_scaled"] == pytest.approx(info_n1["energy_scaled"] * 10, rel=1e-6)


def test_variance_decreasing_converges_on_variance_alone_when_check_energy_false():
    # The steep energy slope would fail, but check_energy=False skips it.
    energy = _linear_energy(20, intercept=-5.0, slope=-1.0)
    variance = _log_linear_variance(20, log_intercept=0.0, log_slope=0.0)
    converged, _ = check_convergence(energy, variance, window=20, lower_tol=0.01,
                                     upper_tol=0.01, check_energy=False)
    assert converged is True


def test_energy_lower_tol_overrides_lower_tol():
    energy = _linear_energy(20, intercept=-5.0, slope=-0.02)
    variance = _log_linear_variance(20, log_intercept=0.0, log_slope=0.0)

    # Base lower_tol would reject this slope; energy_lower_tol relaxes it.
    converged_default, _ = check_convergence(energy, variance, window=20, lower_tol=0.01, upper_tol=0.01)
    converged_override, _ = check_convergence(
        energy, variance, window=20, lower_tol=0.01, upper_tol=0.01, energy_lower_tol=1.0,
    )
    assert converged_default is False
    assert converged_override is True


def test_subwindow_sizes_linspace_and_rounding():
    """subwindow_sizes = linspace(window/n, window, n), rounded half-up, with
    the largest equal to `window`."""
    energy = _linear_energy(20, intercept=-5.0, slope=0.0)
    variance = _log_linear_variance(20, log_intercept=0.0, log_slope=0.0)
    _, info = check_convergence(energy, variance, window=20, num_subintervals=4)
    assert info["subwindow_sizes"] == [5, 10, 15, 20]

    energy10 = _linear_energy(10, intercept=-5.0, slope=0.0)
    variance10 = _log_linear_variance(10, log_intercept=0.0, log_slope=0.0)
    _, info10 = check_convergence(energy10, variance10, window=10, num_subintervals=3)
    assert info10["subwindow_sizes"] == [3, 7, 10]


def test_info_contains_expected_keys():
    energy = _linear_energy(15, intercept=-5.0, slope=0.0)
    variance = _log_linear_variance(15, log_intercept=0.0, log_slope=0.0)
    _, info = check_convergence(energy, variance, window=15)
    for key in (
        "energy_scaled", "variance_scaled", "energy_scaled_subintervals",
        "variance_scaled_subintervals", "subwindow_sizes", "window",
        "num_subintervals", "energy_lower_tol", "variance_lower_tol", "upper_tol",
    ):
        assert key in info
