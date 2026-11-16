"""Convergence checking for VMC training loops."""

import numpy as np
from typing import Optional


def check_convergence(
    energy_history: list,
    variance_history: list,
    window: int = 10,
    lower_tol: float = 0.01,
    upper_tol: Optional[float] = None,
    energy_lower_tol: Optional[float] = None,
    variance_lower_tol: Optional[float] = None,
    num_particles: int = 1,
    num_subintervals: int = 1,
    check_energy: bool = True,
) -> tuple:
    """Check VMC convergence from linear fits to recent energy and log(variance).

    Each quantity's scaled slope s = slope * w / scale over the last w iterations
    must satisfy -lower_tol < s < upper_tol (decreasing below -lower_tol means
    still improving; above upper_tol means rising). The scale is
    mean(|energy|) / num_particles for energy (the drift in total energy in
    units of the mean per-particle energy) and 1 for log(variance) (so s is
    roughly the fractional change in variance).

    With num_subintervals = n > 1, every nested window of the last
    window/n, 2*window/n, ..., window iterations must pass.

    Args:
        energy_history: Energy mean per iteration.
        variance_history: Local energy variance per iteration.
        window: Number of recent iterations to fit over (largest sub-window).
        lower_tol: Not converged if slope < -lower_tol (still decreasing). Applied
                   to both energy and variance unless overridden below.
        upper_tol: Not converged if slope > upper_tol (spiking up). If None, no
                   upper bound is applied (converge on the lower tol alone).
        energy_lower_tol: If provided, overrides lower_tol for the energy check.
        variance_lower_tol: If provided, overrides lower_tol for the variance check.
        num_particles: Number of particles; sets the per-particle energy scale.
        num_subintervals: Number of nested windows to check, linearly spaced from
                          window/num_subintervals up to window. All must pass.
        check_energy: If False, skip the energy slope check and converge on variance
                      alone.

    Returns:
        (converged, info) where info is a dict with diagnostic values,
        or (False, {}) if fewer than `window` iterations are available.
    """
    if len(energy_history) < window or len(variance_history) < window:
        return False, {}

    e_lower = energy_lower_tol if energy_lower_tol is not None else lower_tol
    v_lower = variance_lower_tol if variance_lower_tol is not None else lower_tol
    upper = upper_tol if upper_tol is not None else float('inf')

    # Window sizes from window/n up to window, rounded half up.
    raw_sizes = np.linspace(window / num_subintervals, window, num_subintervals)
    subwindow_sizes = [int(np.floor(s + 0.5)) for s in raw_sizes]
    subwindow_sizes[-1] = window  # ensure largest is exactly window

    e_all = np.array(energy_history[-window:], dtype=float)
    v_all = np.array(variance_history[-window:], dtype=float)

    # Stable reference scale from the full window
    e_mean = np.mean(np.abs(e_all)) / num_particles

    e_scaled_list = []
    v_scaled_list = []
    for w in subwindow_sizes:
        x = np.arange(w, dtype=float)
        e_chunk = np.array(energy_history[-w:], dtype=float)
        log_v_chunk = np.log(np.maximum(np.array(variance_history[-w:], dtype=float), 1e-30))

        e_slope = np.polyfit(x, e_chunk, 1)[0]
        e_scaled = e_slope * w / e_mean if e_mean > 0 else float('-inf')
        e_scaled_list.append(float(e_scaled))

        v_slope = np.polyfit(x, log_v_chunk, 1)[0]
        v_scaled_list.append(float(v_slope * w))

    converged = all(
        (-e_lower < es < upper if check_energy else True) and -v_lower < vs < upper
        for es, vs in zip(e_scaled_list, v_scaled_list)
    )

    info = {
        'energy_scaled': e_scaled_list[-1],
        'variance_scaled': v_scaled_list[-1],
        'energy_scaled_subintervals': e_scaled_list,
        'variance_scaled_subintervals': v_scaled_list,
        'subwindow_sizes': subwindow_sizes,
        'window': window,
        'num_subintervals': num_subintervals,
        'energy_lower_tol': e_lower,
        'variance_lower_tol': v_lower,
        'upper_tol': upper,
    }

    return converged, info