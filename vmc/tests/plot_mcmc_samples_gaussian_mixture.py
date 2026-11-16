"""Visual check of metropolis_hastings on a 2D mixture of four Gaussians.

Plots the target density next to a histogram of the samples and compares
histogram peaks with the true mode centers. Run directly; the figure goes to
tests/plots/.
"""

import os
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import maximum_filter

from vmc.utils import metropolis_hastings


def multimodal_log_prob(x: jnp.ndarray) -> float:
    """Unnormalized log density at x [2] of a mixture of four isotropic Gaussians.

    log p(x) = logsumexp_i(log w_i - |x - mu_i|^2 / (2 var_i)); the per-mode
    normalization 1/(2 pi var_i) is omitted, so the effective mode weights are
    w_i * var_i.
    """
    # Each mode: (center, weight, variance).
    modes = [
        (jnp.array([2.0, 2.0]), 0.3, 0.5),    # Top-right
        (jnp.array([-2.0, 2.0]), 0.25, 0.4),  # Top-left
        (jnp.array([0.0, -2.0]), 0.25, 0.6),  # Bottom-center
        (jnp.array([3.0, -1.0]), 0.2, 0.3),   # Bottom-right
    ]

    log_probs = []
    for center, weight, variance in modes:
        diff = x - center
        log_prob_i = jnp.log(weight) - 0.5 * jnp.sum(diff**2) / variance
        log_probs.append(log_prob_i)

    log_probs = jnp.array(log_probs)
    return jax.scipy.special.logsumexp(log_probs)


def find_histogram_peaks(hist: np.ndarray, xedges: np.ndarray, yedges: np.ndarray,
                         num_peaks: int = 4, min_distance: int = 5) -> list:
    """Bin-center (x, y) coordinates of the num_peaks highest local maxima of a
    2D histogram (rows indexed by y), at least min_distance bins apart and above
    5% of the maximum.
    """
    neighborhood_size = 2 * min_distance + 1
    local_max = maximum_filter(hist, size=neighborhood_size) == hist

    threshold = 0.05 * np.max(hist)
    local_max = local_max & (hist > threshold)

    peak_indices = np.argwhere(local_max)

    peak_values = hist[peak_indices[:, 0], peak_indices[:, 1]]
    sorted_indices = np.argsort(peak_values)[::-1]
    peak_indices = peak_indices[sorted_indices]

    peak_indices = peak_indices[:num_peaks]

    peaks = []
    for i, j in peak_indices:
        x_coord = (xedges[j] + xedges[j + 1]) / 2
        y_coord = (yedges[i] + yedges[i + 1]) / 2
        peaks.append((x_coord, y_coord))

    return peaks


def main():
    print("MCMC Sampling Visualization")
    print("=" * 50)
    print("Testing MCMC on a 2D multimodal distribution")
    print()

    x_range = 5.0
    n_points = 200
    x = np.linspace(-x_range, x_range, n_points)
    X1, X2 = np.meshgrid(x, x)

    print("Computing target distribution on grid...")
    prob_density = np.zeros((n_points, n_points))
    for i in range(n_points):
        for j in range(n_points):
            pos = jnp.array([X1[i, j], X2[i, j]])
            log_prob = multimodal_log_prob(pos)
            prob_density[i, j] = np.exp(log_prob)

    # Normalized for display only; MCMC uses the unnormalized log density.
    prob_density = prob_density / (np.sum(prob_density) * (x[1] - x[0])**2)

    print(f"Maximum probability density: {np.max(prob_density):.4f}")
    print()

    num_samples = 100_000
    print(f"Generating {num_samples} samples via MCMC...")
    print()

    # Start at one of the modes.
    initial_state = jnp.array([2.0, 2.0])
    key = jax.random.PRNGKey(42)

    samples_array = np.zeros((num_samples, 2))

    _, info = metropolis_hastings(
        log_prob_fn=multimodal_log_prob,
        initial_state=initial_state,
        key=key,
        num_samples=num_samples,
        samples_array=samples_array,
        step_size=5.0,
    )

    print()
    print("MCMC Diagnostics:")
    print(f"  Overall acceptance rate: {info['acceptance_rate']:.3f}")
    print(f"  Burn-in acceptance rate: {info['burn_in_acceptance']:.3f}")
    print(f"  Sampling acceptance rate: {info['sampling_acceptance']:.3f}")
    print(f"  Final step size: {info['final_step_size']:.4f}")
    print()

    x_samples = samples_array[:, 0]
    y_samples = samples_array[:, 1]

    print("Sample Statistics:")
    print(f"  Mean: ({np.mean(x_samples):.3f}, {np.mean(y_samples):.3f})")
    print(f"  Std:  ({np.std(x_samples):.3f}, {np.std(y_samples):.3f})")
    print(f"  Range X: [{np.min(x_samples):.2f}, {np.max(x_samples):.2f}]")
    print(f"  Range Y: [{np.min(y_samples):.2f}, {np.max(y_samples):.2f}]")
    print()

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Left: target density.
    ax = axes[0]
    im = ax.imshow(
        prob_density,
        extent=[-x_range, x_range, -x_range, x_range],
        origin='lower',
        cmap='YlOrRd',
        aspect='equal',
    )

    mode_centers = [(2.0, 2.0), (-2.0, 2.0), (0.0, -2.0), (3.0, -1.0)]
    for i, (cx, cy) in enumerate(mode_centers):
        ax.plot(cx, cy, 'k+', markersize=15, markeredgewidth=2)
        if i == 0:
            ax.plot(cx, cy, 'k+', markersize=15, markeredgewidth=2, label='Mode centers')

    ax.set_xlabel(r'$x_1$')
    ax.set_ylabel(r'$x_2$')
    ax.set_title('Target Distribution with MCMC Samples\n(Mixture of 4 Gaussians)')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)

    cbar = plt.colorbar(im, ax=ax, label='Probability density')

    # Right: sample histogram.
    ax = axes[1]
    hist, xedges, yedges = np.histogram2d(x_samples, y_samples, bins=50,
                                           range=[[-x_range, x_range], [-x_range, x_range]])
    hist = hist.T  # rows indexed by y, for imshow

    im2 = ax.imshow(
        hist,
        extent=[-x_range, x_range, -x_range, x_range],
        origin='lower',
        cmap='Blues',
        aspect='equal',
    )

    estimated_peaks = find_histogram_peaks(hist, xedges, yedges, num_peaks=4, min_distance=5)

    for i, (cx, cy) in enumerate(estimated_peaks):
        if i == 0:
            ax.plot(cx, cy, 'r+', markersize=15, markeredgewidth=2, label='Estimated modes')
        else:
            ax.plot(cx, cy, 'r+', markersize=15, markeredgewidth=2)

    for i, (cx, cy) in enumerate(mode_centers):
        if i == 0:
            ax.plot(cx, cy, 'g*', markersize=10, markeredgewidth=1, label='True modes')
        else:
            ax.plot(cx, cy, 'g*', markersize=10, markeredgewidth=1)

    ax.set_xlabel(r'$x_1$')
    ax.set_ylabel(r'$x_2$')
    ax.set_title(f'Sample Histogram ({num_samples} samples)\n(Should match target distribution)')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)

    cbar2 = plt.colorbar(im2, ax=ax, label='Sample count')

    print("Mode Comparison (Estimated vs True):")
    print("=" * 50)
    # Nearest estimated peak to each true mode.
    for i, (true_x, true_y) in enumerate(mode_centers):
        distances = [np.sqrt((true_x - est_x)**2 + (true_y - est_y)**2)
                     for est_x, est_y in estimated_peaks]
        closest_idx = np.argmin(distances)
        est_x, est_y = estimated_peaks[closest_idx]
        error = distances[closest_idx]

        print(f"Mode {i+1}:")
        print(f"  True:      ({true_x:6.2f}, {true_y:6.2f})")
        print(f"  Estimated: ({est_x:6.2f}, {est_y:6.2f})")
        print(f"  Error:     {error:.3f}")
    print()

    plt.tight_layout()

    tests_dir = os.path.dirname(__file__)
    plots_dir = os.path.join(tests_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)

    filepath = os.path.join(plots_dir, 'mcmc_sampling_verification.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    print(f"Saved plot to {filepath}")

    plt.show()


if __name__ == "__main__":
    main()
