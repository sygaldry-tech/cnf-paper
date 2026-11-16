"""Plotting utilities for VMC training and wavefunction visualization."""

import numpy as np
import matplotlib.pyplot as plt

from vmc.utils.plot_style import (
    BASELINE_COLORS,
    JASTROW_MODEL_COLORS,
    MODEL_COLORS,
)


# Fixed colors per label, derived from the palettes in plot_style so that a plot
# drawn without an explicit `colors` argument matches the comparison figures.
# Unknown labels fall back to FALLBACK_COLORS (cycled).
LABEL_COLORS = {
    **{f'{base} + {model}': color
       for model, color in MODEL_COLORS.items()
       for base in ('Slater', 'Jastrow')},
    **{f'Jastrow + {model}': color
       for model, color in JASTROW_MODEL_COLORS.items()},
    **BASELINE_COLORS,
}
FALLBACK_COLORS = ['#8c564b', '#bcbd22', '#7f7f7f', '#e377c2', '#aec7e8']


def get_color(label, fallback_idx):
    """Return the fixed color for a label, or cycle through fallbacks."""
    if label in LABEL_COLORS:
        return LABEL_COLORS[label]
    return FALLBACK_COLORS[fallback_idx % len(FALLBACK_COLORS)]


def _reference_linestyle(ref_label, reference_linestyles):
    """Pick a reference line's linestyle by role: base energy ':', FCI/Exact '-.', else '--'."""
    if reference_linestyles and ref_label in reference_linestyles:
        return reference_linestyles[ref_label]
    if 'base' in ref_label.lower() or 'Slater' in ref_label or ref_label in ('Slater', 'Jastrow-Slater'):
        return ':'
    if ref_label in ('FCI', 'Exact', 'Non-interacting'):
        return '-.'
    return '--'


def plot_convergence(
    iterations, energies, local_variances, save_path, batch_size,
    reference_energies=None, num_inset_iterations=0, semilogx=False, ylim=None,
    label_order=None, xlabel='Iteration', colors=None, linestyles=None,
    legend_exclude=None, title=None, var_ylim=None, reference_linestyles=None,
    solid_legend_frame=False, stderrs=None, reference_variances=None,
):
    """Plot absolute energy convergence with shaded error regions, plus variance subplot.

    Args:
        iterations: Dict mapping labels to x values: 0-based iteration indices
            (plotted from 1) when xlabel is 'Iteration', else plotted as given
            (e.g. cumulative wall-clock seconds)
        energies: Dict mapping labels to lists of energies
        local_variances: Dict mapping labels to lists of variances
        save_path: Path to save the plot
        batch_size: Number of samples (single value or dict mapping labels to batch sizes)
        stderrs: Optional dict mapping labels to per-iteration standard errors of
            the mean. Required for any label whose error on the mean is not
            sqrt(local_variance / batch_size). Labels absent from this dict fall
            back to that form, which is correct for an unweighted mean.
        reference_energies: Optional dict mapping reference labels to energy values
        reference_variances: Optional dict mapping reference labels to local energy
            variances, drawn as horizontal lines on the variance subplot. Labels
            shared with reference_energies get the same linestyle, and carry no
            legend entry of their own.
        num_inset_iterations: If > 0, add an inset zoomed to last N iterations
        semilogx: Use log scale for x-axis
        ylim: Optional (ymin, ymax) to fix the energy axis limits
        var_ylim: Optional (ymin, ymax) to fix the variance axis limits
        label_order: Optional list of labels giving the legend order; labels not
            listed go last
        xlabel: x-axis label; 'Iteration' also shifts x by 1 and uses integer ticks
        colors: Optional dict mapping labels to colors, overriding LABEL_COLORS
        linestyles: Optional dict mapping labels to linestyles (default '-')
        legend_exclude: Optional collection of labels to leave out of the legend
        title: Optional figure title
        reference_linestyles: Optional dict mapping reference labels to linestyles,
            overriding the role-based default for those labels
        solid_legend_frame: Give the legend an opaque white background
    """
    fig, (ax, ax_var) = plt.subplots(2, 1, figsize=(3.5, 5.5), sharex=True,
                                      layout='constrained',
                                      gridspec_kw={'height_ratios': [2, 1]})
    if title is not None:
        fig.suptitle(title, fontsize=9)

    label_to_color = {}  # Map label to color for matching reference lines
    fallback_idx = 0

    # Track plotted extents so an unset ylim gets a tight adaptive range instead
    # of matplotlib's default margins (which leave large whitespace when a
    # high reference line, e.g. the Slater base, sits well above the curves).
    data_low, data_high = np.inf, -np.inf

    # Draw curves stacked by their lowest achieved variance: the lowest-variance
    # curve sits on top, the highest-variance one at the bottom. Reference lines
    # go above every curve.
    _min_vars = {label: float(np.min(np.array(local_variances[label])))
                 for label in energies if len(local_variances.get(label, [])) > 0}
    _by_var_desc = sorted(_min_vars, key=lambda l: _min_vars[l], reverse=True)
    zorder_map = {label: 2 + i for i, label in enumerate(_by_var_desc)}
    ref_zorder = 2 + len(zorder_map) + 1

    x_shift = 1 if xlabel == 'Iteration' else 0
    for label, energy_list in energies.items():
        iterations_array = np.array(iterations[label]) + x_shift
        energies_array = np.array(energy_list)
        variances_array = np.array(local_variances[label])

        bs = batch_size[label] if isinstance(batch_size, dict) else batch_size
        if stderrs is not None and label in stderrs:
            stderr_array = np.array(stderrs[label])
        else:
            stderr_array = np.sqrt(variances_array / bs)

        if colors and label in colors:
            color = colors[label]
        else:
            color = get_color(label, fallback_idx)
            if label not in LABEL_COLORS:
                fallback_idx += 1
        label_to_color[label] = color

        ls = (linestyles or {}).get(label, '-')
        plot_label = '_nolegend_' if (legend_exclude and label in legend_exclude) else label
        z = zorder_map.get(label, 2)

        ax.plot(iterations_array, energies_array,
               color=color, label=plot_label, linewidth=1.5, zorder=z, linestyle=ls)

        # +/-1 stderr band
        ax.fill_between(iterations_array,
                        energies_array - stderr_array,
                        energies_array + stderr_array,
                        alpha=0.2, color=color, zorder=z - 0.5)

        # Use the energy values (not the +/-stderr envelope) for the adaptive
        # range: the iteration-0 stderr band is huge and would inflate the top.
        if len(energies_array) > 0:
            data_low = min(data_low, float(np.min(energies_array)))
            data_high = max(data_high, float(np.max(energies_array)))

        ax_var.plot(iterations_array, variances_array,
                   color=color, linewidth=1.5, zorder=z, linestyle=ls)

    ax.set_ylabel(r'$\langle \mathrm{E}_\mathrm{loc} \rangle$', fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.3)

    ax_var.set_xlabel(xlabel, fontsize=8)
    ax_var.set_ylabel(r'$\mathrm{Var}[\mathrm{E}_\mathrm{loc}]$', fontsize=8)
    ax_var.tick_params(labelsize=7)
    ax_var.set_yscale('log')
    if var_ylim is not None:
        ax_var.set_ylim(bottom=var_ylim[0], top=var_ylim[1])
    ax_var.grid(True, alpha=0.3)

    if semilogx:
        ax.set_xscale('log')
    elif xlabel == 'Iteration':
        ax_var.xaxis.set_major_locator(plt.MaxNLocator(nbins=5, integer=True))

    if reference_energies is not None:
        for ref_label, ref_energy in reference_energies.items():
            linestyle = _reference_linestyle(ref_label, reference_linestyles)
            # Reference lines are always black, distinguished only by linestyle;
            # the color mapping above (LABEL_COLORS/colors) is for training curves only.
            ax.axhline(y=ref_energy, color='k', linestyle=linestyle, linewidth=1.2,
                      label=ref_label, zorder=ref_zorder, alpha=0.85)
            data_low = min(data_low, float(ref_energy))
            data_high = max(data_high, float(ref_energy))

    if reference_variances is not None:
        for ref_label, ref_variance in reference_variances.items():
            ax_var.axhline(y=ref_variance, color='k',
                           linestyle=_reference_linestyle(ref_label, reference_linestyles),
                           linewidth=1.2, zorder=ref_zorder, alpha=0.85)

    if ylim is not None:
        ax.set_ylim(bottom=ylim[0], top=ylim[1])
    elif np.isfinite(data_low) and np.isfinite(data_high) and data_high > data_low:
        margin = 0.05 * (data_high - data_low)
        ax.set_ylim(bottom=data_low - margin, top=data_high + margin)

    # Legend must be placed before the inset below, since the inset's position
    # is measured relative to the legend's rendered bounding box.
    handles, legend_labels = ax.get_legend_handles_labels()
    if label_order is not None:
        order_map = {lbl: i for i, lbl in enumerate(label_order)}
        paired = sorted(zip(handles, legend_labels), key=lambda x: order_map.get(x[1], len(label_order)))
        handles, legend_labels = zip(*paired) if paired else ([], [])
    if num_inset_iterations > 0:
        # Anchor the legend's top-right corner with equal padding from the top and
        # right edges; the inset's right edge (below) uses the same padding.
        pad = 0.025
        leg = ax.legend(handles, legend_labels, loc='upper right',
                        bbox_to_anchor=(1.0 - pad, 1.0 - pad), borderaxespad=0.0,
                        framealpha=0.95, fontsize=7)
    else:
        leg = ax.legend(handles, legend_labels, loc='best', fontsize=7)
    if solid_legend_frame:
        # Solid white fill (default edge color).
        frame = leg.get_frame()
        frame.set_facecolor('white')
        frame.set_alpha(1.0)
    # Keep the legend above every curve and reference line.
    leg.set_zorder(ref_zorder + 1)

    if num_inset_iterations > 0:
        # Place the inset under the legend, with the same `pad` gap below the
        # legend's (measured) bottom edge as the legend has from the top/right.
        # Coordinates are [left, bottom, width, height] in axes fractions.
        inset_w = inset_h = 0.352
        fig.canvas.draw()
        leg_bottom = leg.get_window_extent().transformed(ax.transAxes.inverted()).y0
        ax_inset = ax.inset_axes(
            [1.0 - pad - inset_w, leg_bottom - pad - inset_h, inset_w, inset_h])

        for label, energy_list in energies.items():
            iterations_array = np.array(iterations[label])
            energies_array = np.array(energy_list)
            variances_array = np.array(local_variances[label])

            # Last num_inset_iterations points, x-axis relative to the end (-n to -1)
            n_points = min(num_inset_iterations, len(iterations_array))
            iters_inset = np.arange(-n_points, 0)
            energies_inset = energies_array[-n_points:]
            variances_inset = variances_array[-n_points:]

            bs = batch_size[label] if isinstance(batch_size, dict) else batch_size
            if stderrs is not None and label in stderrs:
                stderr_inset = np.array(stderrs[label])[-n_points:]
            else:
                stderr_inset = np.sqrt(variances_inset / bs)

            # No label here, since these curves already appear in the main legend
            color = label_to_color[label]
            ls = (linestyles or {}).get(label, '-')
            z = zorder_map.get(label, 2)
            ax_inset.plot(iters_inset, energies_inset,
                         color=color, zorder=z, linestyle=ls)
            ax_inset.fill_between(iters_inset,
                                 energies_inset - stderr_inset,
                                 energies_inset + stderr_inset,
                                 alpha=0.2, color=color, zorder=z - 0.5)

        final_energies = [np.array(energy_list)[-1] for energy_list in energies.values() if len(energy_list) > 0]
        best_final_energy = min(final_energies) if final_energies else None

        if reference_energies is not None and best_final_energy is not None:
            for ref_label, ref_energy in reference_energies.items():
                # Skip reference lines that are > 1% away from best trained energy
                relative_error = abs(ref_energy - best_final_energy) / abs(best_final_energy)
                if relative_error > 0.01:
                    continue

                linestyle = _reference_linestyle(ref_label, reference_linestyles)
                ax_inset.axhline(y=ref_energy, color='k', linestyle=linestyle,
                               linewidth=1.2, zorder=ref_zorder, alpha=0.85)

        # Format inset
        ax_inset.grid(True, alpha=0.3)
        # 5 ticks at 100%, 75%, 50%, 25% back from the end, plus -1, scaled to
        # the longest plotted curve's inset window.
        max_n_points = max(
            (min(num_inset_iterations, len(iterations[label])) for label in energies),
            default=num_inset_iterations,
        )
        inset_ticks = sorted(set(
            -round(frac * max_n_points) for frac in (1.0, 0.75, 0.5, 0.25)
        ) | {-1})
        ax_inset.set_xticks(inset_ticks)
        ax_inset.tick_params(labelsize=7)
        # The axis offset text (e.g. "+1.23e2") isn't affected by labelsize.
        ax_inset.yaxis.get_offset_text().set_fontsize(7)
        ax_inset.xaxis.get_offset_text().set_fontsize(7)

    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_ode_steps(iterations, ode_max_steps, save_path):
    """Plot max ODE solver steps per iteration."""
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(iterations, ode_max_steps, color="steelblue", linewidth=1.2)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Max ODE steps")
    ax.set_title("ODE solver steps per iteration")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

