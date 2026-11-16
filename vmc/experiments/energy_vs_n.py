"""Compare converged inference energies across models and particle numbers.

Upper panel: each model's per-particle energy relative to CISD, as a vertical bar
per model in a section per N (N increasing left to right). Bars extend above
(worse than CISD) or below (better). Lower panel: the per-particle local energy
variance of the same runs.

Configure system parameters and model selection at the top of the file.
"""

import pickle
import re
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.ticker import (SymmetricalLogLocator, LogLocator, NullLocator,
                               FuncFormatter)
from pathlib import Path
from vmc.pyscf_interface.reference import load_reference_energy, two_particle_exact
from vmc.experiments.configs.config_shared import SHARED
from vmc.utils import MODEL_COLORS, JASTROW_MODEL_COLORS, MODEL_LEGEND_ORDER
from vmc.utils.plot_style import BASELINE_COLORS


# ============================================================================
# CONFIGURATION - Edit these values
# ============================================================================

# (n, num_gpus) pairs, plotted left to right. num_gpus filters to the matching run directory.
n_gpu_pairs = [(2, 1), (4, 1), (10, 2), (20, 4), (35, 8)]

dim = 3
omega = 1.0
interaction_strength = SHARED["interaction_strength"]

# Suffix appended to flow model checkpoint filenames (e.g. "_aug").
run_suffix = "_aug"

# Prefix prepended to experiment directory names (e.g. "modal_" for Modal runs).
run_prefix = "modal_"

# Flow inference energies from inference_heldout{suffix}.pkl (samples unseen in
# training, see inference_heldout.py) rather than the checkpoint's in-sample pass.
# A flow run without that file is skipped. The FermiNet baseline always uses its
# checkpoint, whose inference samples are fresh MCMC.
use_heldout_inference = True

# Which base wavefunctions to include. Each included base gets its own bar per
# model (same color as the other bases, hatch texture distinguishes which).
include_slater = True
include_jastrow = True

# Which flow vector field architectures to include.
include_deep_sets = True
include_pair_deep_sets = True
include_pair_deep_sets_gradient = True
include_ferminet_vf = True

# Include the FermiNet baseline (baselines/). Runs that do not exist are skipped,
# leaving the flow-only figure unchanged.
include_ferminet_baseline = True

# Per-N restriction on the flow bars: N -> the (model, base) pairs to keep. An N
# absent from this mapping keeps every combination the include_ flags allow. The
# baseline bar is not a flow and is unaffected.
flow_subset = {
    20: [("PDSG", "jastrow")],
    35: [("PDSG", "jastrow")],
}

output_name = "energy_scaling_comparison"

# (base key, legend label, matplotlib hatch pattern). Slater is solid. Bars
# are colored by MODEL_COLORS/JASTROW_MODEL_COLORS (vmc.utils.plot_style); the
# Jastrow bar is distinguished by a hatch texture instead of color, except
# PDSG which gets its own color (see JASTROW_MODEL_COLORS).
_BASES = [
    ("slater",     "Slater base",     None),
    ("jastrow",    "Jastrow base",    "///"),
    # Baselines are not flows and sit on no base wavefunction. The empty label
    # makes their legend entry the model name alone.
    ("none",       "",                None),
]

# Order of the model/base bars within each N section, and of their legend patches
# (reference lines always precede these in the legend): the baselines first, then
# per model (by MODEL_LEGEND_ORDER priority), Jastrow-based pair before
# Slater-based pair.
_LEGEND_ORDER = [(_m, "none") for _m in BASELINE_COLORS] + [
    (_m, base) for _m in MODEL_LEGEND_ORDER
    for base in ("jastrow", "slater")
]

# Y-axis normalization for (E_model - E_CISD):
#   "per_particle" -> divide by N (intensive; comparable across N)   [default]
#   "absolute"     -> raw Hartree (large-N groups dominate the axis)
NORMALIZATION = "per_particle"

# Y-axis scale for the bars. "symlog" keeps a linear band around zero (so the
# near-CISD models stay readable) and log-compresses larger deviations, so a
# single far-from-CISD model (e.g. DS) doesn't flatten everything else. Use
# "linear" for a plain axis.
Y_SCALE = "symlog"
# The symlog range runs from the linear band edge to SHARED_AXIS_YMAX (largest decade tick / y-limit). The band edge is
# computed from the standard errors of the plotted points; SHARED_AXIS_LINTHRESH
# is the fallback used when none are available.
SHARED_AXIS_LINTHRESH = 1e-6
SHARED_AXIS_YMAX = 1e-2
# Local energy variance panel: fixed log range from smallest to largest decade
# tick, mirroring the energy panel's fixed range.
VAR_AXIS_YMIN = 1e-6
VAR_AXIS_YMAX = 1e-1
# Vertical space each half of the linear band occupies, in decades. Larger ->
# near-zero values get more room, but error bars that straddle zero are stretched
# across the band, making near-zero points look more uncertain than distant ones
# of equal standard error.
SYMLOG_LINSCALE = 1.0
# Fill color for the symlog linear band, drawn behind the bars so the change
# from linear to logarithmic scaling is visible.
SYMLOG_BAND_COLOR = "0.92"

# Minimum drawn bar height so a bar sitting right on the CISD line still shows a
# colored sliver. Expressed as a fraction of the symlog linear band (or of the
# largest bar on a linear axis). The true value is unchanged; only the drawn
# rectangle is floored, so near-zero bars look slightly taller than they are.
MIN_BAR_FRAC = 0.05

# Headroom above the tallest bar and below the lowest, as a multiple of that
# extent, so bars and error bars don't touch the frame.
Y_BUFFER = 1.8

# Extra reference lines drawn as a horizontal line per N section (CISD is the
# zero baseline). Each is plotted only if its flag is on AND its energy is
# available for that N. Note the D may differ from CISD's, so a line's position
# relative to the CISD zero is basis-dependent.
PLOT_JASTROW_BASE = True # Jastrow base energy (from the Jastrow-flow checkpoints)
PLOT_EXACT_N2 = True # analytic/numerical exact energy, N=2 only (l=1 relative solve)

# (key, flag, matplotlib line kwargs, legend label).
_EXTRA_REFS = [
    ("jastrow_base", PLOT_JASTROW_BASE, dict(linestyle="--", color="black"), "Jastrow base"),
    ("exact_n2",     PLOT_EXACT_N2,     dict(linestyle=":", color="black"), "Exact ($N=2$)"),
]

_YLABELS = {
    "per_particle": r"$(E - E_\mathrm{CISD}) / N$  (Ha)",
    "absolute":     r"$E - E_\mathrm{CISD}$  (Ha)",
}


def _normalize(delta, N):
    """Normalize an energy difference per the NORMALIZATION setting."""
    if NORMALIZATION == "per_particle":
        return delta / N
    if NORMALIZATION == "absolute":
        return delta
    raise ValueError(f"unknown NORMALIZATION {NORMALIZATION!r}")


def _decade_tick_label(y, _pos):
    """Label only even-decade-exponent symlog ticks; odd-exponent decades are
    left blank (shortened to half-width tick marks by _shorten_odd_decade_ticks)
    so the combined plot's dense decade range doesn't crowd the axis with text."""
    if y == 0:
        return "0"
    exp = int(round(np.log10(abs(y))))
    if exp % 2 != 0:
        return ""
    sign = "-" if y < 0 else ""
    return rf"${sign}10^{{{exp}}}$"


def _shorten_odd_decade_ticks(ax):
    """Halve the tick mark length for odd-decade-exponent symlog ticks (whose
    text label _decade_tick_label blanked), so they still mark the scale
    without the visual weight of a labeled tick."""
    ticklocs = ax.yaxis.get_majorticklocs()
    for tick, loc in zip(ax.yaxis.get_major_ticks(len(ticklocs)), ticklocs):
        if loc == 0:
            continue
        exp = int(round(np.log10(abs(loc))))
        if exp % 2 != 0:
            tick.tick1line.set_markersize(tick.tick1line.get_markersize() * 0.5)
            tick.tick2line.set_markersize(tick.tick2line.get_markersize() * 0.5)


# ============================================================================
# Data Loading
# ============================================================================

def load_checkpoint(data_dir, suffix=""):
    checkpoint_path = Path(data_dir) / f"checkpoint{suffix}.pkl"
    if not checkpoint_path.exists():
        return None
    with open(checkpoint_path, "rb") as f:
        data = pickle.load(f)
    return data


def load_heldout_inference(data_dir, suffix=""):
    """Load inference_heldout{suffix}.pkl from an experiment directory, or None."""
    path = Path(data_dir) / f"inference_heldout{suffix}.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def find_model_dir(system_dir, prefix, model_name, jastrow, num_gpus):
    """Return the experiment directory for a model, prompting if ambiguous.

    jastrow selects whether a Jastrow factor was layered on top of the
    noninteracting-Slater base.
    """
    if num_gpus > 1:
        gpu_filter = lambda name: name.endswith(f"_gpu{num_gpus}")
    else:
        gpu_filter = lambda name: not re.search(r"_gpu\d+$", name)

    stem = f"{prefix}{model_name}"

    if jastrow:
        matches = [
            p for p in sorted(system_dir.glob(f"{stem}_jastrow*"))
            if gpu_filter(p.name)
        ]
    else:
        matches = [
            p for p in sorted(system_dir.glob(f"{stem}_*"))
            if "_jastrow" not in p.name and gpu_filter(p.name)
        ]

    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]

    label = f"{'Jastrow + ' if jastrow else ''}{model_name}"
    print(f"\n  Multiple directories found for {label} ({system_dir.name}):")
    for i, p in enumerate(matches):
        print(f"    [{i}] {p.name}")
    while True:
        choice = input(f"  Choose [0-{len(matches) - 1}]: ").strip()
        if choice.isdigit() and 0 <= int(choice) < len(matches):
            return matches[int(choice)]
        print("  Invalid choice, try again.")


def load_inference_stats(data):
    """Return (energy, stderr, variance) from checkpoint, or Nones if absent.

    Uses the saved inference_stderr, which the runner computes over the full
    inference sample count (batch_size * inference_num_batches), the whole
    point of the large inference pass. The variance is the local energy
    variance over that same pass.
    """
    if "inference_energy" not in data:
        return None, None, None
    return (data["inference_energy"], data["inference_stderr"],
            data.get("inference_variance"))


# ============================================================================
# Plot
# ============================================================================


def _model_color(short_label, base="slater"):
    """Color for a (model, base) bar. Shared across bases except where a base has
    its own override (e.g. Jastrow PDSG)."""
    if short_label in BASELINE_COLORS:
        return BASELINE_COLORS[short_label]
    if base == "jastrow" and short_label in JASTROW_MODEL_COLORS:
        return JASTROW_MODEL_COLORS[short_label]
    return MODEL_COLORS.get(short_label, "gray")


def _model_hatch(short_label, base, hatch):
    """Drop the texture where the bar already has its own distinguishing color."""
    if base == "jastrow" and short_label in JASTROW_MODEL_COLORS:
        return None
    return hatch


def _legend_handles(model_order, bases, valid_ns, results, plotted_methods):
    """Reference-line entries (first, always) + model/base color patches, in the
    fixed _LEGEND_ORDER."""
    def _ref_handle(key):
        kw = next(kw for k, _e, kw, _l in _EXTRA_REFS if k == key)
        text = next(l for k, _e, _kw, l in _EXTRA_REFS if k == key)
        return Line2D([0], [0], linewidth=1.0, label=text, **kw)

    # Reference lines lead the legend, in descending-energy order: Jastrow base
    # -> CISD -> Exact (N=2).
    _lead = ["jastrow_base"]
    handles = [_ref_handle(k) for k in _lead if k in plotted_methods]
    handles.append(Line2D([0], [0], color="black", linewidth=1.0,
                          label="CISD"))
    for key, _enabled, _line_kw, _label in _EXTRA_REFS:
        if key in _lead or key not in plotted_methods:
            continue
        handles.append(_ref_handle(key))

    # One patch per (model, base) present, colored by the model and textured by
    # its base, in the fixed legend order.
    base_hatch = {key: hatch for key, _label, hatch in _BASES}
    base_label = {key: label.removesuffix(" base") for key, label, _hatch in _BASES}
    included_bases = {key for key, _hatch in bases}
    for label, base in _LEGEND_ORDER:
        if label not in model_order or base not in included_bases:
            continue
        if not any(base in results[n].get(label, {}) for n in valid_ns):
            continue
        # Baselines have an empty base label, so their entry is the name alone.
        text = f"{base_label[base]} + {label}" if base_label[base] else label
        h = _model_hatch(label, base, base_hatch[base])
        handles.append(mpatches.Patch(
            facecolor=_model_color(label, base), hatch=h,
            edgecolor="white" if h else "none", label=text))
    return handles


def _legend_grid(handles):
    """Lay the handles out so the reading order runs DOWN each column: the
    reference lines fill the first column (setting the column height), then the
    model patches continue down each subsequent column in order. Matplotlib
    fills a legend column-major (each column is a contiguous slice), so the
    handles are passed in their existing order once padded to a full grid.
    Returns (ordered_handles, ncol)."""
    ref_handles = [h for h in handles if isinstance(h, Line2D)]
    if not ref_handles:
        return handles, min(len(handles), 5)

    nrows = len(ref_handles)  # column height = number of reference lines
    seq = list(handles)  # references first, then models, in the desired order
    ncol = -(-len(seq) // nrows)  # ceil
    blank = Line2D([0], [0], color="none", label="")
    seq += [blank] * (nrows * ncol - len(seq))
    return seq, ncol


def plot_energy_scaling(results, refs, valid_ns, save_path):
    """Vertical bar chart: model energies relative to the CISD reference, per N,
    with a lower panel of per-particle local energy variances.

    Zero is the CISD energy (deterministic, no error band). Bars below zero are
    lower than CISD. Enabled reference energies (Jastrow base, Exact N=2) are
    drawn as horizontal lines across each N's section.

    Args:
        results: {n: {label: {base: (energy, stderr, variance)}}}, base in
                 {"slater", "jastrow"} for flows and "none" for baselines
        refs:    {n: {"cisd": {energy, D}, and optionally "jastrow_base"/
                 "exact_n2": {energy, D}}}
        valid_ns: ordered N values (low to high) that have a CISD reference
        save_path: Path to save the figure
    """
    model_order = []
    if include_ferminet_vf:
        model_order.append("FVF")
    if include_pair_deep_sets_gradient:
        model_order.append("PDSG")
    if include_pair_deep_sets:
        model_order.append("PDS")
    if include_deep_sets:
        model_order.append("DS")
    if include_ferminet_baseline:
        model_order.extend(BASELINE_COLORS)

    # Included bases (Slater / Jastrow), each drawn as its own bar per model.
    bases = [
        (key, hatch) for key, _label, hatch in _BASES
        if (key == "slater" and include_slater)
        or (key == "jastrow" and include_jastrow)
        or (key == "none" and include_ferminet_baseline)
    ]

    bar_width = 0.85
    group_sep = 1.2   # gap between N groups

    # Bars actually present in each N section (models not run at some N are
    # omitted), so a section's width scales with how many bars it holds. Ordered
    # to match the legend (_LEGEND_ORDER).
    base_hatch = dict(bases)
    present = {
        n: [(label, base, base_hatch[base])
            for label, base in _LEGEND_ORDER
            if label in model_order and base in base_hatch
            and base in results[n].get(label, {})]
        for n in valid_ns
    }

    x_positions = {}
    x_group_centers = {}
    group_edges = {}

    x = 0.0
    for idx, n in enumerate(valid_ns):
        start = x
        for label, base, _hatch in present[n]:
            x_positions[(n, label, base)] = x
            x += 1.0
        last = x - 1.0
        x_group_centers[n] = (start + last) / 2.0
        group_edges[n] = (start - 0.5, last + 0.5)
        x += group_sep

    lefts = [group_edges[n][0] for n in valid_ns]
    rights = [group_edges[n][1] for n in valid_ns]
    inner_boundaries = [(rights[i] + lefts[i + 1]) / 2 for i in range(len(valid_ns) - 1)]
    # Give the outer sections the same half-group_sep of whitespace on their
    # outer side as every section has on its internal (separator) sides.
    left_edge = lefts[0] - group_sep / 2.0
    right_edge = rights[-1] + group_sep / 2.0
    section_edges = [left_edge] + inner_boundaries + [right_edge]
    section_ranges = {
        n: (section_edges[i], section_edges[i + 1])
        for i, n in enumerate(valid_ns)
    }

    # True (unfloored) bar heights, used to set the symlog band and the
    # minimum-height floor that keeps flat bars visible.
    bar_heights = [
        _normalize(results[n][label][base][0] - refs[n]["cisd"]["energy"], n)
        for n in valid_ns for label, base, _h in present[n]
    ]
    absy = [abs(y) for y in bar_heights if y != 0]
    if Y_SCALE == "symlog":
        # Linear band edge: the smallest per-particle standard error in the
        # figure, rounded down to the preceding power of ten, so that every
        # plotted point is resolved to within its own precision.
        stderrs = [
            _normalize(results[n][label][base][1], n)
            for n in valid_ns for label, base, _h in present[n]
        ]
        stderrs = [s for s in stderrs if s > 0]
        linthresh = (10.0 ** np.floor(np.log10(min(stderrs))) if stderrs
                     else SHARED_AXIS_LINTHRESH)
        scale_ref = linthresh
    else:
        scale_ref = max(absy) if absy else 1.0
    min_bar_h = MIN_BAR_FRAC * scale_ref

    fig, (ax, ax_var) = plt.subplots(
        2, 1, sharex=True, figsize=(7.0, 4.0),
        gridspec_kw={"height_ratios": [2.0, 1.0], "hspace": 0.12})

    plotted_methods = set()
    var_values = []  # local energy variances, for the lower panel's log limits
    y_top = 0.0   # largest upper extent (bar top or error-bar cap) across the plot
    y_bot = 0.0   # lowest extent
    for n in valid_ns:
        n_data = results[n]
        E_cisd = refs[n]["cisd"]["energy"]
        s_left, s_right = section_ranges[n]

        for label in model_order:
            if label not in n_data:
                continue
            for base, hatch in bases:
                if base not in n_data[label]:
                    continue
                color = _model_color(label, base)
                energy, stderr, variance = n_data[label][base]
                xpos = x_positions[(n, label, base)]
                y = _normalize(energy - E_cisd, n)
                err = _normalize(stderr, n)
                # Floor the drawn height so a near-zero bar shows a colored
                # sliver; the error bar still marks the true value.
                draw_h = np.copysign(max(abs(y), min_bar_h), y) if y != 0 else min_bar_h
                h = _model_hatch(label, base, hatch)
                bar_kw = dict(width=bar_width, color=color, alpha=0.9,
                              align="center", zorder=3, hatch=h,
                              edgecolor="white" if h else "none",
                              linewidth=0.5 if h else 0.0)
                ax.bar(xpos, draw_h, **bar_kw)
                ax.errorbar(xpos, y, yerr=err, fmt="none",
                            color="black", capsize=3, linewidth=1.0, zorder=4)
                # Local energy variance, strictly positive, on its own log axis.
                # This is the quantity the energy error bars encode
                # (stderr = sqrt(variance / samples)), shown where it can be
                # read directly.
                if variance is not None and variance > 0:
                    # Per particle: the local energy variance is extensive, so
                    # the raw value conflates wavefunction quality with system
                    # size.
                    ax_var.bar(xpos, variance / n, **bar_kw)
                    var_values.append(variance / n)
                y_top = max(y_top, y + err, draw_h)
                y_bot = min(y_bot, y - err, draw_h)

        # Extra reference lines (Jastrow base / Exact N=2) across this section,
        # each drawn where enabled and its energy is available.
        for key, enabled, line_kw, _label in _EXTRA_REFS:
            ref = refs[n].get(key)
            if ref is None or not enabled:
                continue
            y_ref = _normalize(ref["energy"] - E_cisd, n)
            ax.hlines(y_ref, s_left, s_right, linewidth=1.0, zorder=6, **line_kw)
            plotted_methods.add(key)
            y_top = max(y_top, y_ref)
            y_bot = min(y_bot, y_ref)

    # Zero line = CISD reference.
    ax.axhline(0, color="black", linewidth=1.0, zorder=6)

    if Y_SCALE == "symlog":
        ax.set_yscale("symlog", linthresh=linthresh, linscale=SYMLOG_LINSCALE)
        # Error bars crossing this band are stretched across it, so near-zero
        # points look more uncertain than distant points of equal stderr.
        ax.axhspan(-linthresh, linthresh, color=SYMLOG_BAND_COLOR, zorder=0,
                   linewidth=0)
        # Ticks at decade values only (plus zero); no minor ticks crowding the
        # linear band around zero.
        ax.yaxis.set_major_locator(
            SymmetricalLogLocator(linthresh=linthresh, base=10, subs=(1.0,)))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(_decade_tick_label))

    # Fixed symlog range (see SHARED_AXIS_LINTHRESH / SHARED_AXIS_YMAX) rather
    # than headroom computed from the data.
    if Y_SCALE == "symlog":
        ax.set_ylim(-SHARED_AXIS_YMAX, SHARED_AXIS_YMAX)
        _shorten_odd_decade_ticks(ax)
    else:
        ax.set_ylim(
            y_bot * Y_BUFFER if y_bot < 0 else -min_bar_h,
            y_top * Y_BUFFER if y_top > 0 else min_bar_h,
        )

    for xsep in inner_boundaries:
        for a in (ax, ax_var):
            a.axvline(xsep, color="lightgray", linewidth=0.8, zorder=1)

    ax_var.set_yscale("log")
    # Bars are drawn from the axis bottom, which a log scale cannot place at
    # zero, so the range is set explicitly.
    ax_var.set_ylim(VAR_AXIS_YMIN, VAR_AXIS_YMAX)
    # Decade ticks, labeled on even exponents only, as in the energy panel.
    ax_var.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,), numticks=15))
    ax_var.yaxis.set_minor_locator(NullLocator())
    ax_var.yaxis.set_major_formatter(FuncFormatter(_decade_tick_label))
    _shorten_odd_decade_ticks(ax_var)
    ax_var.set_ylabel(r"$\mathrm{Var}[\mathrm{E}_\mathrm{loc}]\,/\,N$", fontsize=8)
    ax_var.tick_params(labelsize=7)
    ax_var.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)

    ax_var.set_xticks([x_group_centers[n] for n in valid_ns])
    ax_var.set_xticklabels([f"N = {n}" for n in valid_ns], fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_ylabel(_YLABELS[NORMALIZATION], fontsize=8)

    legend_handles = _legend_handles(
        model_order, bases, valid_ns, results, plotted_methods)
    ordered, ncol = _legend_grid(legend_handles)
    # Anchor the legend's lower-left to the axes' left spine, just above the top.
    leg = fig.legend(handles=ordered, fontsize=7, loc="lower left",
                     ncol=ncol, bbox_to_anchor=(0.0, 1.02),
                     bbox_transform=ax.transAxes, frameon=True,
                     facecolor="white", edgecolor="none", framealpha=1.0)
    leg.set_zorder(10)
    ax.set_xlim(left_edge, right_edge)
    ax.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)

    # Bars are drawn at zorder 3, above the default spine zorder, so raise the
    # spines to keep the axis lines visible where a bar meets them.
    for a in (ax, ax_var):
        for spine in a.spines.values():
            spine.set_zorder(5)

    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


# ============================================================================
# Main
# ============================================================================

def main():
    print("\n" + "=" * 70)
    print("ENERGY SCALING COMPARISON")
    print("=" * 70)
    n_values = [n for n, _ in n_gpu_pairs]
    print(
        f"System: d={dim}, omega={omega:g}, k={interaction_strength:g} | "
        f"N={n_values} | "
        f"bases={'+'.join(b for b, inc in (('Slater', include_slater), ('Jastrow', include_jastrow)) if inc)}"
    )
    print("=" * 70)

    project_root = Path(__file__).parent.parent.parent
    results_dir = project_root / "results"

    flow_models = []
    if include_deep_sets:
        flow_models.append(("DS", "deep_sets_cnf"))
    if include_pair_deep_sets:
        flow_models.append(("PDS", "pair_deep_sets_cnf"))
    if include_ferminet_vf:
        flow_models.append(("FVF", "ferminet_vf_cnf"))
    if include_pair_deep_sets_gradient:
        flow_models.append(("PDSG", "pair_deep_sets_gradient_cnf"))

    # (base key, jastrow) for each included base, in bar order.
    active_bases = []
    if include_slater:
        active_bases.append(("slater", False))
    if include_jastrow:
        active_bases.append(("jastrow", True))

    results = {}
    refs = {}

    for n, num_gpus in n_gpu_pairs:
        system_tag = f"harmonic_n{n}_d{dim}_omega{omega:g}_k{interaction_strength:g}"
        system_dir = results_dir / f"harmonic_{dim}d" / system_tag
        print(f"\nN = {n}  ({system_tag}, {num_gpus} GPU{'s' if num_gpus > 1 else ''})")

        if not system_dir.exists():
            print(f"  [skip] directory not found: {system_dir}")
            continue

        # CISD is the baseline reference (required); Jastrow base is filled in
        # below from the Jastrow-flow checkpoints.
        cisd = load_reference_energy(n, omega, interaction_strength, "cisd", dim)
        if cisd is None:
            print("  [skip] no CISD reference cached for this system")
            continue
        refs[n] = {"cisd": cisd}
        print(f"  CISD ref:         E = {cisd['energy']:.6f}  (D={cisd['D']})")

        # Exact energy is only analytic/tractable for the two-electron system.
        if PLOT_EXACT_N2 and n == 2:
            e_exact = two_particle_exact(omega=omega, k=interaction_strength)
            refs[n]["exact_n2"] = {"energy": e_exact, "D": None}
            print(f"  {'Exact (N=2)':16s}: E = {e_exact:.6f}")

        results[n] = {}

        # Flow models: load each included base (Slater / Jastrow) separately.
        for label, model_name in flow_models:
            for base, jastrow in active_bases:
                keep = flow_subset.get(n)
                if keep is not None and (label, base) not in keep:
                    continue
                mdir = find_model_dir(
                    system_dir, run_prefix, model_name,
                    jastrow=jastrow, num_gpus=num_gpus,
                )
                base_label = next(l for k, l, _h in _BASES if k == base).removesuffix(" base")
                pad = f"{base_label} + {label}"
                if mdir is None:
                    print(f"  {pad:30s}: [skip] directory not found")
                    continue
                data = load_checkpoint(mdir, suffix=run_suffix)
                if data is None:
                    print(f"  {pad:30s}: [skip] checkpoint not found in {mdir.name}")
                    continue
                # Base energy (shared by every flow run over this base at this N).
                base_key = f"{base}_base"
                if base_key not in refs[n] and "base_energy" in data:
                    refs[n][base_key] = {"energy": data["base_energy"], "D": None}
                if use_heldout_inference:
                    heldout = load_heldout_inference(mdir, suffix=run_suffix)
                    if heldout is None:
                        print(f"  {pad:30s}: [skip] no inference_heldout{run_suffix}.pkl")
                        continue
                    energy, stderr, variance = load_inference_stats(heldout)
                else:
                    energy, stderr, variance = load_inference_stats(data)
                if energy is None:
                    print(f"  {pad:30s}: [skip] no inference_energy in checkpoint")
                    continue
                results[n].setdefault(label, {})[base] = (energy, stderr, variance)
                print(f"  {pad:30s}: E = {energy:.6f} +/- {stderr:.2e}")

        # Baselines: no base wavefunction, and no augmented-dynamics suffix.
        if include_ferminet_baseline:
            for label, model_name in (("FermiNet", "ferminet_wf"),):
                mdir = find_model_dir(
                    system_dir, run_prefix, model_name,
                    jastrow=False, num_gpus=num_gpus,
                )
                if mdir is None:
                    print(f"  {label:30s}: [skip] directory not found")
                    continue
                data = load_checkpoint(mdir, suffix="")
                if data is None:
                    print(f"  {label:30s}: [skip] checkpoint not found in {mdir.name}")
                    continue
                energy, stderr, variance = load_inference_stats(data)
                if energy is None:
                    print(f"  {label:30s}: [skip] no inference_energy in checkpoint")
                    continue
                results[n].setdefault(label, {})["none"] = (energy, stderr, variance)
                print(f"  {label:30s}: E = {energy:.6f} +/- {stderr:.2e}")

    # Keep N that have a CISD reference and at least one flow model.
    valid_ns = [n for n in n_values if n in refs and results.get(n)]
    if not valid_ns:
        print("\nNo systems with a CISD reference and flow data found. Exiting.")
        return

    output_dir = results_dir / f"harmonic_{dim}d" / "energy_comp"
    output_dir.mkdir(parents=True, exist_ok=True)

    base_tag = "_" + "".join(
        t for t, inc in (("s", include_slater), ("j", include_jastrow),
                         ("f", include_ferminet_baseline)) if inc
    )

    save_path = output_dir / f"{output_name}{base_tag}_k{interaction_strength:g}.pdf"
    plot_energy_scaling(results, refs, valid_ns, save_path)
    print(f"\nSaved plot to: {save_path.relative_to(project_root)}")
    print("=" * 70)


if __name__ == "__main__":
    main()
