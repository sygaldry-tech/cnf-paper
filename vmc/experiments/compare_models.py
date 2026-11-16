"""Compare convergence results for harmonic trap experiments.

For each (N, num_gpus) in n_gpu_pairs, loads every available run for that system:
the DS, PDS, PDSG, and FVF flows on Slater and Jastrow-Slater bases, and the
FermiNet baseline. Writes convergence plots (by iteration and by wall-clock time),
an inference energy comparison, a per-phase timing chart, and ODE step counts to
results/harmonic_{dim}d/{system_tag}/comparison/.

Configure system parameters at the top of the file.
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from vmc.utils import plot_convergence, MODEL_COLORS, JASTROW_MODEL_COLORS, MODEL_LEGEND_ORDER
from vmc.utils.plot_style import BASELINE_COLORS
from vmc.pyscf_interface.reference import load_reference_energy
from vmc.experiments.configs.config_shared import SHARED


# ============================================================================
# SYSTEM CONFIGURATION - Edit these values to match your experiments
# ============================================================================

# (num_particles, num_gpus) pairs to compare. Each produces its own set of plots
# saved under results/harmonic_{dim}d/{system_tag}/comparison/. Directories are expected to end
# with _gpu{num_gpus} for num_gpus > 1, or no suffix for 1.
n_gpu_pairs = [(2, 1), (4, 1), (10, 2), (20, 4), (35, 8)]

dim = 3
omega = 1.0
interaction_strength = SHARED["interaction_strength"]

# Suffix appended to checkpoint/model filenames by the training scripts.
# Common values: "" (no suffix), "_aug" (augmented dynamics).
run_suffix = "_aug"

# Prefix prepended to experiment directory names by the training scripts.
# Use "modal_" to compare runs downloaded from Modal, "" for local runs.
run_prefix = "modal_"
# run_prefix = ""

# Flow inference energies from inference_heldout{suffix}.pkl (samples unseen in
# training, see inference_heldout.py) rather than the checkpoint's in-sample pass.
# A flow run without that file gets no inference point. The FermiNet baseline
# always uses its checkpoint, whose inference samples are fresh MCMC.
use_heldout_inference = True

# Filter which wavefunction types to include in the comparison.
include_slater = True
include_jastrow = True

# Filter which CNF vector field architectures to include.
include_deep_sets = True
include_pair_deep_sets = True
include_pair_deep_sets_gradient = True
include_ferminet_vf = True

# Include the FermiNet baseline (baselines/), which is not a flow: it is trained
# and stored in the same layout, so it is read here as another series. Runs that
# do not exist are skipped, leaving the flow-only figures unchanged.
include_ferminet_baseline = True

# Wall-clock plot y-limits, expressed relative to u = (base energy - best energy).
# Top   = base + WALLCLOCK_YLIM_ABOVE_BASE * u   (fraction of u above the base)
# Bottom = best - WALLCLOCK_YLIM_BELOW_BEST * u  (fraction of u below the best)
WALLCLOCK_YLIM_ABOVE_BASE = 0.25
WALLCLOCK_YLIM_BELOW_BEST = 0.10

# Base is distinguished by line style instead of color: Slater solid, Jastrow
# dashed, except PDSG's Jastrow variant which gets its own color+solid line
# (see MODEL_COLORS / JASTROW_MODEL_COLORS in vmc.utils.plot_style).
_PLOT_COLORS = {}
_PLOT_LINESTYLES = {}
for _m, _c in MODEL_COLORS.items():
    _PLOT_COLORS[f'Slater + {_m}']  = _c
    _PLOT_COLORS[f'Jastrow + {_m}'] = _c
    _PLOT_LINESTYLES[f'Slater + {_m}']  = '-'
    _PLOT_LINESTYLES[f'Jastrow + {_m}'] = '--'
for _m, _c in JASTROW_MODEL_COLORS.items():
    _PLOT_COLORS[f'Jastrow + {_m}'] = _c
    _PLOT_LINESTYLES[f'Jastrow + {_m}'] = '-'
# Baselines carry their own label, with no base-wavefunction prefix.
for _m, _c in BASELINE_COLORS.items():
    _PLOT_COLORS[_m] = _c
    _PLOT_LINESTYLES[_m] = '-'

# Reference-line styles: solid CISD, dotted Slater base, dashed Jastrow base
# (all black; distinguished by linestyle only).
_REFERENCE_LINESTYLES = {
    'CISD':         '-',
    'Slater base':  ':',
    'Jastrow base': '--',
}

# Legend order: models first (Jastrow before Slater within each model), by
# MODEL_LEGEND_ORDER priority, then reference lines last in descending energy
# order (Slater base, then Jastrow base, then CISD).
_LABEL_ORDER = [
    label for _m in MODEL_LEGEND_ORDER for label in (f'Jastrow + {_m}', f'Slater + {_m}')
] + list(BASELINE_COLORS) + ['Slater base', 'Jastrow base', 'CISD']


# ============================================================================
# Helper Functions
# ============================================================================

def load_checkpoint(data_dir, suffix=""):
    """Load checkpoint data from experiment directory.

    Args:
        data_dir: Path to experiment data directory
        suffix: Filename suffix used by the training script (e.g. "_aug")

    Returns:
        Dictionary with checkpoint data, or None if not found
    """
    checkpoint_path = Path(data_dir) / f'checkpoint{suffix}.pkl'

    if not checkpoint_path.exists():
        return None

    with open(checkpoint_path, 'rb') as f:
        data = pickle.load(f)

    return data


def load_heldout_inference(data_dir, suffix=""):
    """Load inference_heldout{suffix}.pkl from an experiment directory, or None."""
    path = Path(data_dir) / f'inference_heldout{suffix}.pkl'
    if not path.exists():
        return None
    with open(path, 'rb') as f:
        return pickle.load(f)


# ============================================================================
# Summary Plots
# ============================================================================

def plot_timing_comparison(
    iteration_times_dict,
    sample_times_dict,
    gradient_and_energy_times_dict,
    natural_gradient_times_dict,
    save_path,
):
    """Stacked bar chart of median iteration time per model.

    Bars are segmented by phase: Sample, Energy+Grad, Natural grad, Overhead,
    and ordered left to right by decreasing median iteration time.

    Args:
        iteration_times_dict: {label: [total_time_per_iter, ...]}
        sample_times_dict: {label: [sample_time_per_iter, ...]}
        gradient_and_energy_times_dict: {label: [grad_energy_time_per_iter, ...]}
        natural_gradient_times_dict: {label: [nat_grad_time_per_iter, ...]}
        save_path: path to save the figure
    """
    # Order bars left to right by decreasing total median iteration time.
    labels = sorted(
        iteration_times_dict.keys(),
        key=lambda l: np.median(iteration_times_dict[l]),
        reverse=True,
    )
    n = len(labels)
    x_positions = np.arange(n)

    segment_names = ['Sample', 'Energy+Grad', 'Natural grad', 'Overhead']
    segment_colors = ['#4e9af1', '#e67e22', '#2ecc71', '#b0b0b0']

    def get_segments(label):
        it = np.array(iteration_times_dict[label])
        s  = np.array(sample_times_dict.get(label) or [0.0] * len(it))
        g  = np.array(gradient_and_energy_times_dict.get(label) or [0.0] * len(it))
        ng = np.array(natural_gradient_times_dict.get(label) or [0.0] * len(it))
        oh = np.maximum(it - s - g - ng, 0.0)
        return s, g, ng, oh

    fig, ax = plt.subplots(figsize=(3.5, 2.5))

    bottoms = np.zeros(n)
    for seg_name, color in zip(segment_names, segment_colors):
        seg_idx = segment_names.index(seg_name)
        values = np.array([np.median(get_segments(l)[seg_idx]) for l in labels])
        ax.bar(
            x_positions, values, bottom=bottoms,
            color=color, label=seg_name,
            edgecolor='white', linewidth=0.4,
        )
        bottoms += values

    ax.set_ylabel('Median iteration time (s)', fontsize=8)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=7)
    ax.tick_params(labelsize=7)
    ax.grid(axis='y', linestyle=':', alpha=0.5)
    ax.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches='tight')
    plt.close(fig)


def plot_energy_comparison(means_dict, stderrs_dict, save_path, reference_energies=None):
    """Plot mean energy +/- one stderr for each method.

    Args:
        means_dict: {label: mean_energy}
        stderrs_dict: {label: stderr}
        save_path: path to save the figure
        reference_energies: optional dict of {name: energy} reference lines
    """
    labels = list(means_dict.keys())
    n = len(labels)

    means = [means_dict[l] for l in labels]
    stderrs = [stderrs_dict[l] for l in labels]

    color = (100/255, 60/255, 160/255)
    fig, ax = plt.subplots(figsize=(max(5, 1.5 * n), 5))

    x_positions = np.arange(n)
    ax.errorbar(x_positions, means, yerr=stderrs,
                fmt='o', color=color, capsize=4, zorder=5,
                label=r'Mean $\pm$ stderr')

    # Reference lines
    if reference_energies:
        ref_styles = [('--', 'black'), (':', 'gray'), ('-.', 'dimgray')]
        for i, (name, energy) in enumerate(reference_energies.items()):
            ls, c = ref_styles[i % len(ref_styles)]
            ax.axhline(energy, linestyle=ls, color=c, linewidth=1.2,
                       label=f'{name}: {energy:.4f}', zorder=3)

    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, rotation=15, ha='right')

    # Annotate each point with its mean energy value
    for xi, mean in zip(x_positions, means):
        ax.annotate(f'{mean:.4f}', xy=(xi, mean),
                    xytext=(6, 0), textcoords='offset points',
                    va='center', ha='left', fontsize=7, color=color)

    ax.set_ylabel('Energy')
    ax.set_title('Energy comparison (inference estimate)')
    ax.legend(fontsize=8)
    ax.grid(axis='y', linestyle=':', alpha=0.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ============================================================================
# Main Plotting Function
# ============================================================================

def run_one(num_particles, num_gpus):
    print('\n' + '='*70)
    print('HARMONIC TRAP COMPARISON PLOT')
    print('='*70)
    print(f'System: {num_particles} fermions in {dim}D | omega = {omega}, k = {interaction_strength} | GPUs = {num_gpus}')
    print('='*70 + '\n')

    project_root = Path(__file__).parent.parent.parent
    system_tag = f'harmonic_n{num_particles}_d{dim}_omega{omega:g}_k{interaction_strength:g}'
    system_dir = project_root / 'results' / f'harmonic_{dim}d' / system_tag
    prefix = run_prefix

    def _find_model(model_name, jastrow=False):
        """Return matching model dir; prompts user to choose if multiple found."""
        import sys
        import re
        if num_gpus > 1:
            gpu_filter = lambda name: name.endswith(f'_gpu{num_gpus}')
        else:
            gpu_filter = lambda name: not re.search(r'_gpu\d+$', name)
        if jastrow:
            matches = [p for p in sorted(system_dir.glob(f'{prefix}{model_name}_jastrow*'))
                       if gpu_filter(p.name)]
        else:
            matches = [p for p in sorted(system_dir.glob(f'{prefix}{model_name}_*'))
                       if '_jastrow' not in p.name and gpu_filter(p.name)]
        if not matches:
            return None
        if len(matches) == 1:
            return matches[0]
        label = f"{'Jastrow + ' if jastrow else ''}{model_name}"
        print(f"\n  Multiple directories found for {label}:")
        for i, p in enumerate(matches):
            print(f"    [{i}] {p.name}")
        if sys.stdin.isatty():
            while True:
                choice = input(f"  Choose [0-{len(matches) - 1}]: ").strip()
                if choice.isdigit() and 0 <= int(choice) < len(matches):
                    return matches[int(choice)]
                print("  Invalid choice, try again.")
        else:
            print(f"  Non-interactive: defaulting to {matches[0].name}")
            return matches[0]

    # Experiment definitions: (label, directory or None, checkpoint_suffix)
    # Order controls plot layering (last entry drawn on top).
    # All experiments are always loaded; include_* flags filter the main convergence plot only.
    experiments_to_check = [
        ('Slater + FVF',     _find_model('ferminet_vf_cnf'),                          run_suffix),
        ('Jastrow + FVF',    _find_model('ferminet_vf_cnf', jastrow=True),            run_suffix),
        ('Slater + PDSG',    _find_model('pair_deep_sets_gradient_cnf'),              run_suffix),
        ('Jastrow + PDSG',   _find_model('pair_deep_sets_gradient_cnf', jastrow=True), run_suffix),
        ('Slater + PDS',     _find_model('pair_deep_sets_cnf'),                       run_suffix),
        ('Jastrow + PDS',    _find_model('pair_deep_sets_cnf', jastrow=True),         run_suffix),
        ('Slater + DS',      _find_model('deep_sets_cnf'),                            run_suffix),
        ('Jastrow + DS',     _find_model('deep_sets_cnf', jastrow=True),              run_suffix),
        # Baseline: not a flow, so no base prefix and no augmented-dynamics suffix.
        ('FermiNet',         _find_model('ferminet_wf'),                              ''),
    ]

    _slater_labels  = {'Slater + DS', 'Slater + PDS', 'Slater + FVF', 'Slater + PDSG'}
    _jastrow_labels = {'Jastrow + DS', 'Jastrow + PDS', 'Jastrow + FVF', 'Jastrow + PDSG'}
    _baseline_labels = set(BASELINE_COLORS)

    # Labels to include in the main convergence plot (respects include_* flags)
    main_plot_labels = set()
    if include_slater:                  main_plot_labels |= _slater_labels
    if include_jastrow:                 main_plot_labels |= _jastrow_labels
    if not include_deep_sets:           main_plot_labels -= {'Slater + DS', 'Jastrow + DS'}
    if not include_pair_deep_sets:      main_plot_labels -= {'Slater + PDS', 'Jastrow + PDS'}
    if not include_ferminet_vf:         main_plot_labels -= {'Slater + FVF', 'Jastrow + FVF'}
    if not include_pair_deep_sets_gradient:  main_plot_labels -= {'Slater + PDSG', 'Jastrow + PDSG'}
    if include_ferminet_baseline:       main_plot_labels |= _baseline_labels

    # Load available checkpoints
    iterations_dict = {}
    energies_dict = {}
    variances_dict = {}
    batch_sizes = {}
    convergence_windows = {}
    base_energies = {}
    base_variances = {}
    iteration_times_dict = {}
    sample_times_dict = {}
    gradient_and_energy_times_dict = {}
    natural_gradient_times_dict = {}
    ode_max_steps_dict = {}
    inference_means = {}
    inference_stderrs = {}
    num_params_dict = {}

    for label, exp_dir, ckpt_suffix in experiments_to_check:
        if exp_dir is None or not exp_dir.exists():
            print(f'  skipped  {label} (no data at expected path)')
            continue

        data = load_checkpoint(exp_dir, ckpt_suffix)
        if data is None:
            print(f'  skipped  {label} (checkpoint{ckpt_suffix}.pkl not found in {exp_dir.name})')
            continue

        iterations_dict[label] = data['iterations']
        energies_dict[label] = data['energies']
        variances_dict[label] = data['local_energy_variances']

        if 'config' in data and 'batch_size' in data['config']:
            batch_sizes[label] = data['config']['batch_size']

        cfg = data.get('config', {})
        if 'convergence_window' in cfg:
            convergence_windows[label] = cfg['convergence_window']

        if 'base_energy' in data:
            base_energies[label] = data['base_energy']

        # Reconstruct the base local-energy variance from its stored stderr:
        # stderr = sqrt(var / N_total), N_total = batch_size * inference_num_batches.
        if 'base_energy_stderr' in data:
            bs = data.get('batch_size') or cfg.get('batch_size', 1)
            nb = cfg.get('inference_num_batches', 25)
            base_variances[label] = data['base_energy_stderr'] ** 2 * bs * nb

        if 'ode_max_steps' in data and any(s > 0 for s in data['ode_max_steps']):
            ode_max_steps_dict[label] = data['ode_max_steps']

        if 'iteration_times' in data:
            iteration_times_dict[label] = data['iteration_times']
            sample_times_dict[label] = data.get('sample_times', [])
            gradient_and_energy_times_dict[label] = data.get('gradient_and_energy_times', [])
            natural_gradient_times_dict[label] = data.get('natural_gradient_times', [])

        inference_src = data
        if use_heldout_inference and label not in _baseline_labels:
            inference_src = load_heldout_inference(exp_dir, ckpt_suffix)
            if inference_src is None:
                print(f'  no held-out inference for {label} (inference_heldout{ckpt_suffix}.pkl)')
                inference_src = {}
        if 'inference_energy' in inference_src:
            inference_means[label] = inference_src['inference_energy']
            # Use the saved inference_stderr, which is computed over the full
            # inference sample count (batch_size * inference_num_batches), not just
            # recomputed from batch_size alone (which would understate it).
            inference_stderrs[label] = inference_src['inference_stderr']

        num_params = data.get('num_params')
        if num_params is not None:
            num_params_dict[label] = num_params
        param_str = f', params: {num_params:,}' if num_params is not None else ''
        print(f'  loaded   {label} ({len(data["iterations"])} iters{param_str}, '
              f'dir: {exp_dir.name})')

    if not energies_dict:
        print('\nNo experiment data found. Run the training scripts first.')
        return

    # ========================================================================
    # Reference Energies
    # ========================================================================

    print('\n' + '='*70)
    print(f'REFERENCE ENERGIES  [N={num_particles}, {num_gpus} GPU{"s" if num_gpus > 1 else ""}]')
    print('='*70)

    reference_energies = {}
    reference_variances = {}

    for label, E in base_energies.items():
        short = label.split('+')[0].strip()  # e.g. "Slater" or "Jastrow"
        key = f'{short} base'
        if key not in reference_energies:
            reference_energies[key] = E
            if label in base_variances:
                reference_variances[key] = base_variances[label]
            print(f'  {key:16s}: {E:.6f}  (from {label} checkpoint)')

    # CISD reference (largest available cutoff D), drawn as a horizontal line.
    cisd = load_reference_energy(num_particles, omega, interaction_strength, 'cisd', dim)
    if cisd is not None:
        reference_energies['CISD'] = cisd['energy']
        print(f'  {"CISD":16s}: {cisd["energy"]:.6f}  (D={cisd["D"]})')
    else:
        print('  CISD            : [none cached]')

    # ========================================================================
    # Plots
    # ========================================================================

    output_dir = system_dir / 'comparison'
    output_dir.mkdir(parents=True, exist_ok=True)

    gpu_tag = f'_gpu{num_gpus}' if num_gpus > 1 else ''

    def _filter(d, labels):
        return {l: v for l, v in d.items() if l in labels}

    def _batch_size_for(labels):
        bs = _filter(batch_sizes, labels)
        if bs and len(set(bs.values())) == 1:
            return list(bs.values())[0]
        return bs if bs else None

    def _inset_iters_for(labels):
        """Inset window = the runs' convergence window (max if they differ),
        or 50 if none recorded one."""
        cw = _filter(convergence_windows, labels)
        return max(cw.values()) if cw else 50

    # Convergence plots: architecture comparison across all included bases, by
    # iteration and by wall-clock time. Both use identical series and the same
    # relative y-limits; they differ only in the x-axis (iteration index vs
    # wall-clock time). Flow models start exactly at their base energy: the full
    # series is kept but the iteration-0 energy is replaced by the base energy
    # (the flow is close to identity there).
    arch_labels = main_plot_labels
    if arch_labels & energies_dict.keys():
        arch_series = list(_filter(iterations_dict, arch_labels))
        arch_energies, arch_variances, arch_iters = {}, {}, {}
        for l in arch_series:
            if l in base_energies:
                arch_iters[l]     = list(iterations_dict[l])
                arch_energies[l]  = [base_energies[l]] + list(energies_dict[l][1:])
                arch_variances[l] = ([base_variances.get(l, variances_dict[l][0])]
                                     + list(variances_dict[l][1:]))
            else:
                arch_iters[l]     = list(iterations_dict[l][1:])
                arch_energies[l]  = list(energies_dict[l][1:])
                arch_variances[l] = list(variances_dict[l][1:])

        # Shared energy y-limits relative to u = (Slater base - best converged
        # energy): bottom = best - BELOW_BEST * u, top = base + ABOVE_BASE * u.
        _wc_ylim = None
        _sbase = reference_energies.get('Slater base')
        _finals = [e[-1] for e in arch_energies.values() if len(e) > 0]
        if _sbase is not None and _finals:
            _best = min(_finals)
            u = _sbase - _best
            if u > 0:
                _wc_ylim = (_best - WALLCLOCK_YLIM_BELOW_BEST * u,
                            _sbase + WALLCLOCK_YLIM_ABOVE_BASE * u)

        # Shared variance y-limits, applied in LOG space so the margins occupy the
        # same visual proportions as the (linear) energy axis. "base" = highest
        # starting variance among flow models; "best" = lowest final variance
        # across all models.
        _wc_var_ylim = None
        _flow_starts_var = [arch_variances[l][0] for l in arch_variances
                            if len(arch_variances[l]) > 0]
        _all_finals_var = [v[-1] for v in arch_variances.values() if len(v) > 0]
        if _flow_starts_var and _all_finals_var:
            v_base = max(_flow_starts_var)
            v_best = min(_all_finals_var)
            if v_best > 0 and v_base > v_best:
                log_u = np.log(v_base) - np.log(v_best)
                _wc_var_ylim = (
                    np.exp(np.log(v_best) - WALLCLOCK_YLIM_BELOW_BEST * log_u),
                    np.exp(np.log(v_base) + WALLCLOCK_YLIM_ABOVE_BASE * log_u),
                )

        # Iterations on the x-axis.
        arch_path = output_dir / f'architecture_comparison{gpu_tag}.pdf'
        plot_convergence(
            iterations=arch_iters,
            energies=arch_energies,
            local_variances=arch_variances,
            save_path=arch_path,
            batch_size=_batch_size_for(set(arch_series)),
            reference_energies=reference_energies,
            reference_variances=reference_variances,
            num_inset_iterations=_inset_iters_for(set(arch_series)),
            semilogx=False,
            ylim=_wc_ylim,
            var_ylim=_wc_var_ylim,
            label_order=_LABEL_ORDER,
            colors=_PLOT_COLORS,
            linestyles=_PLOT_LINESTYLES,
            reference_linestyles=_REFERENCE_LINESTYLES,
            solid_legend_frame=True,
        )
        print(f'Saved architecture comparison plot to: {arch_path.relative_to(project_root)}')

        # Wall-clock time on the x-axis (cumulative; iteration 0 dropped).
        # Each line is shifted so its first point sits at t=0.
        wallclock_iters = {}
        for l in arch_series:
            if l not in iteration_times_dict:
                continue
            cum = np.cumsum(iteration_times_dict[l][1:])
            wallclock_iters[l] = list(cum - cum[0]) if len(cum) else []
        if wallclock_iters:
            wc_keys = set(wallclock_iters.keys())
            arch_time_path = output_dir / f'architecture_comparison_wallclock{gpu_tag}.pdf'
            # Drop the prepended iteration-0 base point for flow models so the
            # series length matches the wall-clock times (which start at iter 1).
            _wc_energies  = {l: (arch_energies[l][1:] if l in base_energies else arch_energies[l])
                             for l in wc_keys}
            _wc_variances = {l: (arch_variances[l][1:] if l in base_energies else arch_variances[l])
                             for l in wc_keys}
            plot_convergence(
                iterations=wallclock_iters,
                energies=_wc_energies,
                local_variances=_wc_variances,
                save_path=arch_time_path,
                batch_size=_batch_size_for(wc_keys),
                reference_energies=reference_energies,
                reference_variances=reference_variances,
                # No inset here: the converged energies it would show are the
                # same ones the iteration-axis panel's inset already resolves.
                num_inset_iterations=0,
                semilogx=False,
                ylim=_wc_ylim,
                var_ylim=_wc_var_ylim,
                xlabel='Wall clock time (s)',
                label_order=_LABEL_ORDER,
                colors=_PLOT_COLORS,
                linestyles=_PLOT_LINESTYLES,
                reference_linestyles=_REFERENCE_LINESTYLES,
                solid_legend_frame=True,
            )
            print(f'Saved wall-clock comparison plot to: {arch_time_path.relative_to(project_root)}')

    if inference_means:
        comparison_path = output_dir / f'energy_comparison{gpu_tag}.png'
        plot_energy_comparison(
            means_dict=inference_means,
            stderrs_dict=inference_stderrs,
            save_path=comparison_path,
            reference_energies={'CISD': reference_energies['CISD']}
                if 'CISD' in reference_energies else None,
        )
        print(f'Saved energy comparison to:    {comparison_path.relative_to(project_root)}')

    if iteration_times_dict:
        timing_path = output_dir / f'timing_comparison{gpu_tag}.pdf'
        plot_timing_comparison(
            iteration_times_dict=iteration_times_dict,
            sample_times_dict=sample_times_dict,
            gradient_and_energy_times_dict=gradient_and_energy_times_dict,
            natural_gradient_times_dict=natural_gradient_times_dict,
            save_path=timing_path,
        )
        print(f'Saved timing comparison to:    {timing_path.relative_to(project_root)}')

    if ode_max_steps_dict:
        ode_path = output_dir / f'ode_steps_comparison{gpu_tag}.png'
        fig, ax = plt.subplots(figsize=(9, 4))
        for label, steps in ode_max_steps_dict.items():
            iters = iterations_dict[label]
            ax.plot(iters[:len(steps)], steps, label=label, linewidth=1.2)
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Max ODE evaluations')
        ax.set_title('Max ODE evaluations per iteration')
        ax.legend(fontsize=8)
        ax.grid(linestyle=':', alpha=0.5)
        fig.tight_layout()
        fig.savefig(ode_path, dpi=150)
        plt.close(fig)
        print(f'Saved ODE steps comparison to: {ode_path.relative_to(project_root)}')

    # ========================================================================
    # Summary
    # ========================================================================

    print('\n' + '='*70)
    print(f'FINAL METRICS  [N={num_particles}, {num_gpus} GPU{"s" if num_gpus > 1 else ""}]')
    print('='*70)

    for label in energies_dict:
        num_iters = len(iterations_dict[label])
        n_params = num_params_dict.get(label)
        inf_energy = inference_means.get(label)
        inf_stderr = inference_stderrs.get(label)

        print(f'\n{label}:')
        print(f'  Iterations:      {num_iters}')
        if inf_energy is not None:
            print(f'  Inference energy:  {inf_energy:.6f} +/- {inf_stderr:.2e}')
        if n_params:
            print(f'  Parameters:        {n_params:,}')
        if label in base_energies and inf_energy is not None:
            print(f'  Energy lowering:   {base_energies[label] - inf_energy:.6f}')

    print('\n' + '='*70)


def main():
    for num_particles, num_gpus in n_gpu_pairs:
        run_one(num_particles, num_gpus)


if __name__ == '__main__':
    main()
