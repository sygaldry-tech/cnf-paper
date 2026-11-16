"""Model colors and legend order shared by compare_models.py and energy_vs_n.py."""

# Per-architecture colors, shared by both the Slater and Jastrow variants of
# each model.
MODEL_COLORS = {
    'DS':   '#2ca02c',  # green
    'PDS':  '#ff7f0e',  # orange
    'FVF':  '#d62728',  # red
    'PDSG': '#17becf',  # teal
}

# Jastrow-base variants whose color differs from the Slater-base one.
JASTROW_MODEL_COLORS = {
    'PDSG': '#1f77b4',  # blue
}

# Non-flow baselines, keyed by label (no Slater/Jastrow variant).
BASELINE_COLORS = {
    'FermiNet': '#9467bd',  # purple
}

# Model legend priority, highest first.
MODEL_LEGEND_ORDER = ['PDSG', 'FVF', 'PDS', 'DS']
