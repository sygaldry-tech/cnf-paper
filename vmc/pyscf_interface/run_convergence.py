"""Harmonic-trap reference energies and their basis-convergence figure.

run_reference_set computes and caches the (method, N, d_max) items in
REFERENCE_ITEMS. plot_reference_convergence_compact_hf draws CISD and HF
energies against the shell cutoff for each N from that cache.

Run:  uv run python vmc/pyscf_interface/run_convergence.py
"""

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless-safe (Modal has no display); we only savefig
import matplotlib.pyplot as plt

from vmc.pyscf_interface.reference import convergence

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_REFERENCE_DIR = _PROJECT_ROOT / "precomputation" / "reference" / "harmonic_3d"

# The reference set as explicit (method, N, d_max) items, so each problem gets
# its own cutoff: FCI is only feasible at small N (C(M,N) explodes), while CISD
# (a variational upper bound) carries the larger N to higher D.
REFERENCE_ITEMS = [
    ("fci",   2, 10),
    ("fci",   4,  6),   # FCI N=4 capped: C(M,4) explodes past ~6
    ("cisd",  2, 10),
    ("cisd",  4, 10),
    ("cisd",  10, 10),
    ("cisd",  20, 10),
    ("ccsdt", 4,  6),   # CCSD(T): non-variational comparison line
    ("hf",    2, 10),
    ("hf",    4, 10),
    ("hf",    10, 10),
    ("hf",    20, 10),
]


def run_reference_set(items=None, omega=1.0, k=1.0, on_item_done=None,
                      on_solve=None, force_methods=None):
    """Run every (method, N, d_max) item, each slicing from an AO build at the
    largest d_max. Results are cached per (N, method).

    on_item_done() is called after each item and on_solve(D) after each (N, D)
    energy is cached (e.g. to commit a Modal volume). Methods in `force_methods`
    ignore their cache and are recomputed."""
    items = items or REFERENCE_ITEMS
    force_methods = set(force_methods or ())
    global_max = max(d for _, _, d in items)
    for i, (method, N, d_max) in enumerate(items, 1):
        print(f"\n[{i}/{len(items)}] {method.upper()} N={N} (D=1..{d_max})",
              flush=True)
        convergence(N, range(1, d_max + 1), method=method,
                    omega=omega, k=k, source_D=global_max, on_solve=on_solve,
                    force=method in force_methods)
        if on_item_done is not None:
            on_item_done()
    print("\nReference set complete.")


def plot_reference_convergence_compact_hf(items=None, k=1.0, omega=1.0):
    """Compact reference-convergence figure showing CISD alongside HF per N.

    One row per N, each with its own y-axis; color encodes N. Columns:
    E(D) for CISD (solid) and HF (dashed), with the exact N=2 energy as a
    horizontal line; the successive CISD decrease E(D-1) - E(D) on a log scale;
    and the correlation energy E_HF(D) - E_CISD(D).
    """
    items = items or REFERENCE_ITEMS
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    # Per-N cutoffs for the two methods shown here.
    d_max_cisd = {N: d for method, N, d in items if method == "cisd"}
    d_max_hf = {N: d for method, N, d in items if method == "hf"}
    Ns = sorted(d_max_cisd)
    d_max = max(d_max_cisd.values())

    colors = plt.cm.viridis(np.linspace(0.85, 0.0, len(Ns)))
    color_of = dict(zip(Ns, colors))

    nrows = len(Ns)
    fig, axes = plt.subplots(nrows, 3, figsize=(7.0, 4.0), sharex="col",
                             squeeze=False)

    have_hf = have_exact = False
    for i, N in enumerate(Ns):
        ax_e, ax_d, ax_c = axes[i, 0], axes[i, 1], axes[i, 2]
        c = color_of[N]

        conv = convergence(N, range(1, d_max_cisd[N] + 1),
                           method="cisd", omega=omega, k=k)
        D = np.array(conv["D"]); E = np.array(conv["energy"])
        ax_e.plot(D, E, "-o", color=c, ms=3, lw=1.2)
        # CISD decreases monotonically with D (variational), so the successive
        # decrement E(D-1) - E(D) is positive; no absolute value.
        ax_d.semilogy(D[1:], -np.diff(E), "-o", color=c, ms=3, lw=1.2)

        if N in d_max_hf:
            conv_hf = convergence(N, range(1, d_max_hf[N] + 1),
                                  method="hf", omega=omega, k=k)
            D_hf = np.array(conv_hf["D"]); E_hf = np.array(conv_hf["energy"])
            ax_e.plot(D_hf, E_hf, "--s", color=c, ms=3, lw=1.0, mfc="none")
            # Correlation energy E_hf - E_cisd (> 0) over the common D range, on
            # its own per-row scale so its growth with N is visible.
            d_common = min(d_max_cisd[N], d_max_hf[N])
            e_corr = E_hf[:d_common] - E[:d_common]
            ax_c.plot(D[:d_common], e_corr, "-o", color=c, ms=3, lw=1.2)
            ax_c.yaxis.set_major_locator(MaxNLocator(nbins=3))
            ax_c.tick_params(labelsize=7)
            have_hf = True

        if N == 2 and conv.get("exact") is not None:
            ax_e.axhline(conv["exact"], color="k", ls="-", lw=1.0, zorder=0)
            have_exact = True

        # Own y-axis per row, kept to a few ticks so short panels stay legible.
        ax_e.set_xlim(right=d_max + 0.8)
        ax_e.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax_e.tick_params(labelsize=7)
        ax_d.tick_params(labelsize=7)
        # Slight extra headroom above and below so the markers clear the axes.
        lo_d, hi_d = ax_d.get_ylim()
        ax_d.set_ylim(bottom=lo_d * 0.8, top=hi_d * 1.2)
        lo_e, hi_e = ax_e.get_ylim()
        pad_e = 0.05 * (hi_e - lo_e)
        ax_e.set_ylim(bottom=lo_e - pad_e, top=hi_e + pad_e)

    for col in range(3):
        axes[-1, col].set_xticks(list(range(2, d_max + 1, 2)))
        axes[-1, col].set_xlabel(r"shell cutoff $n_{\max}$", fontsize=8)

    # One shared y-label per column, centered on the middle row.
    mid = nrows // 2
    axes[mid, 0].set_ylabel(r"$E(n_{\max})$", fontsize=8)
    axes[mid, 1].set_ylabel(r"$E(n_{\max}-1) - E(n_{\max})$", fontsize=8)
    axes[mid, 2].set_ylabel(r"$E_{\mathrm{HF}}(D) - E_{\mathrm{CISD}}(D)$", fontsize=8)

    # Column headers on the top row.
    axes[0, 0].set_title("Energy", fontsize=8)
    axes[0, 1].set_title("Basis Convergence", fontsize=8)
    axes[0, 2].set_title("Correlation Energy", fontsize=8)

    # One shared legend above the columns: per-N colors, then the line-style key
    # for CISD vs HF (and the exact line).
    handles = [Line2D([0], [0], color=color_of[N], ls="-", marker="o", ms=3,
                      lw=1.2, label=f"$N={N}$") for N in Ns]
    handles.append(Line2D([0], [0], color="k", ls="-", marker="o", ms=3,
                          lw=1.2, label="CISD"))
    if have_hf:
        handles.append(Line2D([0], [0], color="k", ls="--", marker="s", ms=3,
                              lw=1.0, mfc="none", label="HF"))
    if have_exact:
        handles.append(Line2D([0], [0], color="k", ls="-", lw=1.0,
                              label="Exact ($N=2$)"))
    fig.legend(handles=handles, fontsize=7, loc="lower center",
               bbox_to_anchor=(0.5, 0.99), ncol=len(handles), frameon=False)

    fig.tight_layout(rect=(0, 0, 1, 1.0), h_pad=0.2)
    _REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    out = _REFERENCE_DIR / f"reference_convergence_compact_hf_omega{omega:g}_k{k:g}.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    plot_reference_convergence_compact_hf()
