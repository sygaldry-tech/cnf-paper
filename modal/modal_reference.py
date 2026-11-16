"""Modal runner: harmonic-trap HF/CISD/CCSD(T)/FCI reference energies on one CPU box.

Runs every REFERENCE_ITEMS sweep across shell cutoffs D in a single many-core
container (PySCF is OpenMP/BLAS threaded). AO integrals are built once in memory
at the largest cutoff and sliced for every item; only the per-(N, D, method)
energies are cached, on the vmc-results volume under
/precomputation/reference/harmonic_3d, matching the local layout. The
convergence figure is written alongside, and the local entrypoint downloads
both back into precomputation/reference/.

Usage:
    modal run modal/modal_reference.py   # full remote sweep
    python modal/modal_reference.py      # replot from the local cache only
"""

import shutil
import subprocess
from pathlib import Path

import modal

from vmc.experiments.configs.config_shared import SHARED

_ROOT = Path(__file__).parent.parent

# ============================================================================
# Config
# ============================================================================

N_CPUS = 32
K = SHARED["interaction_strength"]   # Coulomb interaction strength (from config_shared)
OMEGA = 1.0            # trap frequency

# The reference set: (method, N, d_max) per curve. Methods:
#   "hf"    - Hartree-Fock.
#   "cisd"  - singles+doubles CI (variational upper bound).
#   "ccsdt" - CCSD(T), not variational. Custom solver peak memory ~ nvir^4
#             (D=10 fits, D=12 does not).
#   "fci"   - exact in-basis; small N only, as the determinant space grows as C(M, N).
# Ordered most-expensive-first so an OOM fails early. The default is the
# reproducibility check in REPRODUCING.md; the commented list is the paper's set.
REFERENCE_ITEMS = [
    ("cisd", 4, 10),
    ("cisd", 2, 10),
    ("hf", 4, 10),
    ("hf", 2, 10),
]
# REFERENCE_ITEMS = [
#     ("cisd", 35, 10),
#     ("cisd", 20, 10),
#     ("cisd", 10, 10),
#     ("cisd", 4, 10),
#     ("cisd", 2, 10),
#     ("ccsdt", 35,  5),
#     ("ccsdt", 20,  5),
#     ("ccsdt", 10,  5),
#     ("ccsdt", 4,  5),
#     ("ccsdt", 2,  5),
#     ("fci",  4,  5),
#     ("fci",  2, 5),
#     ("hf", 35, 10),
#     ("hf", 20, 10),
#     ("hf", 10, 10),
#     ("hf", 4, 10),
#     ("hf", 2, 10),
# ]

# Container memory in MB. The custom CISD peaks near 215 GB at D=12 (resident
# AO integrals + packed vvvv); raise this before running D=12.
MEMORY_MB = 32768

UPLOAD_LOCAL_CACHE = True   # push local reference caches to the volume first
DOWNLOAD_RESULTS = True     # pull caches and plot back when done

# Methods whose cached energies are recomputed and overwritten, e.g. {"ccsdt"};
# set() reuses every cached value.
# FORCE_RECOMPUTE_METHODS = set(('cisd'))
FORCE_RECOMPUTE_METHODS = set()

# CISD solver: True = custom single-channel solver, False = PySCF UHF+UCISD
# (OOMs at large norb; for cross-checks at small D).
USE_CUSTOM_CISD = True

# CCSD(T) solver: True = custom single-channel GCCSD(T), False = PySCF
# UHF+UCCSD (OOMs at large norb; for cross-checks at small D).
USE_CUSTOM_CCSDT = True

app = modal.App("vmc-reference")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libopenblas-dev", "liblapack-dev", "gfortran")
    .env({
        # Unbuffered stdout so progress lines stream to the Modal logs promptly.
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": str(N_CPUS),
        "OPENBLAS_NUM_THREADS": str(N_CPUS),
        "MKL_NUM_THREADS": str(N_CPUS),
        # PySCF sizes vvvv-ladder blocks as (max_memory - RSS), and the custom
        # solver's arrays count toward RSS, so leave only a small OS margin.
        "PYSCF_MAX_MEMORY": str(int(MEMORY_MB * 0.95)),
        "VMC_CUSTOM_CISD": "1" if USE_CUSTOM_CISD else "0",
        "VMC_CUSTOM_CCSDT": "1" if USE_CUSTOM_CCSDT else "0",
    })
    .add_local_file(str(_ROOT / "pyproject.toml"), "/root/pyproject.toml", copy=True)
    .add_local_file(str(_ROOT / "uv.lock"), "/root/uv.lock", copy=True)
    .add_local_dir(
        str(_ROOT / "vmc"),
        "/root/vmc",
        copy=True,
        ignore=["experiments/old", "**/__pycache__", "**/*.pyc"],
    )
    .run_commands(
        "pip install uv",
        # Locked versions from uv.lock; --frozen fails rather than re-resolving.
        "cd /root && uv export --frozen --no-hashes --no-emit-project -o /tmp/requirements.txt",
        "uv pip install --system -r /tmp/requirements.txt",
        "cd /root && uv pip install --system --no-deps .",
        "uv pip install --system pyscf matplotlib",
    )
)

volume = modal.Volume.from_name("vmc-results", create_if_missing=True)
_REMOTE_VOLUME_DIR = "/root/vmc_results"


# ============================================================================
# Remote work
# ============================================================================

@app.function(image=image, cpu=N_CPUS, memory=MEMORY_MB, timeout=12 * 3600,
              volumes={_REMOTE_VOLUME_DIR: volume})
def run_reference():
    """Run the reference sweep, plot it, and commit results to the volume."""
    import sys
    sys.path.insert(0, "/root")

    # Symlink precomputation/results into the volume so writes persist and the
    # layout matches local (precomputation/reference/harmonic_3d/...).
    for name in ["precomputation", "results"]:
        src = Path("/root") / name
        dst = Path(_REMOTE_VOLUME_DIR) / name
        dst.mkdir(parents=True, exist_ok=True)
        if not src.exists():
            src.symlink_to(dst)

    from pyscf import lib
    lib.num_threads(N_CPUS)
    print(f"PySCF threads: {lib.num_threads()}")

    from vmc.pyscf_interface.run_convergence import (
        run_reference_set, plot_reference_convergence_compact_hf,
    )

    # Commit after every (N, D) energy so a later failure loses no finished work.
    def _commit_after_D(D):
        print(f"  committing volume after D={D}", flush=True)
        volume.commit()

    run_reference_set(items=REFERENCE_ITEMS, omega=OMEGA, k=K,
                      on_item_done=volume.commit, on_solve=_commit_after_D,
                      force_methods=FORCE_RECOMPUTE_METHODS)

    try:
        plot_reference_convergence_compact_hf(items=REFERENCE_ITEMS, omega=OMEGA, k=K)
        volume.commit()
    except Exception as e:
        # Energies are already committed; the plot can be regenerated locally.
        print(f"WARNING: plot step failed ({e}); cached data is safe.")

    try:
        from vmc.pyscf_interface.reference import hf_effective_radius

        radius = hf_effective_radius(N=2, D=10, omega=OMEGA, k=K)
        print(f"\nHF effective radius (N=2, D=10, omega={OMEGA:g}, k={K:g}): "
              f"<r^2> = {radius['r2_mean']:.6f} a.u.^2, "
              f"r_rms = {radius['r_rms']:.6f} a.u.")
        volume.commit()
    except Exception as e:
        print(f"WARNING: HF effective radius computation failed ({e}).")

    print("\nReference sweep complete.")


# ============================================================================
# Local entrypoint
# ============================================================================

@app.local_entrypoint()
def main():
    # Upload local reference caches so the remote reuses cached energies if the
    # volume has been cleared.
    ref_dir = _ROOT / "precomputation" / "reference"
    if UPLOAD_LOCAL_CACHE and ref_dir.exists():
        print("Uploading local reference caches to volume...")
        # Upload to "/" so the directory lands at /precomputation. Modal copies into
        # an existing remote directory, so targeting "/precomputation" would nest it.
        subprocess.run(
            ["uv", "run", "modal", "volume", "put", "--force", "vmc-results",
             str(_ROOT / "precomputation"), "/"],
            check=True,
        )

    run_reference.remote()

    if not DOWNLOAD_RESULTS:
        print("\nDOWNLOAD_RESULTS is off; leaving results on the volume.")
        return

    # Download /precomputation/reference for the vmc/experiments/ figure scripts.
    print("\nDownloading reference caches + plots to local precomputation/ ...")
    tmp = _ROOT / "tmp_modal_reference_download"
    tmp.mkdir(exist_ok=True)
    try:
        subprocess.run(
            ["uv", "run", "modal", "volume", "get", "vmc-results",
             "/precomputation/reference", str(tmp), "--force"],
            check=True,
        )
        src_root = tmp / "reference"
        dst_root = _ROOT / "precomputation" / "reference"
        n = 0
        for src in src_root.rglob("*"):
            if src.is_file():
                dst = dst_root / src.relative_to(src_root)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                n += 1
        print(f"Downloaded {n} file(s) -> {dst_root}")
    finally:
        shutil.rmtree(tmp)
        print("Removed temp directory.")


# ============================================================================
# Local plot regeneration (no Modal)
# ============================================================================

def regenerate_plots_local():
    """Regenerate the convergence plot from energies cached under precomputation/reference/."""
    from vmc.pyscf_interface.run_convergence import plot_reference_convergence_compact_hf
    plot_reference_convergence_compact_hf(items=REFERENCE_ITEMS, omega=OMEGA, k=K)


if __name__ == "__main__":
    regenerate_plots_local()
