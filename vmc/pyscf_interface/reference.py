"""HF, FCI, CISD, and CCSD(T) reference energies for the harmonic-trap system.

Spinless fermions map to the fully spin-polarized sector nelec = (N, 0).
Physical energies use the exact scaling:
    E(omega, k) = omega * E_dimensionless(lambda),   lambda = k / sqrt(omega)
so integrals are built once for the dimensionless problem (omega = 1,
exponent 1/2) and the Coulomb ERIs are scaled by lambda at solve time.
"""

import os
import pickle
import re
from pathlib import Path

import numpy as np

from vmc.pyscf_interface.basis import (
    build_ao_integrals, num_orbitals, orthonormal_integrals,
    truncated_integrals,
)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_RESULT_CACHE_DIR = _PROJECT_ROOT / "precomputation" / "reference" / "harmonic_3d"

# Memory ceiling (MB) passed to PySCF solvers, from PYSCF_MAX_MEMORY. Large
# FCI/CISD solves fall back to slow out-of-core paths under the 4 GB default.
MAX_MEMORY_MB = int(os.environ.get("PYSCF_MAX_MEMORY", "4000"))

# VMC_CUSTOM_CISD=0 selects the PySCF UHF+UCISD path over cisd_same_spin, which
# fits large norb (e.g. D=12) where the PySCF path runs out of memory.
USE_CUSTOM_CISD = os.environ.get("VMC_CUSTOM_CISD", "1") == "1"

# VMC_CUSTOM_CCSDT=0 selects the PySCF UHF+UCCSD(T) path over ccsdt_same_spin,
# which fits large norb (e.g. D=10) where the PySCF path runs out of memory.
USE_CUSTOM_CCSDT = os.environ.get("VMC_CUSTOM_CCSDT", "1") == "1"

# Plot labels. CCSD(T) is not a variational upper bound and is plotted dashed.
_METHOD_LABELS = {"hf": "HF", "fci": "FCI", "cisd": "CISD", "ccsdt": "CCSD(T)"}
_NON_VARIATIONAL = {"ccsdt"}


def method_label(method: str) -> str:
    return _METHOD_LABELS.get(method, method.upper())


def is_variational(method: str) -> bool:
    return method not in _NON_VARIATIONAL


def system_tag(N: int, omega: float, k: float, dim: int = 3) -> str:
    return f"harmonic_n{N}_d{dim}_omega{omega:g}_k{k:g}"


def non_interacting_energy(N: int) -> float:
    """Dimensionless ground energy of N spinless fermions in the 3D HO at k=0.

    Fills the N lowest orbitals; shell s has energy s + 3/2 and degeneracy
    (s+1)(s+2)/2.
    """
    energies = []
    s = 0
    while len(energies) < N:
        energies += [s + 1.5] * ((s + 1) * (s + 2) // 2)
        s += 1
    return float(sum(sorted(energies)[:N]))


def _fci_energy(h1e, eri, norb, N, lam) -> float:
    """Dimensionless FCI energy from orthonormal integrals, with no HF step.

    Uses pyscf.fci.direct_spin1 in the sector nelec = (N, 0), with the bare
    Coulomb scaled by lam. The near-degenerate harmonic spectrum makes Davidson
    slow; a larger pspace (the exactly diagonalized preconditioner block) speeds
    convergence.
    """
    from pyscf import fci
    cisolver = fci.direct_spin1.FCISolver()
    cisolver.max_memory = MAX_MEMORY_MB
    cisolver.conv_tol = 1e-10
    cisolver.pspace_size = 2000
    e, _ = cisolver.kernel(h1e, lam * eri, norb, (N, 0), ecore=0.0)
    return float(e)


def _cisd_energy(h1e, eri, norb, N, lam) -> float:
    """Dimensionless CISD energy in the fully spin-polarized sector, via
    cisd_same_spin or the PySCF UCISD path per USE_CUSTOM_CISD. Equals FCI for
    N=2."""
    if USE_CUSTOM_CISD:
        from vmc.pyscf_interface.cisd_same_spin import same_spin_cisd_energy
        return same_spin_cisd_energy(h1e, eri, norb, N, lam,
                                     max_memory_mb=MAX_MEMORY_MB,
                                     level_shift=2.0, max_space=120)
    return _cisd_energy_pyscf(h1e, eri, norb, N, lam)


def _cisd_energy_pyscf(h1e, eri, norb, N, lam) -> float:
    """Dimensionless CISD energy: custom-Hamiltonian UHF over the orthonormal
    integrals, then UCISD. Materializes the full [nmo]^4 MO integrals, so it
    runs out of memory at large norb."""
    import numpy as _np
    from pyscf import ao2mo, ci, gto, scf

    mol = gto.M(verbose=0)
    mol.nelectron = N
    mol.spin = N            # fully polarized: nalpha=N, nbeta=0
    mol.incore_anyway = True
    mol.max_memory = MAX_MEMORY_MB

    mf = scf.UHF(mol)
    mf.max_memory = MAX_MEMORY_MB
    mf.conv_tol = 1e-8
    mf.get_hcore = lambda *args: h1e
    mf.get_ovlp = lambda *args: _np.eye(norb)
    mf._eri = ao2mo.restore(8, lam * eri, norb)
    mf.energy_nuc = lambda *args: 0.0
    mf.kernel()

    mycisd = ci.UCISD(mf)
    mycisd.max_memory = MAX_MEMORY_MB
    mycisd.conv_tol = 1e-8
    mycisd.kernel()
    return float(mycisd.e_tot)


def _ccsdt_energy(h1e, eri, norb, N, lam) -> float:
    """Dimensionless CCSD(T) energy in the fully spin-polarized sector, via
    ccsdt_same_spin or the PySCF UCCSD path per USE_CUSTOM_CCSDT. Not an upper
    bound. Equals FCI for N=2."""
    if USE_CUSTOM_CCSDT:
        from vmc.pyscf_interface.ccsdt_same_spin import same_spin_ccsdt_energy
        return same_spin_ccsdt_energy(h1e, eri, norb, N, lam,
                                      max_memory_mb=MAX_MEMORY_MB)
    return _ccsdt_energy_pyscf(h1e, eri, norb, N, lam)


def _ccsdt_energy_pyscf(h1e, eri, norb, N, lam) -> float:
    """Dimensionless CCSD(T) energy via a custom-Hamiltonian UHF (nbeta=0) + UCCSD
    + perturbative-triples correction. Materializes the full MO integrals (and
    all-virtual beta blocks), so it is for cross-checks at small D only."""
    import numpy as _np
    from pyscf import ao2mo, cc, gto, scf

    from vmc.pyscf_interface.ccsdt_same_spin import ccsd_energy_is_stable

    mol = gto.M(verbose=0)
    mol.nelectron = N
    mol.spin = N            # fully polarized: nalpha=N, nbeta=0
    mol.incore_anyway = True
    mol.max_memory = MAX_MEMORY_MB

    mf = scf.UHF(mol)
    mf.max_memory = MAX_MEMORY_MB
    mf.conv_tol = 1e-8
    mf.get_hcore = lambda *args: h1e
    mf.get_ovlp = lambda *args: _np.eye(norb)
    mf._eri = ao2mo.restore(8, lam * eri, norb)
    mf.energy_nuc = lambda *args: 0.0
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"UHF did not converge (N={N}, norb={norb}); "
                           "CCSD(T) would be built on unconverged orbitals")

    mycc = cc.UCCSD(mf)
    mycc.max_memory = MAX_MEMORY_MB
    mycc.conv_tol = 1e-8
    mycc.kernel()
    if not mycc.converged and not ccsd_energy_is_stable(mycc, mycc.ao2mo()):
        raise RuntimeError(f"CCSD energy not stable (N={N}, norb={norb})")
    et = mycc.ccsd_t()
    return float(mf.e_tot + mycc.e_corr + et)


def _hf_energy(h1e, eri, norb, N, lam) -> float:
    """Dimensionless Hartree-Fock energy in the fully spin-polarized sector: the
    UHF reference the custom CISD solver builds on."""
    from vmc.pyscf_interface.cisd_same_spin import same_spin_hf_energy
    return same_spin_hf_energy(h1e, eri, norb, N, lam, max_memory_mb=MAX_MEMORY_MB)


_ENERGY_SOLVERS = {"hf": _hf_energy, "fci": _fci_energy, "cisd": _cisd_energy,
                   "ccsdt": _ccsdt_energy}


def hf_effective_radius(N: int, D: int, omega: float = 1.0, k: float = 2.0) -> dict:
    """RMS single-particle radius sqrt(<r^2>) of the same-spin HF wavefunction.

    <r^2> is averaged over the N occupied orbitals and converted to physical
    units as <r^2>_dimensionless / omega.
    """
    from vmc.pyscf_interface.basis import orthonormal_r2
    from vmc.pyscf_interface.cisd_same_spin import same_spin_hf_scf

    lam = k / np.sqrt(omega)
    h1e, eri, norb = orthonormal_integrals(D)
    if norb < N:
        raise ValueError(f"basis has norb={norb} < N={N}; increase D")
    r2_mo = orthonormal_r2(D)

    mf = same_spin_hf_scf(h1e, eri.copy(), norb, N, lam,
                           max_memory_mb=MAX_MEMORY_MB, tag=f"[HF radius N={N}]")
    mo_a = mf.mo_coeff[0]
    occ = mf.mo_occ[0] > 0
    mo_occ = mo_a[:, occ]
    if mo_occ.shape[1] != N:
        raise RuntimeError(
            f"expected {N} occupied same-spin orbitals, got {mo_occ.shape[1]}"
        )

    r2_mean_dimensionless = float(np.trace(mo_occ.T @ r2_mo @ mo_occ)) / N
    r2_mean = r2_mean_dimensionless / omega
    return {
        "N": N, "D": D, "omega": omega, "k": k, "norb": norb,
        "r2_mean": r2_mean, "r_rms": float(np.sqrt(r2_mean)),
    }


def run_fci(N: int, D: int, omega: float = 1.0, k: float = 2.0) -> dict:
    """FCI total energy for N spinless fermions in a harmonic trap at one D.

    Builds the shell-D integrals directly; convergence() instead slices every D
    from one AO build.
    """
    lam = k / np.sqrt(omega)
    h1e, eri, norb = orthonormal_integrals(D)
    if norb < N:
        raise ValueError(f"basis has norb={norb} < N={N}; increase D")
    e = _fci_energy(h1e, eri, norb, N, lam)
    return {"energy": float(omega * e), "energy_dimensionless": e,
            "norb": norb, "D": D, "N": N, "omega": omega, "k": k, "lam": lam}


def run_cisd(N: int, D: int, omega: float = 1.0, k: float = 2.0) -> dict:
    """CISD total energy for N spinless fermions in a harmonic trap (single D)."""
    return run_method("cisd", N, D, omega=omega, k=k)


def run_method(method: str, N: int, D: int, omega: float = 1.0,
               k: float = 2.0) -> dict:
    """Total energy for one (method, N, D), building the shell-D integrals
    directly. `method` is a key of _ENERGY_SOLVERS."""
    if method not in _ENERGY_SOLVERS:
        raise ValueError(f"unknown method {method!r}; "
                         f"choose from {sorted(_ENERGY_SOLVERS)}")
    lam = k / np.sqrt(omega)
    h1e, eri, norb = orthonormal_integrals(D)
    if norb < N:
        raise ValueError(f"basis has norb={norb} < N={N}; increase D")
    e = _ENERGY_SOLVERS[method](h1e, eri, norb, N, lam)
    return {"energy": float(omega * e), "energy_dimensionless": e,
            "norb": norb, "D": D, "N": N, "omega": omega, "k": k, "lam": lam}


def _atomic_pickle(path: Path, obj):
    """Write a pickle via a temp file and os.replace, so an interrupted run
    cannot truncate an existing cached result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def convergence(N: int, D_values, method: str = "fci",
                omega: float = 1.0, k: float = 2.0, cache: bool = True,
                source_D: int = None, on_solve=None, force: bool = False) -> dict:
    """Energies of `method` across shell cutoffs D_values; returns the
    convergence record.

    AO integrals are built once at source_D (default max(D_values)) and every D
    is sliced from them with truncated_integrals. D values with
    num_orbitals(D) < N are skipped. Results are cached per system under
    {tag}_{method}_D{D_max}.pkl, and per-D energies from any existing cache file
    for the same (system, method) are reused. `force` recomputes every D.
    `on_solve(D)` is called after each D is solved.
    """
    if method not in _ENERGY_SOLVERS:
        raise ValueError(f"unknown method {method!r}; "
                         f"choose from {sorted(_ENERGY_SOLVERS)}")
    D_values = sorted(D_values)
    D_max = D_values[-1]
    ao_D = source_D if source_D is not None else D_max
    tag = system_tag(N, omega, k)
    path = _RESULT_CACHE_DIR / tag / f"{tag}_{method}_D{D_max}.pkl"

    valid_D = [d for d in D_values if num_orbitals(d) >= N]

    # A D's energy does not depend on the D_max it was sliced from, so per-D
    # records from every cache file for this (system, method) are reused. Files
    # are read in ascending D_max so the largest file wins on overlap.
    known = {}
    tag_dir = _RESULT_CACHE_DIR / tag
    if cache and not force and tag_dir.exists():
        def _dmax(p):
            m = re.search(rf"_{method}_D(\d+)\.pkl$", p.name)
            return int(m.group(1)) if m else -1
        for p in sorted(tag_dir.glob(f"{tag}_{method}_D*.pkl"), key=_dmax):
            with open(p, "rb") as f:
                c = pickle.load(f)
            for d, norb, e in zip(c["D"], c["norb"], c["energy"]):
                known[d] = {"D": d, "norb": norb, "energy": e}

    # Smallest D first, so cheap cases are cached before the expensive ones.
    to_compute = sorted(d for d in valid_D if d not in known)

    if to_compute:
        import time

        from tqdm import tqdm

        lam = k / np.sqrt(omega)
        solve = _ENERGY_SOLVERS[method]

        print(f"Building AO integrals at D={ao_D} (int2e)...", flush=True)
        t0 = time.perf_counter()
        S_full, h1e_full, eri_full = build_ao_integrals(ao_D)
        print(f"  AO integrals ready in {time.perf_counter() - t0:.0f} s", flush=True)

        for D in tqdm(to_compute, desc=f"{method.upper()} N={N} k={k:g}", unit="D"):
            print(f"D={D}: transforming integrals to orthonormal basis (ao2mo)...", flush=True)
            t0 = time.perf_counter()
            h1e, eri, norb = truncated_integrals(D, S_full, h1e_full, eri_full)
            print(f"D={D}: transform done in {time.perf_counter() - t0:.0f} s (norb={norb})", flush=True)
            e = solve(h1e, eri, norb, N, lam)
            known[D] = {"D": D, "norb": norb, "energy": float(omega * e)}
            # Persist after every D so a later failure keeps earlier results.
            if cache:
                _atomic_pickle(path, _assemble(known, valid_D, N, omega, k, method))
            if on_solve is not None:
                on_solve(D)
    else:
        print(f"{method.upper()} N={N}: all requested D cached; skipping recompute.", flush=True)

    result = _assemble(known, valid_D, N, omega, k, method)
    # Everything came from other D_max files: write this D_max's file too.
    if cache and not to_compute and not path.exists():
        _atomic_pickle(path, result)
    return result


def _assemble(known, valid_D, N, omega, k, method):
    records = sorted((known[d] for d in valid_D if d in known), key=lambda r: r["D"])
    return {
        "N": N, "omega": omega, "k": k, "method": method,
        "D": [r["D"] for r in records],
        "norb": [r["norb"] for r in records],
        "energy": [r["energy"] for r in records],
        "exact": two_particle_exact(omega=omega, k=k) if N == 2 else None,
    }


def fci_convergence(N: int, D_values, omega: float = 1.0, k: float = 2.0,
                    cache: bool = True) -> dict:
    """FCI convergence sweep (thin wrapper over convergence(method='fci'))."""
    return convergence(N, D_values, method="fci", omega=omega, k=k, cache=cache)


def load_reference_energy(N: int, omega: float, k: float, method: str,
                          dim: int = 3):
    """Load a cached reference energy for a system, at the largest available D.

    Scans precomputation/reference/harmonic_3d/{system_tag}/ for
    {tag}_{method}_D*.pkl, picks the largest-D_max file, and returns the
    energy at its largest D. Returns None if no such cache exists.

    Returns:
        dict {energy, D, method} or None.
    """
    tag = system_tag(N, omega, k, dim)
    d = _RESULT_CACHE_DIR / tag
    if not d.exists():
        return None
    pkls = list(d.glob(f"{tag}_{method}_D*.pkl"))
    if not pkls:
        return None

    def _d_max(p):
        m = re.search(r"_D(\d+)\.pkl$", p.name)
        return int(m.group(1)) if m else -1

    best = max(pkls, key=_d_max)
    with open(best, "rb") as f:
        result = pickle.load(f)
    if not result["D"]:
        return None
    return {"energy": result["energy"][-1], "D": result["D"][-1], "method": method}


def load_reference_curve(N: int, omega: float, k: float, method: str,
                         dim: int = 3):
    """Load the full (D, energy) series from the largest-D_max cache file.

    Same lookup as load_reference_energy, but returns every D.

    Returns:
        dict {"D": [...], "energy": [...]} (ascending in D) or None.
    """
    tag = system_tag(N, omega, k, dim)
    d = _RESULT_CACHE_DIR / tag
    if not d.exists():
        return None
    pkls = list(d.glob(f"{tag}_{method}_D*.pkl"))
    if not pkls:
        return None

    def _d_max(p):
        m = re.search(r"_D(\d+)\.pkl$", p.name)
        return int(m.group(1)) if m else -1

    best = max(pkls, key=_d_max)
    with open(best, "rb") as f:
        result = pickle.load(f)
    if not result["D"]:
        return None
    return {"D": list(result["D"]), "energy": list(result["energy"])}


def two_particle_exact(omega: float = 1.0, k: float = 2.0,
                       r_max: float = 12.0, n_grid: int = 40000) -> float:
    """Numerically exact ground energy of two spinless fermions in a 3D harmonic
    trap with Coulomb repulsion, by center-of-mass separation.

    The CM coordinate is a 3D HO (energy 3/2 * omega). The relative coordinate
    r = (r1 - r2)/sqrt(2) sees 1/2 omega^2 r^2 + k/(sqrt(2) r). Antisymmetry
    forces odd relative parity, so the lowest relative state has l = 1. The
    radial equation for u(r) = r R(r) is solved by finite differences on a
    uniform grid with u(0) = 0. The default grid is converged to ~1e-8; at
    omega = 1, k = 2 it reproduces the analytic E = 5.
    """
    from scipy.linalg import eigh_tridiagonal

    l = 1
    r = np.linspace(r_max / n_grid, r_max, n_grid)
    dr = r[1] - r[0]
    v_eff = 0.5 * omega**2 * r**2 + k / (np.sqrt(2.0) * r) + l * (l + 1) / (2.0 * r**2)
    diag = 1.0 / dr**2 + v_eff
    off = -0.5 / dr**2 * np.ones(n_grid - 1)
    e_rel = eigh_tridiagonal(diag, off, select="i", select_range=(0, 0))[0][0]
    return float(1.5 * omega + e_rel)
