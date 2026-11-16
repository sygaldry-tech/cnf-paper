"""Single-center Gaussian harmonic-oscillator basis and its integrals.

Integrals are for the dimensionless problem (omega = 1, Gaussian exponent
alpha = 1/2); a physical (omega, k) energy is omega * E(lambda) with Coulomb
coupling lambda = k / sqrt(omega).

All Cartesian Gaussians with exponent 1/2 and total degree 0..D span the HO
shells 0..D exactly. The basis must be Cartesian, not spherical: a Cartesian
shell of degree d decomposes into spherical l = d, d-2, d-4, ..., and the
lower-l trace pieces (e.g. xx+yy+zz = r^2) supply the higher radial HO
functions (n >= 1). Diagonalizing h = -1/2 grad^2 + 1/2 r^2 in this basis
reproduces the HO spectrum N_shell + 3/2.
"""

import numpy as np


def num_orbitals(D: int) -> int:
    """Number of Cartesian Gaussians through degree D:
    sum_{d=0}^{D} (d+1)(d+2)/2 = (D+1)(D+2)(D+3)/6.

    Equals the number of 3D HO states through shell D, so the basis spans HO
    shells 0..D exactly.
    """
    return (D + 1) * (D + 2) * (D + 3) // 6


def build_ho_mol(D: int, alpha: float = 0.5):
    """PySCF Mole with one primitive Cartesian Gaussian shell per degree l = 0..D.

    All shells share exponent alpha and sit at the origin. cart=True is required
    (see module docstring). The atom only places the center: nuclear charge and
    electron count never enter the extracted integrals.
    """
    from pyscf import gto

    basis = [[l, [alpha, 1.0]] for l in range(D + 1)]
    mol = gto.M(
        atom="He 0 0 0",   # placeholder center; nuclear data is never used
        basis={"He": basis},
        spin=0,
        charge=0,
        unit="bohr",
        cart=True,         # Cartesian: trace parts supply the higher radial functions
        verbose=0,
    )
    return mol


def get_ao_integrals(mol):
    """AO-basis integrals for the dimensionless problem.

    Returns:
        S:   overlap                      <p|q>
        h1e: one-body core T + 1/2 R2 = -1/2 grad^2 + 1/2 r^2
        eri: bare Coulomb ERIs (chemist's (pq|rs)), 8-fold packed (aosym='s8')
    """
    S = mol.intor("int1e_ovlp")
    T = mol.intor("int1e_kin")     # -1/2 grad^2
    R2 = mol.intor("int1e_r2")     # <p| r^2 |q>
    h1e = T + 0.5 * R2
    eri = mol.intor("int2e", aosym="s8")   # bare 1/r_12, 8-fold packed
    return S, h1e, eri


def build_ao_integrals(D: int, alpha: float = 0.5):
    """AO-basis integrals at shell cutoff D, independent of N, k, and omega.

    Not cached. To cover several D, build once at the largest D and slice with
    truncated_integrals.

    Returns (S, h1e, eri) with eri 8-fold packed.
    """
    mol = build_ho_mol(D, alpha)
    return get_ao_integrals(mol)


def orthonormalize(S: np.ndarray, thresh: float = 1e-8):
    """Canonical orthonormalization X = U s^(-1/2), so that X^T S X = I.

    Eigenvectors of S with eigenvalue <= thresh (near-linear dependence) are
    dropped.

    Returns (X, kept) where X has shape (M, kept).
    """
    w, U = np.linalg.eigh(S)
    keep = w > thresh
    X = U[:, keep] / np.sqrt(w[keep])
    return X, int(keep.sum())


def orthonormal_r2(D: int, alpha: float = 0.5):
    """<p| r^2 |q> in the orthonormal basis of orthonormal_integrals(D).

    Both build X from eigh of the same S, so the bases match.
    """
    S, _, _ = build_ao_integrals(D, alpha)
    mol = build_ho_mol(D, alpha)
    R2 = mol.intor("int1e_r2")
    X, _ = orthonormalize(S)
    return X.T @ R2 @ X


def one_body_spectrum(D: int, alpha: float = 0.5):
    """Dimensionless one-body eigenvalues in the shell-D basis, and the basis size.

    These should be the HO spectrum N_shell + 3/2 for N_shell = 0..D, with
    degeneracy (N_shell+1)(N_shell+2)/2.
    """
    mol = build_ho_mol(D, alpha)
    S = mol.intor("int1e_ovlp")
    h1e = mol.intor("int1e_kin") + 0.5 * mol.intor("int1e_r2")
    X, kept = orthonormalize(S)
    h_o = X.T @ h1e @ X
    evals = np.linalg.eigvalsh(h_o)
    return np.sort(evals), kept


def orthonormal_integrals(D: int, alpha: float = 0.5):
    """Dimensionless integrals in the orthonormal basis at shell cutoff D.

    Not cached. To sweep several D, call build_ao_integrals once at the largest
    D and slice with truncated_integrals, so int2e is computed only once.

    Returns:
        h1e_o: (norb, norb) one-body in orthonormal basis
        eri_o: bare Coulomb in orthonormal basis, 4-fold packed (ao2mo convention)
        norb:  number of retained orbitals
    """
    from pyscf import ao2mo

    S, h1e, eri = build_ao_integrals(D, alpha)
    X, norb = orthonormalize(S)
    h1e_o = X.T @ h1e @ X
    eri_o = ao2mo.incore.full(eri, X)   # s8 AO -> s4 MO in the orthonormal basis
    return h1e_o, eri_o, norb


def truncated_integrals(D: int, S_full, h1e_full, eri_full):
    """Orthonormal integrals at cutoff D, sliced from an AO set built at D_max >= D.

    The AOs are shell-ordered, so the first num_orbitals(D) of them are the
    shell-<=D basis. Slicing S and h1e and projecting the ERIs onto that block
    gives the same integrals as orthonormal_integrals(D), up to rounding.
    eri_full is 8-fold packed (aosym='s8').

    Returns (h1e_o, eri_o, norb) in the D-truncated orthonormal basis.
    """
    from pyscf import ao2mo

    m = num_orbitals(D)
    M_full = S_full.shape[0]
    X, norb = orthonormalize(S_full[:m, :m])   # (m, norb)
    # Zero-pad X to the full AO dimension so ao2mo projects onto the first m AOs.
    X_pad = np.zeros((M_full, norb))
    X_pad[:m, :] = X
    h1e_o = X.T @ h1e_full[:m, :m] @ X
    eri_o = ao2mo.incore.full(eri_full, X_pad)
    return h1e_o, eri_o, norb
