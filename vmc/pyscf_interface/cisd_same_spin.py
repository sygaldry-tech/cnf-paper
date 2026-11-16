"""Single-channel (spinless-fermion / fully spin-polarized) CISD.

PySCF's UHF+UCISD path materializes the full [nmo]^4 MO integrals (and, at
nbeta=0, all-virtual beta blocks), so it runs out of memory at large norb (D=12
needs >600 GB). This solver keeps only the occupied-containing blocks plus one
4-fold-packed chemist vvvv.

The method is generalized (spin-orbital) CISD over one spin channel: the
sigma = (H - E_HF)|c> contraction and its diagonal follow pyscf.ci.gcisd except
for the vvvv ladder. Since the doubles are antisymmetric in (c,d),
    (1/2) sum_cd <ab||cd> c_ij^cd = sum_cd (ac|bd) c_ij^cd,
so the packed chemist vvvv (~72 GB at D=12), contracted by
ccsd._contract_vvvv_t2, replaces the antisymmetrized [nvir]^4.

For N=2 this equals FCI (singles+doubles span the full CI space), which is the
primary correctness check.
"""

import sys
import types

import numpy as np
from pyscf import ao2mo, lib
from pyscf.cc import ccsd


def _cisdvec_to_amplitudes(civec, nmo, nocc, copy=True):
    """Split a CISD coefficient vector into (c0, c1, c2); c2 is the full
    antisymmetric doubles tensor unpacked from its i<j, a<b storage."""
    nvir = nmo - nocc
    c0 = civec[0]
    cp = (lambda x: x.copy()) if copy else (lambda x: x)
    c1 = cp(civec[1:nocc * nvir + 1].reshape(nocc, nvir))
    c2 = ccsd._unpack_4fold(civec[nocc * nvir + 1:], nocc, nvir)
    return c0, c1, c2


def _amplitudes_to_cisdvec(c0, c1, c2):
    """Pack (c0, c1, c2) back into a flat vector, storing only the i<j, a<b
    doubles (the rest is fixed by antisymmetry)."""
    nocc, nvir = c1.shape
    ooidx = np.tril_indices(nocc, -1)
    vvidx = np.tril_indices(nvir, -1)
    c2tril = lib.take_2d(c2.reshape(nocc**2, nvir**2),
                         ooidx[0] * nocc + ooidx[1], vvidx[0] * nvir + vvidx[1])
    return np.hstack((c0, c1.ravel(), c2tril.ravel()))


def _contract(civec, eris, nocc, nmo):
    """sigma = (H - E_HF)|c> in the single-channel CISD space.

    Follows pyscf.ci.gcisd.contract except for the vvvv ladder term."""
    c0, c1, c2 = _cisdvec_to_amplitudes(civec, nmo, nocc, copy=False)

    fock = eris.fock
    foo = fock[:nocc, :nocc]
    fov = fock[:nocc, nocc:]
    fvo = fock[nocc:, :nocc]
    fvv = fock[nocc:, nocc:]

    t1 = lib.einsum('ie,ae->ia', c1, fvv)
    t1 -= lib.einsum('ma,mi->ia', c1, foo)
    t1 += lib.einsum('imae,me->ia', c2, fov)
    t1 += lib.einsum('nf,nafi->ia', c1, eris.ovvo)
    t1 -= 0.5 * lib.einsum('imef,maef->ia', c2, eris.ovvv)
    t1 -= 0.5 * lib.einsum('mnae,mnie->ia', c2, eris.ooov)

    tmp = lib.einsum('ijae,be->ijab', c2, fvv)
    t2 = tmp - tmp.transpose(0, 1, 3, 2)
    tmp = lib.einsum('imab,mj->ijab', c2, foo)
    t2 -= tmp - tmp.transpose(1, 0, 2, 3)
    t2 += 0.5 * lib.einsum('mnab,mnij->ijab', c2, eris.oooo)
    # Doubles ladder: (1/2) sum_cd <ab||cd> c_ij^cd = sum_cd (ac|bd) c_ij^cd,
    # contracted from the packed chemist vvvv (no antisymmetrized [nvir]^4).
    t2 += ccsd._contract_vvvv_t2(eris.ladder_ctx, None, eris.chem_vvvv, c2,
                                 None, 0)
    tmp = lib.einsum('imae,mbej->ijab', c2, eris.ovvo)
    tmp += np.einsum('ia,bj->ijab', c1, fvo)
    tmp = tmp - tmp.transpose(0, 1, 3, 2)
    t2 += tmp - tmp.transpose(1, 0, 2, 3)
    tmp = lib.einsum('ie,jeba->ijab', c1, np.asarray(eris.ovvv).conj())
    t2 += tmp - tmp.transpose(1, 0, 2, 3)
    tmp = lib.einsum('ma,ijmb->ijab', c1, np.asarray(eris.ooov).conj())
    t2 -= tmp - tmp.transpose(0, 1, 3, 2)

    eris_oovv = np.asarray(eris.oovv)
    t1 += fov.conj() * c0
    t2 += eris_oovv.conj() * c0
    t0 = np.einsum('ia,ia', fov, c1)
    t0 += np.einsum('ijab,ijab', eris_oovv, c2) * .25

    return _amplitudes_to_cisdvec(t0, t1, t2)


def _make_diagonal(eris, nocc, nmo):
    """Diagonal of H in the CISD space, for the Davidson preconditioner.

    Same quantity as pyscf.ci.gcisd.make_diagonal, with the vv diagonal read
    from the packed chemist vvvv and the doubles assembled by broadcasting."""
    nvir = nmo - nocc
    mo_energy = eris.fock.diagonal()
    jkdiag = np.zeros((nmo, nmo), dtype=mo_energy.dtype)
    jkdiag[:nocc, :nocc] = np.einsum('ijij->ij', eris.oooo)
    jkdiag[nocc:, nocc:] = _vv_jk_diagonal(eris.chem_vvvv, nvir)
    jkdiag[:nocc, nocc:] = np.einsum('ijij->ij', eris.ovov)
    ehf = mo_energy[:nocc].sum() - jkdiag[:nocc, :nocc].sum() * .5

    eo = mo_energy[:nocc]
    ev = mo_energy[nocc:]
    jk_oo = jkdiag[:nocc, :nocc]
    jk_ov = jkdiag[:nocc, nocc:]
    jk_vv = jkdiag[nocc:, nocc:]

    e1diag = ehf - eo[:, None] + ev[None, :] - jk_ov
    e2diag = (ehf
              - eo[:, None, None, None] - eo[None, :, None, None]
              + ev[None, None, :, None] + ev[None, None, None, :]
              + jk_oo[:, :, None, None] + jk_vv[None, None, :, :]
              - jk_ov[:, None, :, None] - jk_ov[None, :, :, None]
              - jk_ov[:, None, None, :] - jk_ov[None, :, None, :])
    return _amplitudes_to_cisdvec(ehf, e1diag, e2diag)


def _vv_jk_diagonal(chem_vvvv, nvir):
    """<ab||ab> = (aa|bb) - (ab|ab) for all a,b, extracted from the 4-fold-packed
    chemist vvvv (rows/cols index virtual pairs p>=q as p*(p+1)/2+q)."""
    a = np.arange(nvir)
    diag_pair = a * (a + 1) // 2 + a               # index of pair (a,a)
    coul = chem_vvvv[np.ix_(diag_pair, diag_pair)]  # (aa|bb)
    # (ab|ab): diagonal element at pair (max(a,b), min(a,b)).
    hi = np.maximum(a[:, None], a[None, :])
    lo = np.minimum(a[:, None], a[None, :])
    pair = hi * (hi + 1) // 2 + lo
    exch = chem_vvvv[pair, pair]                    # (ab|ab)
    return coul - exch


def _phys_antisym(eri_ao, mo_p, mo_q, mo_r, mo_s):
    """Antisymmetrized physicist block <pq||rs> = (pr|qs) - (ps|qr), built from
    two rectangular chemist transforms (never the full [nmo]^4)."""
    npd, nqd, nrd, nsd = (m.shape[1] for m in (mo_p, mo_q, mo_r, mo_s))
    g1 = ao2mo.general(eri_ao, (mo_p, mo_r, mo_q, mo_s), compact=False)
    g1 = g1.reshape(npd, nrd, nqd, nsd)            # (pr|qs)
    g2 = ao2mo.general(eri_ao, (mo_p, mo_s, mo_q, mo_r), compact=False)
    g2 = g2.reshape(npd, nsd, nqd, nrd)            # (ps|qr)
    return g1.transpose(0, 2, 1, 3) - g2.transpose(0, 2, 3, 1)


def same_spin_hf_scf(h1e, eri, norb, N, lam, max_memory_mb=4000, tag=""):
    """Converged fully spin-polarized UHF (nbeta=0) over the orthonormal integrals.

    `eri` is the 4-fold-packed bare Coulomb and is scaled by `lam` in place.
    get_jk contracts the packed _eri directly, so no [nmo]^4 transform is formed."""
    import numpy as _np
    from pyscf import gto, scf

    mol = gto.M(verbose=0)
    mol.nelectron = N
    mol.spin = N                       # fully polarized: nalpha=N, nbeta=0
    mol.incore_anyway = True
    mol.max_memory = max_memory_mb

    print(f"{tag} HF reference...", flush=True)
    eri *= lam                         # scale Coulomb in place (no full-size temp)
    mf = scf.UHF(mol)
    mf.max_memory = max_memory_mb
    mf.conv_tol = 1e-8
    mf.get_hcore = lambda *args: h1e
    mf.get_ovlp = lambda *args: _np.eye(norb)
    mf._eri = eri                      # 4-fold-packed, lam-scaled
    mf.energy_nuc = lambda *args: 0.0
    # The default minao guess is meaningless for this synthetic Hamiltonian;
    # start from the one-body (h1e) orbitals.
    mf.init_guess = '1e'
    mf.max_cycle = 200
    mf.kernel()
    if not mf.converged:
        # DIIS stalled; continue from its density with second-order (Newton) SCF.
        print(f"{tag} DIIS stalled; retrying with SOSCF...", flush=True)
        mf = mf.newton()
        mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"same-spin HF did not converge (N={N}, norb={norb})")
    return mf


def same_spin_hf_energy(h1e, eri, norb, N, lam, max_memory_mb=4000):
    """Dimensionless fully spin-polarized HF total energy for N spinless fermions
    in `norb` orthonormal orbitals. `eri` is the 4-fold-packed bare Coulomb,
    scaled by `lam` in place."""
    tag = f"[same-spin HF N={N} norb={norb}]"
    mf = same_spin_hf_scf(h1e, eri, norb, N, lam, max_memory_mb, tag)
    return float(mf.e_tot)


def same_spin_cisd_energy(h1e, eri, norb, N, lam, max_memory_mb=4000,
                          level_shift=0.2, max_space=40):
    """Dimensionless single-channel CISD total energy (E_HF + E_corr) for N
    spinless fermions in `norb` orthonormal orbitals. `eri` is the 4-fold-packed
    bare Coulomb; it is scaled by `lam` in place. For N=2 this equals FCI.

    `level_shift` regularizes the small denominators of the preconditioner and
    the initial guess (near-degenerate harmonic shells drive
    eps_a + eps_b - eps_i - eps_j toward zero). `max_space` is the Davidson
    subspace size; larger means fewer restarts, at ~0.15 GB per vector at
    D=12, N=20."""
    import numpy as _np

    nvir = norb - N
    tag = f"[same-spin CISD N={N} norb={norb} nvir={nvir}]"
    mf = same_spin_hf_scf(h1e, eri, norb, N, lam, max_memory_mb, tag)

    nocc = N
    mo = mf.mo_coeff[0]                 # alpha channel
    mo_energy = mf.mo_energy[0]
    orbo = mo[:, :nocc]
    orbv = mo[:, nocc:]

    # Build the occupied-containing blocks (including the ~13 GB ovvv) before the
    # ~72 GB chemist vvvv so their transients do not overlap it.
    print(f"{tag} building occupied MO integral blocks (ovvv ~{nocc * nvir**3 * 8 / 1e9:.0f} GB)...",
          flush=True)
    eris = types.SimpleNamespace()
    eris.fock = _np.diag(mo_energy)     # canonical HF: diagonal, f_ov = 0
    eris.oooo = _phys_antisym(eri, orbo, orbo, orbo, orbo)
    eris.ooov = _phys_antisym(eri, orbo, orbo, orbo, orbv)
    eris.oovv = _phys_antisym(eri, orbo, orbo, orbv, orbv)
    eris.ovov = _phys_antisym(eri, orbo, orbv, orbo, orbv)
    eris.ovvo = _phys_antisym(eri, orbo, orbv, orbv, orbo)
    eris.ovvv = _phys_antisym(eri, orbo, orbv, orbv, orbv)
    nvir_pair = nvir * (nvir + 1) // 2
    print(f"{tag} transforming chemist vvvv (~{nvir_pair**2 * 8 / 1e9:.0f} GB)...", flush=True)
    eris.chem_vvvv = ao2mo.full(eri, orbv)          # 4-fold-packed (ac|bd)
    eris.ladder_ctx = types.SimpleNamespace(
        max_memory=max_memory_mb, async_io=False, stdout=sys.stdout, verbose=0)

    # Davidson over the CISD space (mirrors pyscf.ci.cisd.kernel).
    print(f"{tag} Davidson solve...", flush=True)
    diag = _make_diagonal(eris, nocc, norb)
    ehf_shift = diag[0]
    diag = diag - ehf_shift

    eia = mo_energy[:nocc, None] - mo_energy[None, nocc:]
    eijab = lib.direct_sum('ia,jb->ijab', eia, eia)
    oovv = _np.asarray(eris.oovv)
    # Shift the MP2 guess denominators by the preconditioner's level_shift: on
    # near-degenerate shells eijab -> 0 and the bare guess has spurious large
    # amplitudes. eijab < 0, so subtracting level_shift moves it away from zero.
    ci1 = eris.fock[:nocc, nocc:] / (eia - level_shift)   # = 0 at HF (Brillouin)
    ci2 = oovv / (eijab - level_shift)
    emp2 = 0.25 * _np.einsum('ijab,ijab', ci2.conj(), oovv).real
    # Synthetic singles guess only when both MP2 and the singles are negligible.
    if abs(emp2) < 1e-3 and abs(ci1).sum() < 1e-3:
        ci1 = 1. / (eia - level_shift)
    ci0 = _amplitudes_to_cisdvec(1.0, ci1, ci2)

    def op(xs):
        return [_contract(x, eris, nocc, norb) for x in xs]

    def precond(x, e, *args):
        diagd = diag - e + level_shift
        diagd[abs(diagd) < 1e-8] = 1e-8
        return x / diagd

    # Davidson logs per-iteration residual and energy only at DEBUG level.
    from pyscf.lib import logger
    log = logger.Logger(sys.stdout, logger.DEBUG)
    conv, e_corr, _ = lib.davidson1(op, ci0, precond, tol=1e-8, max_cycle=200,
                                    max_space=max_space, nroots=1, verbose=log)
    e_corr = e_corr[0]
    if not conv[0]:
        raise RuntimeError(f"same-spin CISD Davidson did not converge "
                           f"(N={N}, norb={norb})")
    return float(mf.e_tot + e_corr)
