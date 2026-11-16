"""Single-channel (spinless-fermion / fully spin-polarized) CCSD(T).

PySCF's UHF+UCCSD path materializes the full [nmo]^4 MO integrals and, at
nbeta=0, all-virtual beta blocks, so it runs out of memory at large norb. For a
fully polarized system the same-spin antisymmetrized MO integrals are the
spin-orbital <pq||rs>, so this module drives pyscf.cc.gccsd (and its (T)
correction) directly over `norb` spin-orbitals, with no spin doubling. Integral
blocks come from cisd_same_spin._phys_antisym.

For N=2 CCSD(T) equals FCI (the triples correction vanishes), which is the
primary correctness check.

gccsd needs the full antisymmetrized [nvir]^4 (for its Wvvvv intermediate), so
peak memory scales as nvir^4: D=10 fits, D=12 does not.
"""

import numpy as np
from pyscf import gto, lib, scf
from pyscf.cc import gccsd

from vmc.pyscf_interface.cisd_same_spin import _phys_antisym


def ccsd_energy_is_stable(mycc, eris, tol=1e-5, nsteps=5):
    """Whether the CCSD correlation energy varies by less than tol over nsteps more
    amplitude updates.

    On near-degenerate harmonic shells the amplitudes can oscillate in an
    energy-invariant direction, leaving `mycc.converged` False while the energy
    is stable."""
    t1, t2 = mycc.t1, mycc.t2
    energies = [mycc.e_corr]
    for _ in range(nsteps):
        t1, t2 = mycc.update_amps(t1, t2, eris)
        energies.append(mycc.energy(t1, t2, eris))
    return float(np.ptp(energies)) < tol


def same_spin_ccsdt_energy(h1e, eri, norb, N, lam, max_memory_mb=4000,
                           level_shift=2.0):
    """Dimensionless CCSD(T) total energy (E_HF + E_corr + E_(T)) for N spinless
    fermions in `norb` orthonormal orbitals.

    `eri` is the 4-fold-packed bare Coulomb; it is scaled by `lam` into a copy.
    `level_shift` is added to the virtual orbital energies in the amplitude
    updates: near-degenerate harmonic shells drive eps_a - eps_i toward zero, and
    without the shift the CCSD iteration oscillates."""
    nvir = norb - N
    tag = f"[same-spin CCSD(T) N={N} norb={norb} nvir={nvir}]"

    # Same-spin HF reference (nbeta=0). get_jk contracts the packed _eri, so no
    # [nmo]^4 transform is needed.
    mol = gto.M(verbose=0)
    mol.nelectron = N
    mol.spin = N                        # fully polarized: nalpha=N, nbeta=0
    mol.incore_anyway = True
    mol.max_memory = max_memory_mb
    eri = eri * lam                     # scale Coulomb (copy; leave caller's eri)
    print(f"{tag} HF reference...", flush=True)
    mf = scf.UHF(mol)
    mf.max_memory = max_memory_mb
    mf.conv_tol = 1e-8
    mf.get_hcore = lambda *args: h1e
    mf.get_ovlp = lambda *args: np.eye(norb)
    mf._eri = eri                       # 4-fold packed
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
        raise RuntimeError(f"same-spin HF did not converge (N={N}, norb={norb}); "
                           "CCSD(T) would be built on unconverged orbitals")

    mo = mf.mo_coeff[0]                  # alpha channel
    mo_energy = mf.mo_energy[0]
    orbo = mo[:, :N]
    orbv = mo[:, N:]

    # GCCSD over the single spin channel: norb spin-orbitals, N occupied. Tagging
    # orbspin (all one spin) makes gccsd skip its GHF orbital-spin guess.
    mycc = gccsd.GCCSD(mf)
    mycc.mo_coeff = lib.tag_array(mo, orbspin=np.zeros(norb, dtype=int))
    mycc.mo_occ = np.zeros(norb)
    mycc.mo_occ[:N] = 1
    mycc.max_memory = max_memory_mb
    mycc.conv_tol = 1e-8
    mycc.level_shift = level_shift      # regularize near-degenerate denominators
    mycc.max_cycle = 200
    mycc.diis_space = 12

    # Spin-orbital integral blocks (antisymmetrized physicist <pq||rs>).
    # Canonical HF: fock is diagonal (= mo_energy), f_ov = 0.
    print(f"{tag} building integral blocks (vvvv ~{nvir**4 * 8 / 1e9:.0f} GB)...",
          flush=True)
    eris = gccsd._PhysicistsERIs()
    eris.mo_coeff = mycc.mo_coeff
    eris.nocc = N
    eris.fock = np.diag(mo_energy)
    eris.mo_energy = mo_energy
    eris.oooo = _phys_antisym(eri, orbo, orbo, orbo, orbo)
    eris.ooov = _phys_antisym(eri, orbo, orbo, orbo, orbv)
    eris.oovv = _phys_antisym(eri, orbo, orbo, orbv, orbv)
    eris.ovov = _phys_antisym(eri, orbo, orbv, orbo, orbv)
    eris.ovvo = _phys_antisym(eri, orbo, orbv, orbv, orbo)
    eris.ovvv = _phys_antisym(eri, orbo, orbv, orbv, orbv)
    eris.vvvv = _phys_antisym(eri, orbv, orbv, orbv, orbv)

    # Level-shifted MP2 initial guess. gccsd.init_amps divides by the unshifted
    # eia/eijab, which approach zero on near-degenerate shells and give spurious
    # large amplitudes; use the same shift as update_amps instead.
    mo_e_o = mo_energy[:N]
    mo_e_v = mo_energy[N:] + level_shift
    eia = mo_e_o[:, None] - mo_e_v[None, :]
    eijab = lib.direct_sum('ia,jb->ijab', eia, eia)
    t1_guess = eris.fock[:N, N:] / eia                  # = 0 at HF (Brillouin)
    t2_guess = np.asarray(eris.oovv).conj() / eijab

    print(f"{tag} CCSD...", flush=True)
    mycc.ccsd(t1=t1_guess, t2=t2_guess, eris=eris)
    if not mycc.converged and not ccsd_energy_is_stable(mycc, eris):
        raise RuntimeError(f"same-spin CCSD energy not stable (N={N}, norb={norb})")
    print(f"{tag} (T) correction...", flush=True)
    et = mycc.ccsd_t(eris=eris)
    return float(mf.e_tot + mycc.e_corr + et)
