"""Tests for the single-channel CISD solver in cisd_same_spin.

For N=2 it must equal FCI; for N>2 it must match the PySCF UCISD path and lie
above FCI. `same_spin_cisd_energy` scales the ERI in place, so every call gets
fresh or copied integrals.
"""

import numpy as np
import pytest

from vmc.pyscf_interface.basis import orthonormal_integrals
from vmc.pyscf_interface.reference import _cisd_energy_pyscf, run_fci
from vmc.pyscf_interface.cisd_same_spin import same_spin_cisd_energy

OMEGA, K = 1.0, 2.0


def _custom_cisd(N, D):
    lam = K / np.sqrt(OMEGA)
    h1e, eri, norb = orthonormal_integrals(D)
    e = same_spin_cisd_energy(h1e, eri, norb, N, lam)
    return OMEGA * e


@pytest.mark.parametrize("D", [2, 3, 4])
def test_custom_cisd_equals_fci_for_two_particles(D):
    e_cisd = _custom_cisd(2, D)
    e_fci = run_fci(2, D, omega=OMEGA, k=K)["energy"]
    assert e_cisd == pytest.approx(e_fci, abs=1e-5)


@pytest.mark.parametrize("N,D", [(3, 3), (3, 4), (4, 3), (4, 4), (4, 6)])
def test_custom_cisd_matches_pyscf_ucisd(N, D):
    # D=6 (norb=84, nvir=80) exercises block iteration in the packed-vvvv
    # ladder, which the small-D cases (nvir < 35) barely reach.
    lam = K / np.sqrt(OMEGA)
    h1e, eri, norb = orthonormal_integrals(D)
    e_custom = OMEGA * same_spin_cisd_energy(h1e, eri.copy(), norb, N, lam)
    e_pyscf = OMEGA * _cisd_energy_pyscf(h1e, eri.copy(), norb, N, lam)
    assert e_custom == pytest.approx(e_pyscf, abs=1e-6)


@pytest.mark.parametrize("N,D", [(3, 3), (3, 4), (4, 3), (4, 4)])
def test_custom_cisd_variational_above_fci(N, D):
    e_cisd = _custom_cisd(N, D)
    e_fci = run_fci(N, D, omega=OMEGA, k=K)["energy"]
    assert e_cisd >= e_fci - 1e-5
