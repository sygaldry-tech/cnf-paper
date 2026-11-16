"""CCSD(T) reference checks for the harmonic-trap system.

For N=2 the doubles span the full CI space and the triples correction vanishes,
so CCSD(T) must equal FCI. For N=4 it is not a bound but must be close to FCI.
The single-channel solver (same_spin_ccsdt_energy) and the PySCF UHF+UCCSD path
(_ccsdt_energy_pyscf) must agree.
"""

import numpy as np
import pytest

from vmc.pyscf_interface.ccsdt_same_spin import same_spin_ccsdt_energy
from vmc.pyscf_interface.reference import _ccsdt_energy_pyscf, _fci_energy


def _integrals(D):
    """Orthonormal dimensionless shell-D integrals (h1e, eri, norb)."""
    from pyscf import ao2mo

    from vmc.pyscf_interface.basis import (
        build_ho_mol, get_ao_integrals, orthonormalize,
    )
    S, h1e, eri = get_ao_integrals(build_ho_mol(D))
    X, norb = orthonormalize(S)
    return X.T @ h1e @ X, ao2mo.incore.full(eri, X), norb


@pytest.mark.parametrize("D", [2, 3])
def test_ccsdt_equals_fci_for_two_particles(D):
    h1e, eri, norb = _integrals(D)
    lam = 2.0  # k=2, omega=1
    e_custom = same_spin_ccsdt_energy(h1e, eri, norb, 2, lam)
    e_pyscf = _ccsdt_energy_pyscf(h1e, eri, norb, 2, lam)
    e_fci = _fci_energy(h1e, eri, norb, 2, lam)
    assert e_custom == pytest.approx(e_fci, abs=1e-5)
    assert e_pyscf == pytest.approx(e_fci, abs=1e-5)


@pytest.mark.parametrize("D", [3])
def test_custom_matches_pyscf(D):
    # N=4: the single-channel GCCSD(T) must reproduce the PySCF UHF+UCCSD path.
    h1e, eri, norb = _integrals(D)
    lam = 2.0
    e_custom = same_spin_ccsdt_energy(h1e, eri, norb, 4, lam)
    e_pyscf = _ccsdt_energy_pyscf(h1e, eri, norb, 4, lam)
    assert e_custom == pytest.approx(e_pyscf, abs=1e-7)


@pytest.mark.parametrize("D", [3])
def test_ccsdt_close_to_fci(D):
    # N=4: CCSD(T) is not a bound, but must lie within 5e-3 of FCI.
    h1e, eri, norb = _integrals(D)
    lam = 2.0
    e_custom = same_spin_ccsdt_energy(h1e, eri, norb, 4, lam)
    e_fci = _fci_energy(h1e, eri, norb, 4, lam)
    assert e_custom == pytest.approx(e_fci, abs=5e-3)
