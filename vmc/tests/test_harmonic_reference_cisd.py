"""CISD reference checks for the harmonic-trap system, through run_cisd.

For N=2 singles + doubles is the full CI space, so CISD must equal FCI. For
N>2 CISD is a variational upper bound, so it must sit above FCI in the same
basis.
"""

import numpy as np
import pytest

from vmc.pyscf_interface.reference import run_cisd, run_fci


@pytest.mark.parametrize("D", [2, 3, 4])
def test_cisd_equals_fci_for_two_particles(D):
    e_cisd = run_cisd(2, D, omega=1.0, k=2.0)["energy"]
    e_fci = run_fci(2, D, omega=1.0, k=2.0)["energy"]
    # Tolerance allows for iterative-solver convergence error.
    assert e_cisd == pytest.approx(e_fci, abs=1e-5)


@pytest.mark.parametrize("D", [3, 4])
def test_cisd_variational_above_fci(D):
    # N=4: CISD is a truncated CI, so it bounds FCI from above in the same basis.
    e_cisd = run_cisd(4, D, omega=1.0, k=2.0)["energy"]
    e_fci = run_fci(4, D, omega=1.0, k=2.0)["energy"]
    assert e_cisd >= e_fci - 1e-5
