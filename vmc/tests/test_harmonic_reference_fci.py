"""FCI reference checks for the harmonic-trap system: the analytic k=0 energy,
omega scaling, the exact N=2 energy, and slicing integrals from D_max.
"""

import numpy as np
import pytest

from vmc.pyscf_interface.reference import (
    convergence, fci_convergence, non_interacting_energy, run_fci,
    two_particle_exact,
)


@pytest.mark.parametrize("N", [2, 3, 4])
def test_fci_noninteracting(N):
    # k=0: FCI must equal the sum of the N lowest HO orbital energies.
    D = 4
    res = run_fci(N, D, omega=1.0, k=0.0)
    assert res["energy"] == pytest.approx(non_interacting_energy(N), abs=1e-9)


def test_fci_omega_scaling():
    # E(omega, k=0) = omega * E_dimensionless(k=0); pure trap scales linearly.
    N, D = 2, 4
    e1 = run_fci(N, D, omega=1.0, k=0.0)["energy"]
    e2 = run_fci(N, D, omega=2.0, k=0.0)["energy"]
    assert e2 == pytest.approx(2.0 * e1, rel=1e-9)


def test_fci_interaction_raises_energy():
    # Repulsive Coulomb (k>0) must raise the energy above non-interacting.
    N, D = 2, 4
    e0 = run_fci(N, D, omega=1.0, k=0.0)["energy"]
    ek = run_fci(N, D, omega=1.0, k=2.0)["energy"]
    assert ek > e0


def test_fci_two_particle_variational_and_converging():
    # Interacting N=2, k=2 vs the grid-exact energy: FCI is a variational upper
    # bound (>= exact) at every D and decreases monotonically toward it.
    exact = two_particle_exact(omega=1.0, k=2.0)
    conv = fci_convergence(2, range(1, 6), omega=1.0, k=2.0, cache=False)
    e = np.array(conv["energy"])
    assert np.all(e >= exact - 1e-7)                 # variational bound
    assert np.all(np.diff(e) <= 1e-7)                # monotone non-increasing
    assert e[-1] - exact < e[0] - exact              # residual shrinking


@pytest.mark.parametrize("D", [2, 3, 4])
def test_slice_from_dmax_matches_per_d(D):
    # Energies from integrals sliced from D_max (convergence) must match the
    # direct per-D build (run_fci).
    conv = convergence(2, range(2, 5), method="fci", omega=1.0, k=2.0, cache=False)
    idx = conv["D"].index(D)
    assert conv["energy"][idx] == pytest.approx(
        run_fci(2, D, omega=1.0, k=2.0)["energy"], abs=1e-9)
