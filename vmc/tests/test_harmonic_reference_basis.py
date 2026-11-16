"""Tests for the Gaussian HO basis: h = -1/2 grad^2 + 1/2 r^2 in the shell-D
basis must reproduce the HO spectrum N_shell + 3/2.
"""

import numpy as np
import pytest

from vmc.pyscf_interface.basis import num_orbitals, one_body_spectrum


def _expected_spectrum(D):
    """HO eigenvalues (s + 3/2), each with degeneracy (s+1)(s+2)/2, s = 0..D."""
    return np.sort(np.concatenate([
        np.full((s + 1) * (s + 2) // 2, s + 1.5) for s in range(D + 1)
    ]))


@pytest.mark.parametrize("D", [0, 1, 2, 3, 4])
def test_orbital_count(D):
    _, kept = one_body_spectrum(D)
    assert kept == num_orbitals(D)


@pytest.mark.parametrize("D", [0, 1, 2, 3, 4])
def test_one_body_spectrum(D):
    evals, _ = one_body_spectrum(D)
    expected = _expected_spectrum(D)
    assert evals.shape == expected.shape
    np.testing.assert_allclose(evals, expected, atol=1e-9)
