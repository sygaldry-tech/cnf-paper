"""PySCF-based reference energies (HF, FCI, CISD, CCSD(T)) for the harmonic trap.

The 3D harmonic-oscillator eigenfunctions are polynomials times exp(-a r^2),
a = omega/2, so they are spanned by single-center Cartesian Gaussians and
PySCF's Gaussian integral engine supplies all one- and two-body integrals.
"""
