"""Tests for kinetic_energy: sample means against exact <T> for harmonic
oscillator states, and per-point T_loc against analytical values.
"""

import jax
import jax.numpy as jnp
import pytest
from scipy.integrate import quad

from vmc.wavefunctions import SlaterWavefunction, harmonic_oscillator_1d
from vmc.energy import kinetic_energy


def _compute_orbital_kinetic_energy_1d(phi, lower=-10.0, upper=10.0):
    """<T> of a normalized 1D orbital by quadrature, using integration by parts:
    <T> = (1/2) integral(|dphi/dx|^2) dx over [lower, upper].

    Args:
        phi: Orbital taking a JAX array of shape [1] and returning a scalar.
    """
    @jax.jit
    def grad_phi_squared_jax(x_scalar):
        x_arr = jnp.array([x_scalar])
        grad_phi = jax.grad(phi)(x_arr)
        return jnp.sum(grad_phi**2)

    def grad_phi_norm_squared(x):
        return float(grad_phi_squared_jax(x))

    result, error = quad(grad_phi_norm_squared, lower, upper, limit=100)
    kinetic_energy = 0.5 * result

    return kinetic_energy


def _print_statistics(test_name, values_dict, exact_value=None, verbose=True):
    """Print mean, std, and stderr of each array in values_dict (method name ->
    energies), and the error against exact_value if given. No-op unless verbose."""
    if not verbose:
        return

    print(f"\n{'='*60}")
    print(f"Test: {test_name}")
    print(f"{'='*60}")

    for method_name, values in values_dict.items():
        values = jnp.array(values)
        mean = jnp.mean(values)
        std = jnp.std(values)
        stderr = std / jnp.sqrt(len(values))

        print(f"\n{method_name}:")
        print(f"  Mean:   {mean:.6f}")
        print(f"  Std:    {std:.6f}")
        print(f"  StdErr: {stderr:.6f}")
        print(f"  Result: {mean:.6f} +/- {stderr:.6f}")

        if exact_value is not None:
            error = mean - exact_value
            error_in_stderr = error / stderr if stderr > 0 else float('inf')
            print(f"  Error:  {error:.6f} ({error_in_stderr:.2f} sigma)")

    if exact_value is not None:
        print(f"\nExact value: {exact_value:.6f}")

    print(f"{'='*60}\n")


@pytest.fixture(scope="session")
def verbose_mode(request):
    """Check if pytest is running in verbose mode."""
    return request.config.getoption("verbose") > 0


def _load_harmonic_1d_samples():
    orbitals = harmonic_oscillator_1d(num_orbitals=1, omega=1.0)
    wf = SlaterWavefunction(orbitals, num_particles=1, dim=1)
    samples = wf.sample(jax.random.PRNGKey(42), num_samples=10_000, min_burn_in=1_000)
    return wf, samples


def _load_harmonic_2d_samples():
    # phi_0(x,y) = (1/pi)^(1/2) exp(-(x^2+y^2)/2), exact: <T> = 1/2
    norm = (1.0 / jnp.pi) ** 0.5

    def phi_0(x):
        return norm * jnp.exp(-0.5 * jnp.sum(x**2))

    wf = SlaterWavefunction([phi_0], num_particles=1, dim=2)
    samples = wf.sample(jax.random.PRNGKey(456), num_samples=10_000, min_burn_in=1_000)
    return wf, samples


def _load_two_particle_slater_samples():
    orbitals = harmonic_oscillator_1d(num_orbitals=2, omega=1.0)
    wf = SlaterWavefunction(orbitals, num_particles=2, dim=1)
    samples = wf.sample(jax.random.PRNGKey(789), num_samples=5_000, min_burn_in=1_000)
    return wf, samples


class TestKineticEnergy:
    """Sample means of kinetic_energy against exact <T>."""

    def test_harmonic_oscillator_1d_exact(self, verbose_mode):
        """<T> = 1/4 for the 1D HO ground state psi(x) = (1/pi)^(1/4) exp(-x^2/2)."""
        wf, samples = _load_harmonic_1d_samples()

        T = kinetic_energy(wf, samples)

        exact_T = 0.25
        _print_statistics(
            "1D Harmonic Oscillator - Exact Value Test",
            {"Kinetic energy": T},
            exact_value=exact_T,
            verbose=verbose_mode,
        )

        T_mean = jnp.mean(T)

        assert jnp.allclose(T_mean, exact_T, rtol=5e-2)

    def test_harmonic_oscillator_2d_exact(self, verbose_mode):
        """<T> = 1/2 (1/4 per dimension) for the 2D HO ground state."""
        wf, samples = _load_harmonic_2d_samples()

        T = kinetic_energy(wf, samples)

        exact_T = 0.5
        _print_statistics(
            "2D Harmonic Oscillator - Exact Value Test",
            {"Kinetic energy": T},
            exact_value=exact_T,
            verbose=verbose_mode,
        )

        T_mean = jnp.mean(T)

        assert jnp.allclose(T_mean, exact_T, rtol=5e-2)

    def test_two_particle_slater_determinant(self, verbose_mode):
        """<T> of a 2-particle 1D Slater determinant of the n=0 and n=1 HO orbitals
        equals <phi_0|T|phi_0> + <phi_1|T|phi_1>, computed by quadrature."""
        orbitals = harmonic_oscillator_1d(num_orbitals=2, omega=1.0)
        phi_0 = orbitals[0]
        phi_1 = orbitals[1]

        T_phi0 = _compute_orbital_kinetic_energy_1d(phi_0, lower=-10.0, upper=10.0)
        T_phi1 = _compute_orbital_kinetic_energy_1d(phi_1, lower=-10.0, upper=10.0)
        exact_T = T_phi0 + T_phi1

        if verbose_mode:
            print(f"\nNumerically computed orbital kinetic energies:")
            print(f"  mean(T)_phi_0 = {T_phi0:.6f}")
            print(f"  mean(T)_phi_1 = {T_phi1:.6f}")
            print(f"  Total: {exact_T:.6f}")

        wf, samples = _load_two_particle_slater_samples()

        T = kinetic_energy(wf, samples)

        _print_statistics(
            "2-Particle Slater Determinant",
            {"Kinetic energy": T},
            exact_value=exact_T,
            verbose=verbose_mode,
        )

        T_mean = jnp.mean(T)

        assert jnp.allclose(T_mean, exact_T, rtol=5e-2)


class TestKineticEnergyAnalytical:
    """Per-point kinetic_energy against analytical T_loc of HO ground states."""

    def test_1d_ground_state(self):
        """T_loc(x) = 1/2 - x^2/2 for 1D harmonic oscillator ground state."""
        orbitals = harmonic_oscillator_1d(num_orbitals=1, omega=1.0)
        wf = SlaterWavefunction(orbitals, num_particles=1, dim=1)
        for x_val in [0.0, 0.5, 1.0, -1.0, 1.5]:
            x = jnp.array([[x_val]])
            expected = 0.5 - 0.5 * x_val ** 2
            assert jnp.allclose(kinetic_energy(wf, x), expected, atol=1e-5), (
                f"x={x_val}: got {kinetic_energy(wf, x):.6f}, expected {expected:.6f}"
            )

    def test_3d_ground_state(self):
        """T_loc(r) = 3/2 - |r|^2/2 for 3D isotropic harmonic oscillator ground state."""
        norm = (1.0 / jnp.pi) ** 0.75

        def phi_0(r):
            return norm * jnp.exp(-0.5 * jnp.sum(r ** 2))

        wf = SlaterWavefunction([phi_0], num_particles=1, dim=3)
        for r in [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.5, 0.0]]:
            x = jnp.array([r])
            r_sq = sum(v ** 2 for v in r)
            expected = 1.5 - 0.5 * r_sq
            assert jnp.allclose(kinetic_energy(wf, x), expected, atol=1e-5), (
                f"r={r}: got {kinetic_energy(wf, x):.6f}, expected {expected:.6f}"
            )
