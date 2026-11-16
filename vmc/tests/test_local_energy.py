"""Tests for LocalEnergy, E_loc(x) = T_loc(x) + V(x): exact HO energies, the
T + V decomposition, the Coulomb term, and batched dispatch.
"""

import jax
import jax.numpy as jnp
import pytest

from vmc.wavefunctions import SlaterWavefunction, harmonic_oscillator_1d
from vmc.energy import LocalEnergy, harmonic_trap, coulomb_interaction, kinetic_energy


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
    norm = (1.0 / jnp.pi) ** 0.5

    def phi_0(x):
        return norm * jnp.exp(-0.5 * jnp.sum(x**2))

    wf = SlaterWavefunction([phi_0], num_particles=1, dim=2)
    samples = wf.sample(jax.random.PRNGKey(456), num_samples=10_000, min_burn_in=1_000)
    return wf, samples


def _load_two_particle_1d_samples():
    orbitals = harmonic_oscillator_1d(num_orbitals=2, omega=1.0)
    wf = SlaterWavefunction(orbitals, num_particles=2, dim=1)
    samples = wf.sample(jax.random.PRNGKey(789), num_samples=5_000, min_burn_in=1_000)
    return wf, samples


class TestLocalEnergy:
    """Tests for total local energy with potential terms."""

    def test_harmonic_1d_total_energy(self, verbose_mode):
        """<E> = omega/2 = 0.5 for the 1D HO ground state (T = V = 1/4)."""
        wf, samples = _load_harmonic_1d_samples()

        omega = 1.0
        potential_fn = lambda x: harmonic_trap(x, omega=omega)

        local_energy = LocalEnergy(potential_fn)

        E = jax.vmap(lambda x: local_energy(wf, x))(samples)

        exact_E = 0.5
        _print_statistics(
            "1D Harmonic Oscillator - Total Energy",
            {"Local energy": E},
            exact_value=exact_E,
            verbose=verbose_mode,
        )

        E_mean = jnp.mean(E)

        assert jnp.allclose(E_mean, exact_E, rtol=5e-2)

    def test_harmonic_2d_total_energy(self, verbose_mode):
        """<E> = omega = 1.0 for the 2D HO ground state (T = V = 1/2)."""
        wf, samples = _load_harmonic_2d_samples()

        omega = 1.0
        potential_fn = lambda x: harmonic_trap(x, omega=omega)

        local_energy = LocalEnergy(potential_fn)

        E = jax.vmap(lambda x: local_energy(wf, x))(samples)

        exact_E = 1.0
        _print_statistics(
            "2D Harmonic Oscillator - Total Energy",
            {"Local energy": E},
            exact_value=exact_E,
            verbose=verbose_mode,
        )

        E_mean = jnp.mean(E)

        assert jnp.allclose(E_mean, exact_E, rtol=5e-2)

    def test_energy_decomposition(self, verbose_mode):
        """E_loc = T_loc + V for each configuration."""
        wf, samples = _load_harmonic_1d_samples()

        omega = 1.0
        potential_fn = lambda x: harmonic_trap(x, omega=omega)

        local_energy = LocalEnergy(potential_fn)
        E_total = jax.vmap(lambda x: local_energy(wf, x))(samples)

        T = kinetic_energy(wf, samples)
        V = jax.vmap(potential_fn)(samples)

        E_manual = T + V

        if verbose_mode:
            print(f"\n{'='*60}")
            print("Energy Decomposition Test")
            print(f"{'='*60}")
            print(f"\nmean(T) = {jnp.mean(T):.6f}")
            print(f"mean(V) = {jnp.mean(V):.6f}")
            print(f"mean(E)_LocalEnergy = {jnp.mean(E_total):.6f}")
            print(f"mean(E)_T+V = {jnp.mean(E_manual):.6f}")
            print(f"{'='*60}\n")

        assert jnp.allclose(E_total, E_manual, rtol=1e-10)

    def test_two_particle_harmonic_with_interaction(self, verbose_mode):
        """Two fermions in a 1D trap with Coulomb repulsion,
        H = T_1 + T_2 + 0.5*omega^2*(x_1^2 + x_2^2) + k/|x_1 - x_2|, evaluated on
        the n=0, n=1 Slater determinant."""
        wf, samples = _load_two_particle_1d_samples()

        omega = 1.0
        interaction_strength = 0.5

        def potential_fn(x):
            V_trap = harmonic_trap(x, omega=omega)
            V_coulomb = coulomb_interaction(x, interaction_strength=interaction_strength)
            return V_trap + V_coulomb

        local_energy = LocalEnergy(potential_fn)

        E = jax.vmap(lambda x: local_energy(wf, x))(samples)

        T = kinetic_energy(wf, samples)
        V_trap = jax.vmap(lambda x: harmonic_trap(x, omega=omega))(samples)
        V_coulomb = jax.vmap(lambda x: coulomb_interaction(x, interaction_strength=interaction_strength))(samples)

        if verbose_mode:
            print(f"\n{'='*60}")
            print("2-Particle Harmonic + Coulomb")
            print(f"{'='*60}")
            print(f"\nmean(T) = {jnp.mean(T):.6f} +/- {jnp.std(T)/jnp.sqrt(len(T)):.6f}")
            print(f"mean(V_trap) = {jnp.mean(V_trap):.6f} +/- {jnp.std(V_trap)/jnp.sqrt(len(V_trap)):.6f}")
            print(f"mean(V_coulomb) = {jnp.mean(V_coulomb):.6f} +/- {jnp.std(V_coulomb)/jnp.sqrt(len(V_coulomb)):.6f}")
            print(f"\nmean(E) = {jnp.mean(E):.6f} +/- {jnp.std(E)/jnp.sqrt(len(E)):.6f}")
            print(f"{'='*60}\n")

        E_mean = jnp.mean(E)

        assert E_mean > 0
        # The kinetic part alone is 0.25 + 0.75 = 1.0.
        assert E_mean > 1.0

    def test_coulomb_interaction_symmetry(self, verbose_mode):
        """The Coulomb term is positive, equals k/|x1 - x2|, and is symmetric under exchange."""
        wf, samples = _load_two_particle_1d_samples()

        interaction_strength = 1.0

        V_coulomb = jax.vmap(lambda x: coulomb_interaction(x, interaction_strength=interaction_strength))(samples)

        if verbose_mode:
            print(f"\n{'='*60}")
            print("Coulomb Interaction Properties")
            print(f"{'='*60}")
            print(f"\nmean(V_coulomb) = {jnp.mean(V_coulomb):.6f}")
            print(f"Min V_coulomb = {jnp.min(V_coulomb):.6f}")
            print(f"Max V_coulomb = {jnp.max(V_coulomb):.6f}")
            print(f"{'='*60}\n")

        assert jnp.all(V_coulomb > 0)

        x_test = jnp.array([[0.0], [1.0]])
        V_test = coulomb_interaction(x_test, interaction_strength=1.0)
        expected = 1.0
        assert jnp.allclose(V_test, expected, rtol=1e-6)

        x_swapped = jnp.array([[1.0], [0.0]])
        V_swapped = coulomb_interaction(x_swapped, interaction_strength=1.0)
        assert jnp.allclose(V_test, V_swapped, rtol=1e-10)

    def test_noninteracting_limit(self, verbose_mode):
        """interaction_strength=0 gives the trap-only local energy."""
        wf, samples = _load_two_particle_1d_samples()

        omega = 1.0

        def potential_nonint(x):
            V_trap = harmonic_trap(x, omega=omega)
            V_coulomb = coulomb_interaction(x, interaction_strength=0.0)
            return V_trap + V_coulomb

        def potential_trap_only(x):
            return harmonic_trap(x, omega=omega)

        local_energy_1 = LocalEnergy(potential_nonint)
        local_energy_2 = LocalEnergy(potential_trap_only)

        E_1 = jax.vmap(lambda x: local_energy_1(wf, x))(samples)
        E_2 = jax.vmap(lambda x: local_energy_2(wf, x))(samples)

        assert jnp.allclose(E_1, E_2, rtol=1e-10)

        if verbose_mode:
            print(f"\nNon-interacting limit test passed")
            print(f"mean(E)_k=0: {jnp.mean(E_1):.6f}")
            print(f"mean(E)_trap_only: {jnp.mean(E_2):.6f}")


class TestLocalEnergyBatchDispatch:
    """LocalEnergy called directly on a batch [B, N, D], which it dispatches
    through map_over_batch."""

    def test_batched_call_matches_manual_loop(self):
        wf, samples = _load_two_particle_1d_samples()
        batch = samples[:8]
        potential_fn = lambda x: harmonic_trap(x, omega=1.0)
        local_energy = LocalEnergy(potential_fn)

        E_batch = local_energy(wf, batch)
        E_manual = jnp.stack([local_energy(wf, batch[i]) for i in range(batch.shape[0])])

        assert E_batch.shape == (8,)
        assert jnp.allclose(E_batch, E_manual, atol=1e-10)

    def test_batched_call_with_sample_chunk_size_matches_unchunked(self):
        wf, samples = _load_two_particle_1d_samples()
        batch = samples[:8]
        potential_fn = lambda x: harmonic_trap(x, omega=1.0)

        E_unchunked = LocalEnergy(potential_fn, sample_chunk_size=None)(wf, batch)
        E_chunked = LocalEnergy(potential_fn, sample_chunk_size=4)(wf, batch)

        assert E_chunked.shape == (8,)
        assert jnp.allclose(E_chunked, E_unchunked, atol=1e-10)
