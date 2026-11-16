"""Tests for SR and MinSR: agreement of their natural gradients, and smoke tests
of minsr_step and sr_step across pseudo-inverse cutoffs and update-norm clipping.
"""

import diffrax
import pytest
import jax
import jax.numpy as jnp

from vmc.energy import LocalEnergy, harmonic_trap
from vmc.models import CNF, DeepSets
from vmc.optimization import minsr_step, compute_natural_gradient_minsr, sr_step, compute_natural_gradient_sr
from vmc.wavefunctions import FlowWavefunction, SlaterWavefunction, harmonic_oscillator_1d


N, D, N_S = 2, 1, 16


@pytest.fixture(scope="module")
def setup():
    key = jax.random.PRNGKey(0)
    orbitals = harmonic_oscillator_1d(num_orbitals=N, omega=1.0)
    slater = SlaterWavefunction(orbitals, num_particles=N, dim=D)
    key, subkey = jax.random.split(key)
    net = DeepSets(key=subkey, input_dim=D, hidden_dim=8, output_dim=D,
                   num_hidden_layers=1, final_layer_init_std=1e-6)
    bijector = CNF(vector_field=net, adjoint=diffrax.RecursiveCheckpointAdjoint(),
                   rtol=1e-4, atol=1e-7, max_steps=64)
    wf = FlowWavefunction(base_wf=slater, bijector=bijector)
    samples = jax.random.normal(jax.random.PRNGKey(1), (N_S, N, D))
    energy_calc = LocalEnergy(
        potential_fn=lambda x: harmonic_trap(x, omega=1.0),
        chunk_size=1,
        use_augmented_dynamics=False,
    )
    return wf, samples, energy_calc


@pytest.mark.parametrize("n_s,n_p", [(32, 8), (8, 32), (16, 16)])
def test_sr_minsr_equivalence(n_s, n_p):
    """SR (S = O^T O) and MinSR (T = O O^T) return the same natural gradient."""
    key = jax.random.PRNGKey(42)
    grad_log_abs = jax.random.normal(key, (n_s, n_p))
    local_energies = jax.random.normal(jax.random.PRNGKey(1), (n_s,))
    rpinv, apinv = 1e-4, 1e-6  # nonzero, so the soft pseudo-inverse is exercised

    ng_minsr, _ = compute_natural_gradient_minsr(local_energies, grad_log_abs, rpinv=rpinv, apinv=apinv)
    ng_sr,    _ = compute_natural_gradient_sr(   local_energies, grad_log_abs, rpinv=rpinv, apinv=apinv)

    assert ng_minsr.shape == ng_sr.shape == (n_p,)
    assert jnp.allclose(ng_minsr, ng_sr, atol=1e-5), (
        f"SR and MinSR disagree: max diff = {jnp.max(jnp.abs(ng_minsr - ng_sr)):.2e}"
    )


@pytest.mark.parametrize("max_update_norm", [None, 1.0])
@pytest.mark.parametrize("apinv", [0., 1e-3])
@pytest.mark.parametrize("rpinv", [1e-6, 1e-3])
def test_minsr_step(setup, rpinv, apinv, max_update_norm):
    wf, samples, energy_calc = setup
    minsr_step(wf, energy_calc, learning_rate=0.01, samples=samples,
               rpinv=rpinv, apinv=apinv, max_update_norm=max_update_norm)


@pytest.mark.parametrize("max_update_norm", [None, 1.0])
@pytest.mark.parametrize("apinv", [0., 1e-3])
@pytest.mark.parametrize("rpinv", [1e-6, 1e-3])
def test_sr_step(setup, rpinv, apinv, max_update_norm):
    wf, samples, energy_calc = setup
    sr_step(wf, energy_calc, learning_rate=0.01, samples=samples,
            rpinv=rpinv, apinv=apinv, max_update_norm=max_update_norm)


@pytest.mark.parametrize(
    "fn", [compute_natural_gradient_minsr, compute_natural_gradient_sr]
)
def test_energies_enter_only_through_their_spread(fn):
    """A uniform shift of E_loc leaves the natural gradient unchanged."""
    grad_log_abs = jax.random.normal(jax.random.PRNGKey(0), (16, 8))
    local_energies = jax.random.normal(jax.random.PRNGKey(1), (16,))

    ng, _ = fn(local_energies, grad_log_abs)
    ng_shifted, _ = fn(local_energies + 7.5, grad_log_abs)

    assert jnp.allclose(ng, ng_shifted, rtol=1e-10, atol=1e-12)
