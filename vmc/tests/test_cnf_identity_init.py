"""Test CNF initialization with small final layer weights."""

import jax
import jax.numpy as jnp
import pytest
from vmc.models import CNF, DeepSets


@pytest.fixture(scope="session")
def verbose_mode(request):
    """Check if pytest is running in verbose mode."""
    return request.config.getoption("verbose") > 0


def test_cnf_identity_init(verbose_mode):
    """A CNF with final_layer_init_std=1e-6 starts near the identity map.

    Displacement and log det are O(1e-6); the 1e-4 tolerance leaves room for
    ODE solver error.
    """

    key = jax.random.PRNGKey(42)
    num_particles = 2
    dim = 1

    key, subkey = jax.random.split(key)
    deep_sets = DeepSets(
        key=subkey,
        input_dim=dim,
        hidden_dim=8,
        output_dim=dim,
        num_hidden_layers=1,
        final_layer_init_std=1e-6,
    )
    bijector = CNF(vector_field=deep_sets)

    key, subkey = jax.random.split(key)
    z = jax.random.normal(subkey, (num_particles, dim))

    x = bijector.forward(z)
    forward_error = jnp.max(jnp.abs(x - z))

    z_reconstructed = bijector.inverse(x)
    inverse_error = jnp.max(jnp.abs(z_reconstructed - z))

    _, logdet_fwd = bijector.forward_and_log_det(z)
    _, logdet_inv = bijector.inverse_and_log_det(x)

    if verbose_mode:
        net_output = bijector.vector_field(jnp.ones((2, 1)))
        print(f"\nVector field output for ones input: {net_output}")
        print(f"Vector field output norm: {jnp.linalg.norm(net_output)}")
        print(f"Forward error (should be ~0): {forward_error:.2e}")
        print(f"Inverse error (should be ~0): {inverse_error:.2e}")
        print(f"Forward log det (should be ~0): {logdet_fwd:.2e}")
        print(f"Inverse log det (should be ~0): {logdet_inv:.2e}")

    tolerance = 1e-4
    assert forward_error < tolerance, f"Forward not near identity: error = {forward_error}"
    assert inverse_error < tolerance, f"Inverse not near identity: error = {inverse_error}"
    assert abs(logdet_fwd) < tolerance, f"Forward logdet not near zero: {logdet_fwd}"
    assert abs(logdet_inv) < tolerance, f"Inverse logdet not near zero: {logdet_inv}"
