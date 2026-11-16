"""Tests for flatten_params / unflatten_params, which convert between an
Equinox parameter pytree and a flat vector.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from vmc.optimization import flatten_params, unflatten_params


class _Small(eqx.Module):
    """Two array leaves of different shapes plus one static (non-array) field."""

    a: jax.Array
    b: jax.Array
    tag: str = eqx.field(static=True)

    def __init__(self, a, b, tag="x"):
        self.a = a
        self.b = b
        self.tag = tag


class _Nested(eqx.Module):
    """A module containing another module, as wavefunctions do."""

    inner: _Small
    c: jax.Array


@pytest.fixture
def small():
    return _Small(a=jnp.array([1.0, 2.0, 3.0]), b=jnp.array([[4.0, 5.0], [6.0, 7.0]]))


@pytest.fixture
def nested(small):
    return _Nested(inner=small, c=jnp.array(8.0))


def test_flatten_non_batched_size_and_order(small):
    flat = flatten_params(small, is_batched=False)
    assert flat.shape == (3 + 4,)
    # a's leaves come before b's (tree_flatten order), each in row-major order.
    assert jnp.allclose(flat, jnp.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]))


def test_flatten_excludes_static_fields(small):
    # tag="x" is a static field; changing it must not change the flattened size.
    other = _Small(a=small.a, b=small.b, tag="a completely different string")
    assert flatten_params(other, is_batched=False).shape == flatten_params(small, is_batched=False).shape


def test_flatten_nested_pytree(nested):
    flat = flatten_params(nested, is_batched=False)
    assert flat.shape == (3 + 4 + 1,)


def test_flatten_batched_shape(small):
    batch = jax.tree_util.tree_map(lambda leaf: jnp.broadcast_to(leaf, (5,) + leaf.shape), small)
    flat = flatten_params(batch, is_batched=True)
    assert flat.shape == (5, 7)
    # Every row is identical since the batch was built by broadcasting.
    assert jnp.allclose(flat, flat[0])


def test_flatten_all_static_returns_empty():
    class _AllStatic(eqx.Module):
        tag: str = eqx.field(static=True)

    flat = flatten_params(_AllStatic(tag="x"), is_batched=False)
    assert flat.shape == (0,)


def test_unflatten_round_trip(small):
    flat = flatten_params(small, is_batched=False)
    rebuilt = unflatten_params(flat, small)
    assert jnp.allclose(rebuilt.a, small.a)
    assert jnp.allclose(rebuilt.b, small.b)


def test_unflatten_preserves_shapes(small):
    flat = flatten_params(small, is_batched=False)
    rebuilt = unflatten_params(flat, small)
    assert rebuilt.a.shape == small.a.shape
    assert rebuilt.b.shape == small.b.shape


def test_unflatten_places_values_correctly():
    template = _Small(a=jnp.zeros(3), b=jnp.zeros((2, 2)))
    flat = jnp.arange(7.0)
    rebuilt = unflatten_params(flat, template)
    assert jnp.allclose(rebuilt.a, jnp.array([0.0, 1.0, 2.0]))
    assert jnp.allclose(rebuilt.b, jnp.array([[3.0, 4.0], [5.0, 6.0]]))


def test_unflatten_nested_round_trip(nested):
    flat = flatten_params(nested, is_batched=False)
    rebuilt = unflatten_params(flat, nested)
    assert jnp.allclose(rebuilt.inner.a, nested.inner.a)
    assert jnp.allclose(rebuilt.inner.b, nested.inner.b)
    assert jnp.allclose(rebuilt.c, nested.c)


def test_unflatten_after_update_is_additive(small):
    """An unflattened delta adds leafwise onto the pytree, as in sr_step/minsr_step."""
    flat = flatten_params(small, is_batched=False)
    delta = jnp.ones_like(flat)
    delta_tree = unflatten_params(delta, small)
    updated = jax.tree_util.tree_map(lambda p, d: p + d, small, delta_tree)
    assert jnp.allclose(updated.a, small.a + 1.0)
    assert jnp.allclose(updated.b, small.b + 1.0)
