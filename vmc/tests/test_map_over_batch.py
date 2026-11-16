"""Tests for map_over_batch: chunked results must match the unchunked ones
element for element, for every chunk size that divides the batch.
"""

import jax.numpy as jnp
import pytest

from vmc.energy import map_over_batch


def _single_fn(x):
    """Position-weighted sum of a [N, D] config, so samples that differ give
    different values and reordering is detectable."""
    n, d = x.shape
    weights = jnp.arange(1, n * d + 1, dtype=x.dtype).reshape(n, d)
    return jnp.sum(weights * x)


@pytest.fixture
def batch():
    return jnp.arange(8 * 3 * 2, dtype=jnp.float64).reshape(8, 3, 2) * 0.1


class TestMapOverBatch:

    def test_non_batched_passthrough(self):
        x = jnp.ones((3, 2))
        assert jnp.allclose(map_over_batch(_single_fn, x, None), _single_fn(x))

    def test_batched_no_chunk_matches_manual_loop(self, batch):
        result = map_over_batch(_single_fn, batch, None)
        expected = jnp.stack([_single_fn(batch[i]) for i in range(batch.shape[0])])
        assert result.shape == (8,)
        assert jnp.allclose(result, expected)

    @pytest.mark.parametrize("chunk_size", [1, 2, 4, 8])
    def test_chunked_matches_unchunked(self, batch, chunk_size):
        unchunked = map_over_batch(_single_fn, batch, None)
        chunked = map_over_batch(_single_fn, batch, chunk_size)
        assert chunked.shape == (8,)
        assert jnp.allclose(chunked, unchunked), (
            f"chunk_size={chunk_size}: chunked result diverges from unchunked"
        )
