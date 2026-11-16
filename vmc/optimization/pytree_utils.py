"""Flatten/unflatten utilities for converting between PyTree params and flat vectors."""

import math
from typing import Any
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array


def flatten_params(params_tree: Any, is_batched: bool = True) -> Array:
    """Flatten parameter pytree to vector.

    Args:
        params_tree: Pytree of parameters (Equinox module or raw pytree)
        is_batched: If True, first dim is batch -> returns [batch, num_params].
                    If False, returns [num_params].
    """
    params_tree = eqx.filter(params_tree, eqx.is_array)
    flat_params, _ = jax.tree_util.tree_flatten(params_tree)
    flat_params = [p for p in flat_params if p is not None]  # eqx.filter leaves Nones for non-arrays

    if len(flat_params) == 0:
        return jnp.array([])

    if is_batched:
        batch_size = flat_params[0].shape[0]
        return jnp.concatenate([p.reshape(batch_size, -1) for p in flat_params], axis=1)
    else:
        return jnp.concatenate([p.flatten() for p in flat_params])


def unflatten_params(flat_params: Array, tree_template: Any) -> Any:
    """Unflatten parameter vector to pytree structure.

    Args:
        flat_params: Flattened parameters [num_params]
        tree_template: Template pytree defining the target structure
    """
    filtered_template = eqx.filter(tree_template, eqx.is_array)
    tree_structure = jax.tree_util.tree_structure(filtered_template)
    leaves = jax.tree_util.tree_leaves(filtered_template)
    leaves = [leaf for leaf in leaves if leaf is not None]  # eqx.filter leaves Nones for non-arrays
    shapes = [leaf.shape for leaf in leaves]

    # math.prod keeps sizes as Python ints, usable as slice bounds under jit.
    splits = []
    start = 0
    for shape in shapes:
        size = math.prod(shape)
        splits.append(flat_params[start:start + size].reshape(shape))
        start += size

    return jax.tree_util.tree_unflatten(tree_structure, splits)
