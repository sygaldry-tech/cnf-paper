"""Normalizing flows for quantum ground state estimation."""
import jax
import jax.lax
jax.config.update("jax_enable_x64", True)
from jax._src.ad_util import add_any_p
import folx
from folx.wrapped_functions import wrap_forward_laplacian
from folx.api import FunctionFlags

# add_any is elementwise addition used by JAX's AD/batching machinery.
# Its forward Laplacian rule is identical to add_p (linear in both args).
folx.register_function(
    add_any_p,
    wrap_forward_laplacian(add_any_p.bind, flags=FunctionFlags.LINEAR, in_axes=()),
)
