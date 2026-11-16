import pytest
import jax
jax.config.update("jax_enable_x64", True)


def pytest_configure(config):
    config.addinivalue_line("filterwarnings", "ignore:A JAX array is being set as static:UserWarning")
    config.addinivalue_line("filterwarnings", "ignore:Setting `jax_pmap_shmap_merge` is deprecated:DeprecationWarning")