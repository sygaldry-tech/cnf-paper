import shutil
from pathlib import Path

import pytest

_TMP_ROOT = Path(__file__).parent / "tmp"


def pytest_configure(config):
    config.addinivalue_line("filterwarnings", "ignore:A JAX array is being set as static:UserWarning")
    config.addinivalue_line("filterwarnings", "ignore:Setting `jax_pmap_shmap_merge` is deprecated:DeprecationWarning")


@pytest.fixture(autouse=True)
def _isolate_precomputation_cache(request, monkeypatch):
    """Redirect the reference-energy cache to vmc/tests/tmp/<test>/, removed on
    teardown, so tests neither read nor write precomputation/."""
    from vmc.pyscf_interface import reference
    cache_dir = _TMP_ROOT / request.node.name.replace("/", "_")
    monkeypatch.setattr(reference, "_RESULT_CACHE_DIR", cache_dir / "reference")
    yield
    shutil.rmtree(cache_dir, ignore_errors=True)
