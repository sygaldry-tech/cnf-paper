"""Every module in vmc/ imports without error.

Standalone scripts under tests/ (plot_mcmc_*.py) are skipped; they are run
directly, and plot_mcmc_convergence.py sets global JAX config at import.
"""

import importlib
from pathlib import Path

import pytest

_PACKAGE_ROOT = Path(__file__).resolve().parent.parent   # .../vmc
_PROJECT_ROOT = _PACKAGE_ROOT.parent


def _discover_modules():
    modules = []
    for path in _PACKAGE_ROOT.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(_PROJECT_ROOT)
        if "tests" in rel.parts and not (path.name.startswith("test_") or path.name == "conftest.py"):
            continue
        if path.name == "__init__.py":
            dotted = ".".join(rel.parts[:-1])
        else:
            dotted = ".".join(rel.with_suffix("").parts)
        if dotted:
            modules.append(dotted)
    return sorted(set(modules))


@pytest.mark.parametrize("module_name", _discover_modules())
def test_module_imports(module_name):
    importlib.import_module(module_name)
