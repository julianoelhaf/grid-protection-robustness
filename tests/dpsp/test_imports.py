"""Import smoke test: catches packaging regressions and stale imports."""

import importlib

import pytest

MODULES = [
    "fcl_robustness",
    "fcl_robustness.config",
    "fcl_robustness.constants",
    "fcl_robustness.data_sparsity",
    "fcl_robustness.data.create_windows",
    "fcl_robustness.models.model_utils",
    "fcl_robustness.models.run_model",
]


@pytest.mark.parametrize("module_name", MODULES)
def test_module_imports(module_name):
    importlib.import_module(module_name)
