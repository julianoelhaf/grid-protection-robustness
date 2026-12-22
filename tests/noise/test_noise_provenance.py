import importlib
import zipfile
from pathlib import Path

import pytest
from grid_protection_stress.noise_provenance import PILOT_MODULES, software_identity


def make_wheel(path, *, corrupt=None):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("grid_protection_robustness-2.1.dist-info/METADATA", "Name: grid-protection-robustness\n")
        for name in PILOT_MODULES:
            data = Path(importlib.import_module(name).__file__).read_bytes()
            z.writestr(name.replace(".", "/") + ".py", data if name != corrupt else b"changed")


def test_identity_records_wheel_and_loaded_modules(tmp_path):
    wheel = tmp_path / "pilot.whl"
    make_wheel(wheel)
    identity = software_identity(wheel)
    assert len(identity["wheel_sha256"]) == 64
    assert set(identity["modules_sha256"]) == set(PILOT_MODULES)
    assert {"numpy", "pandas", "scipy", "sklearn", "joblib"} == set(identity["packages"])
    make_wheel(wheel, corrupt="grid_protection_stress.noise")
    with pytest.raises(ValueError, match="loaded module differs"):
        software_identity(wheel)
