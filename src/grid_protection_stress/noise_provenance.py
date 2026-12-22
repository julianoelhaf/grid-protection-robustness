"""Bind pilot execution to a wheel, its loaded code, and its environment."""

from __future__ import annotations

import hashlib
import io
import importlib
import platform
import sys
import zipfile
from pathlib import Path


# These modules define the pilot inputs, noise, training, and evaluation.
PILOT_MODULES = (
    "grid_protection_stress.noise",
    "grid_protection_stress.noise_pilot_data",
    "grid_protection_stress.noise_training",
    "grid_protection_stress.noise_pilot",
    "grid_protection_stress.noise_provenance",
    "fcl_robustness.constants",
)
PACKAGES = ("numpy", "pandas", "scipy", "sklearn", "joblib")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def software_identity(wheel_path):
    """Verify loaded pilot modules against a wheel and return runtime identity.

    This records the actual wheel bytes, rather than assuming an installed
    distribution retains the hash of its original wheel. A source checkout is
    permitted only when its loaded modules match the supplied wheel exactly.
    """
    wheel_path = Path(wheel_path)
    if not wheel_path.name.endswith(".whl"):
        raise ValueError("a pilot wheel archive is required")
    blob = wheel_path.read_bytes()
    module_hashes = {}
    with zipfile.ZipFile(io.BytesIO(blob)) as wheel:
        names = wheel.namelist()
        if len(names) != len(set(names)):
            raise ValueError("wheel contains duplicate paths")
        if not any(n.startswith("grid_protection_robustness-") and n.endswith(".dist-info/METADATA") for n in names):
            raise ValueError("wheel is not a grid-protection-robustness distribution")
        for name in PILOT_MODULES:
            module = importlib.import_module(name)
            actual = Path(module.__file__).read_bytes()
            member = name.replace(".", "/") + ".py"
            try:
                expected = wheel.read(member)
            except KeyError as exc:
                raise ValueError(f"wheel is missing {member}") from exc
            if actual != expected:
                raise ValueError(f"loaded module differs from supplied wheel: {name}")
            module_hashes[name] = hashlib.sha256(actual).hexdigest()
    versions = {name: str(importlib.import_module(name).__version__) for name in PACKAGES}
    return {
        "wheel_sha256": hashlib.sha256(blob).hexdigest(),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": sys.platform,
        "machine": platform.machine(),
        "packages": versions,
        "modules_sha256": module_hashes,
    }
