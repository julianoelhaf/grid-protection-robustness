import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _unified_data import NAMES, episode_labels, write_cache  # noqa: E402


@pytest.fixture
def names():
    return list(NAMES)


@pytest.fixture
def caches(tmp_path):
    root = tmp_path / "caches"
    for window_ms in (10, 20):
        write_cache(root, window_ms)
    return root


@pytest.fixture
def labels_csv(tmp_path):
    path = tmp_path / "labels.csv"
    episode_labels().drop(columns="fold").to_csv(path, index=False)
    return path


@pytest.fixture
def bound_run(tmp_path, caches):
    from grid_protection_robustness.unified import run

    path = tmp_path / "run"
    run.init(path, caches, windows=(10, 20), smoke=True)
    return path
