import json
from pathlib import Path

import pandas as pd
import pytest

from grid_protection_robustness.unified import protocol

from _unified_data import EUSIPCO_NAMES, dpsp_cell

PACKAGE = Path(protocol.__file__).resolve().parents[1]


def test_grid_has_140_cells_with_gaps_shorter_than_the_window():
    cells = protocol.cells()
    assert len(cells) == 140
    assert cells.groupby("window_ms").size().to_dict() == {10: 24, 20: 26, 30: 28, 40: 30, 50: 32}
    gaps = cells[cells.condition.eq("gap_ms")]
    assert (gaps.value.astype(int) < gaps.window_ms).all()
    assert set(gaps[gaps.window_ms.eq(50)].value.astype(int)) == set(range(5, 50, 5))
    assert not cells.duplicated().any()


def test_every_decimation_factor_divides_every_window():
    for window_ms in protocol.WINDOWS:
        for factor in protocol.DECIMATION:
            assert protocol.eligible(window_ms, "decimation", str(factor))
    assert not protocol.eligible(10, "decimation", "3")


@pytest.mark.parametrize("stage, size", [("0", 16), ("1", 5600), ("2", 2240), ("smoke", 200)])
def test_stage_sizes(stage, size):
    table = protocol.fits(stage)
    assert len(table) == size
    assert table.key.is_unique
    assert set(table.task) == set(protocol.TASKS) and set(table.model) == set(protocol.MODELS)


def test_stages_nest_and_keys_are_stable():
    first, second = set(protocol.fits("1").key), set(protocol.fits("2").key)
    assert set(protocol.fits("0").key) <= first
    assert first.isdisjoint(second)
    assert protocol.key(50, "gap_ms", "20", "fd", "rf", 42, 3) == "w50-gap_ms-20-fd-rf-s42-f3"
    assert protocol.key(10, "complete", "", "fl", "mlp", 43, 1) == "w10-complete-fl-mlp-s43-f1"
    assert len(protocol.all_fits()) == len(first | second | set(protocol.fits("smoke").key))
    assert protocol.lookup("w50-phase-B-fli-mlp-s44-f5") == {
        "key": "w50-phase-B-fli-mlp-s44-f5", "window_ms": 50, "condition": "phase", "value": "B",
        "task": "fli", "model": "mlp", "seed": 44, "fold": 5}
    with pytest.raises(ValueError):
        protocol.lookup("w50-phase-D-fli-mlp-s44-f5")


def test_stage_two_repeats_the_headline_cells_with_four_new_seeds():
    table = protocol.fits("2")
    assert set(table.window_ms) == {50}
    assert set(table.seed) == set(protocol.EXTRA_SEEDS)
    assert len(table[["condition", "value"]].drop_duplicates()) == len(protocol.HEADLINE) == 14


def test_digest_changes_with_the_plan():
    table = protocol.all_fits()
    assert protocol.digest(table) == protocol.digest(protocol.all_fits())
    assert protocol.digest(table) != protocol.digest(table.iloc[1:])


def test_grid_contains_every_published_cell():
    cells = set(protocol.cells().itertuples(index=False, name=None))
    eusipco = pd.read_csv(PACKAGE / "protocol" / "matrix.csv", dtype={"value": str})
    for row in eusipco.itertuples():
        value = "" if row.condition in ("complete_input", "missing_current", "missing_voltage") \
            else row.value
        assert (row.window_ms, EUSIPCO_NAMES[row.condition], value) in cells, row
    dpsp = json.loads((PACKAGE / "dpsp_protocol" / "CONDITIONS.json").read_text())
    assert len(dpsp) == 29
    for condition in dpsp:
        assert (50, *dpsp_cell(condition)) in cells, condition
