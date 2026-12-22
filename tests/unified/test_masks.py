"""The unified restriction equals both published implementations, condition by condition."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from grid_protection_robustness.unified import protocol
from grid_protection_robustness.unified.masks import channels, gap_samples, layout, restrict

from _unified_data import EUSIPCO_NAMES, RELAY_BUSES, dpsp_cell

SRC = Path(protocol.__file__).resolve().parents[2]
RATE = 6400

# Written out by hand, independent of the code under test.
CURRENT = [6 * r + k for r in range(8) for k in (0, 1, 2)]
VOLTAGE = [6 * r + k for r in range(8) for k in (3, 4, 5)]


@pytest.fixture
def windows():
    rng = np.random.default_rng(0)
    return rng.uniform(0.1, 1.0, size=(3, 320, 48)).astype(np.float32)


def zeroed_channels(x):
    return np.flatnonzero((x == 0).all(axis=(0, 1))).tolist()


@pytest.mark.parametrize("condition, value, expected", [
    ("current_loss", "", CURRENT),
    ("voltage_loss", "", VOLTAGE),
    ("phase", "A", [6 * r + k for r in range(8) for k in (0, 3)]),
    ("phase", "B", [6 * r + k for r in range(8) for k in (1, 4)]),
    ("phase", "C", [6 * r + k for r in range(8) for k in (2, 5)]),
    ("relay", "1", list(range(0, 6))),
    ("relay", "8", list(range(42, 48))),
    ("bus", "1", list(range(0, 12))),
    ("bus", "2", list(range(12, 36))),
    ("bus", "3", list(range(36, 48))),
])
def test_channel_restrictions_zero_the_named_channels(windows, names, condition, value, expected):
    out = restrict(windows, condition, value, names)
    assert zeroed_channels(out) == expected
    keep = [c for c in range(48) if c not in expected]
    np.testing.assert_array_equal(out[..., keep], windows[..., keep])
    assert out.dtype == np.float32


def test_relay_numbers_follow_the_file_order(names):
    relays = sorted({relay for relay, *_ in layout(tuple(names))})
    assert relays == list(range(1, 9))
    buses = {bus: sorted({r - 1 for r, b, *_ in layout(tuple(names)) if b == bus}) for bus in (1, 2, 3)}
    assert {str(b): v for b, v in buses.items()} == RELAY_BUSES


def test_gap_and_decimation(windows, names):
    gap = restrict(windows, "gap_ms", "15", names)
    zero_rows = np.flatnonzero((gap == 0).all(axis=(0, 2))).tolist()
    assert zero_rows == list(range(32, 32 + 96))
    assert gap_samples("35") == int(0.035 * RATE) == 224
    decimated = restrict(windows, "decimation", "64", names)
    assert decimated.shape == (3, 5, 48) and decimated.flags.c_contiguous
    np.testing.assert_array_equal(decimated, windows[:, ::64])


def test_copy_and_in_place(windows, names):
    before = windows.copy()
    restrict(windows, "bus", "2", names)
    np.testing.assert_array_equal(windows, before)
    same = restrict(windows, "bus", "2", names, copy=False)
    assert same is windows and (windows[..., 12:36] == 0).all()
    complete = restrict(before, "complete", "", names)
    assert complete is not before
    np.testing.assert_array_equal(complete, before)


@pytest.mark.parametrize("condition, value", [
    ("decimation", "3"), ("gap_ms", "50"), ("gap_ms", "0"), ("relay", "9"), ("bus", "4"),
    ("phase", "D"), ("unknown", ""),
])
def test_invalid_restrictions(windows, names, condition, value):
    with pytest.raises((ValueError, KeyError)):
        restrict(windows, condition, value, names)


def test_layout_rejects_unexpected_names(names):
    with pytest.raises(ValueError):
        layout(tuple(names[:-1] + ["Bus_3_Line_02_03B_vol_L3_X"]))
    with pytest.raises(ValueError):
        layout(tuple(names[:-1] + [names[0]]))
    with pytest.raises(ValueError):
        restrict(np.zeros((1, 4, 47), np.float32), "complete", "", names)
    with pytest.raises(ValueError):
        channels(names, "decimation", "2")


# ----------------------------------------------------------------- equivalence: EUSIPCO v2

def eusipco_mask(windows, condition, value):
    """sparse_fault_detect with the config run_matrix.masked builds (positional channels)."""
    from sparse_fault_detect.models import data_sparsity

    ds = SimpleNamespace(downsampling_factor=1, current_loss=False, voltage_loss=False,
                         relay_failure_ids=[0], bus_failure_id=0, zeroing_duration_s=0,
                         phase_failure_id="None")
    config = SimpleNamespace(data_sparsity=ds, dataset=SimpleNamespace(sampling_frequency=RATE))
    if condition == "complete_input":
        return windows.reshape(len(windows), -1)
    if condition == "decimation":
        ds.downsampling_factor = int(value)
        return np.ascontiguousarray(data_sparsity.downsample_data(windows, config)).reshape(len(windows), -1)
    if condition == "missing_current":
        ds.current_loss = True
    if condition == "missing_voltage":
        ds.voltage_loss = True
    if condition == "relay_loss":
        ds.relay_failure_ids = [int(value)]
    if condition == "bus_loss":
        ds.relay_failure_ids = [relay + 1 for relay in RELAY_BUSES[str(value)]]
    if condition == "phase_loss":
        ds.phase_failure_id = value
    if condition == "gap_ms":
        ds.zeroing_duration_s = int(value) / 1000
    return data_sparsity.apply_sparsity_transform(windows.copy(), config)[0]


EUSIPCO_CONDITIONS = sorted({
    (row["window_ms"], row["condition"], row["value"])
    for row in pd.read_csv(
        SRC / "grid_protection_robustness" / "protocol" / "matrix.csv", dtype={"value": str}
    ).to_dict("records")
})


@pytest.mark.parametrize("window_ms, condition, value", EUSIPCO_CONDITIONS)
def test_equals_eusipco_v2(names, window_ms, condition, value):
    rng = np.random.default_rng(window_ms)
    windows = rng.uniform(0.1, 1, size=(2, protocol.samples(window_ms), 48)).astype(np.float32)
    unified_value = "" if condition in ("complete_input", "missing_current", "missing_voltage") \
        else value
    ours = restrict(windows, EUSIPCO_NAMES[condition], unified_value, names)
    np.testing.assert_array_equal(ours.reshape(len(ours), -1), eusipco_mask(windows, condition, value))


# ----------------------------------------------------------------- equivalence: DPSP rerun

HYDRA = SRC / "fcl_robustness" / "hydra_config"
DPSP_CONDITIONS = json.loads(
    (SRC / "grid_protection_robustness" / "dpsp_protocol" / "CONDITIONS.json").read_text())


def dpsp_config(overrides):
    """The data_sparsity settings Hydra composes from a condition's overrides."""
    settings = yaml.safe_load((HYDRA / "data_sparsity" / "default.yaml").read_text())
    for override in overrides:
        name, value = override.split("=", 1)
        if name == "+experiment":
            experiment = yaml.safe_load((HYDRA / "experiment" / f"{value}.yaml").read_text()) or {}
            settings.update(experiment.get("data_sparsity", {}))
        else:
            assert name.startswith("data_sparsity."), override
            settings[name.split(".", 1)[1]] = yaml.safe_load(value)
    return SimpleNamespace(data_sparsity=SimpleNamespace(**settings),
                           dataset=SimpleNamespace(sampling_frequency=RATE))


@pytest.mark.parametrize("condition", DPSP_CONDITIONS, ids=[c["name"] for c in DPSP_CONDITIONS])
@pytest.mark.parametrize("backend_names", [True, False], ids=["by-name", "positional"])
def test_equals_dpsp_rerun(names, windows, condition, backend_names):
    from fcl_robustness.data_sparsity import apply_sparsity_transform

    config = dpsp_config(condition["overrides"])
    if config.data_sparsity.phase_failure_id != "None":
        assert config.data_sparsity.voltage_loss and config.data_sparsity.current_loss
    if not backend_names and (config.data_sparsity.voltage_loss or config.data_sparsity.current_loss):
        pytest.skip("The DPSP current/voltage masks need channel names")
    expected, _ = apply_sparsity_transform(windows, config, names if backend_names else None)
    ours = restrict(windows, *dpsp_cell(condition), names)
    np.testing.assert_array_equal(ours.reshape(len(ours), -1), expected)


def test_equals_gridwaveforms_selection(names):
    pytest.importorskip("gridwaveforms")
    from grid_protection_robustness.window_backend import gridwaveforms_channels

    pairs = [("current_loss", "", {"quantity": "cur"}), ("voltage_loss", "", {"quantity": "vol"})]
    pairs += [("phase", p, {"phase": p}) for p in "ABC"]
    pairs += [("relay", str(r), {"relay": r}) for r in range(1, 9)]
    pairs += [("bus", str(b), {"bus": b}) for b in (1, 2, 3)]
    for condition, value, selection in pairs:
        assert channels(names, condition, value).tolist() == sorted(
            gridwaveforms_channels(names, **selection))
