"""Unit tests for fcl_robustness.data_sparsity on small synthetic window arrays."""

from types import SimpleNamespace

import numpy as np
import pytest

from fcl_robustness.constants import BUS_TO_RELAY_MAPPING
from fcl_robustness.data_sparsity import (
    ChannelLayoutError,
    apply_block_zeroing_across_timesteps,
    apply_current_only_mask,
    apply_sparsity_transform,
    apply_voltage_only_mask,
    downsample_data,
    simulate_bus_failure,
    simulate_phase_failure,
    simulate_protective_relay_failure,
    sparsity_tag,
)

N_SAMPLES, N_TIMESTEPS, N_FEATURES = 4, 20, 48

# PROTECT-90 channel names: per relay three phase currents, then three phase voltages
RELAYS = [
    f"Bus_{b}_Line_{l}{c}"
    for b, l in ((1, "01_02"), (2, "01_02"), (2, "02_03"), (3, "02_03"))
    for c in "AB"
]
NAMES = [
    f"{r}_{q}_L{p}_{u}" for r in RELAYS for q, u in (("cur", "A"), ("vol", "V")) for p in (1, 2, 3)
]
# Written out by hand, independent of the code under test
# fmt: off
CURRENT_IDX = [0, 1, 2, 6, 7, 8, 12, 13, 14, 18, 19, 20, 24, 25, 26, 30, 31, 32, 36, 37, 38, 42, 43, 44]
VOLTAGE_IDX = [3, 4, 5, 9, 10, 11, 15, 16, 17, 21, 22, 23, 27, 28, 29, 33, 34, 35, 39, 40, 41, 45, 46, 47]
# fmt: on

BASELINE = dict(
    bus_failure_id=0,
    current_loss=False,
    downsampling_factor=1,
    phase_failure_id="None",
    relay_failure_ids=[0],
    voltage_loss=False,
    zeroing_duration_s=0.0,
)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    return rng.uniform(0.1, 1.0, size=(N_SAMPLES, N_TIMESTEPS, N_FEATURES))


def _cfg(sampling_frequency=1000, **overrides):
    return SimpleNamespace(
        data_sparsity=SimpleNamespace(**{**BASELINE, **overrides}),
        dataset=SimpleNamespace(sampling_frequency=sampling_frequency),
    )


def _zeroed_channels(out):
    return sorted(np.where(np.all(out == 0, axis=(0, 1)))[0].tolist())


def _channels(offsets, relays=range(8)):
    return sorted(o + 6 * r for r in relays for o in offsets)


def test_baseline_is_identity(data):
    flat, shape = apply_sparsity_transform(data, _cfg())
    assert shape == data.shape
    assert np.array_equal(flat, data.reshape(N_SAMPLES, -1))


def test_voltage_loss_zeroes_voltage_channels(data):
    out = apply_voltage_only_mask(data.copy(), _cfg(voltage_loss=True), NAMES)
    assert _zeroed_channels(out) == VOLTAGE_IDX


def test_current_loss_zeroes_current_channels(data):
    out = apply_current_only_mask(data.copy(), _cfg(current_loss=True), NAMES)
    assert _zeroed_channels(out) == CURRENT_IDX


def test_masks_follow_channel_names_not_positions(data):
    # Same channels stored voltages first: the voltage mask must move with them
    voltages_first = [n for n in NAMES if "_vol_" in n] + [n for n in NAMES if "_cur_" in n]
    out = apply_voltage_only_mask(data.copy(), _cfg(voltage_loss=True), voltages_first)
    assert _zeroed_channels(out) == list(range(24))


def test_voltage_mask_without_names_stops(data):
    with pytest.raises(ChannelLayoutError, match="need the feature names"):
        apply_sparsity_transform(data, _cfg(voltage_loss=True))


def test_unparseable_channel_name_stops(data):
    names = NAMES[:-1] + ["something_else"]
    with pytest.raises(ChannelLayoutError, match="current or a voltage"):
        apply_sparsity_transform(data, _cfg(current_loss=True), names)


def test_name_count_must_match_channels(data):
    with pytest.raises(ChannelLayoutError, match="47 feature names for 48 channels"):
        apply_sparsity_transform(data, _cfg(), NAMES[:-1])


@pytest.mark.parametrize("relay", range(1, 9))
def test_relay_failure_zeroes_one_relay_block(data, relay):
    out = simulate_protective_relay_failure(data.copy(), _cfg(relay_failure_ids=[relay]))
    assert _zeroed_channels(out) == list(range((relay - 1) * 6, relay * 6))


@pytest.mark.parametrize("bus", [1, 2, 3])
def test_bus_failure_zeroes_connected_relays(data, bus):
    out = simulate_bus_failure(data.copy(), _cfg(bus_failure_id=bus))
    assert _zeroed_channels(out) == _channels(range(6), relays=BUS_TO_RELAY_MAPPING[bus])


def test_invalid_bus_raises(data):
    with pytest.raises(ValueError, match="Invalid bus ID"):
        simulate_bus_failure(data.copy(), _cfg(bus_failure_id=4))


@pytest.mark.parametrize("phase, idx", [("A", 0), ("B", 1), ("C", 2)])
def test_phase_failure_with_both_flags_drops_whole_phase(data, phase, idx):
    # Phase p is current L(p+1) at offset idx and voltage L(p+1) at offset idx + 3
    cfg = _cfg(phase_failure_id=phase, voltage_loss=True, current_loss=True)
    out = apply_sparsity_transform(data, cfg, NAMES)[0].reshape(data.shape)
    assert _zeroed_channels(out) == _channels([idx, idx + 3])


def test_phase_failure_with_voltage_flag_drops_only_that_voltage(data):
    cfg = _cfg(phase_failure_id="B", voltage_loss=True)
    out = apply_sparsity_transform(data, cfg, NAMES)[0].reshape(data.shape)
    assert _zeroed_channels(out) == _channels([4])  # vol_L2 of every relay


def test_phase_failure_without_flags_is_noop(data):
    out = simulate_phase_failure(data.copy(), _cfg(phase_failure_id="A"))
    assert np.array_equal(out, data)


def test_phase_failure_skips_global_masks(data):
    cfg = _cfg(phase_failure_id="B", voltage_loss=True)
    assert np.array_equal(apply_voltage_only_mask(data.copy(), cfg), data)


def test_block_zeroing_zeros_expected_timesteps(data):
    # 0.005 s * 1000 Hz = 5 timesteps, starting at int(20 * 0.1) = 2
    out = apply_block_zeroing_across_timesteps(data.copy(), _cfg(zeroing_duration_s=0.005))
    assert np.where(np.all(out == 0, axis=(0, 2)))[0].tolist() == [2, 3, 4, 5, 6]


def test_block_zeroing_too_long_raises(data):
    with pytest.raises(ValueError, match="exceeds available timesteps"):
        apply_block_zeroing_across_timesteps(data.copy(), _cfg(zeroing_duration_s=1.0))


def test_downsampling_keeps_every_nth_sample(data):
    out = downsample_data(data.copy(), _cfg(downsampling_factor=4))
    assert np.array_equal(out, data[:, ::4, :])


def test_downsampling_must_divide_window(data):
    with pytest.raises(ValueError, match="divisible"):
        downsample_data(data.copy(), _cfg(downsampling_factor=3))


def test_invalid_config_returns_empty(data):
    flat, shape = apply_sparsity_transform(data, _cfg(downsampling_factor=3))
    assert flat.size == 0 and shape == (0, 0, 0)


def test_paper_downsampling_factors_divide_320_sample_windows():
    windows = np.ones((1, 320, N_FEATURES))
    for factor in (2, 4, 8, 16, 32, 64):
        flat, shape = apply_sparsity_transform(windows, _cfg(downsampling_factor=factor))
        assert shape == (1, 320 // factor, N_FEATURES)


@pytest.mark.parametrize(
    "overrides, tag",
    [
        ({}, "baseline"),
        ({"downsampling_factor": 16}, "ds16"),
        # One quantity masked: tagged with the mask version, so windows built with the
        # old (swapped) masks are never reused
        ({"voltage_loss": True}, "vloss-m2"),
        ({"current_loss": True}, "closs-m2"),
        ({"phase_failure_id": "C", "current_loss": True}, "phaseC-closs-m2"),
        ({"relay_failure_ids": [3]}, "relay3"),
        ({"bus_failure_id": 2}, "bus2"),
        (
            {"phase_failure_id": "A", "voltage_loss": True, "current_loss": True},
            "phaseA-vloss-closs",
        ),
        ({"zeroing_duration_s": 0.015}, "zero15ms"),
    ],
)
def test_sparsity_tag(overrides, tag):
    assert sparsity_tag(_cfg(**overrides)) == tag
