"""Compare both published window consumers against the pinned GridWaveforms selector."""

from math import ceil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir

from fcl_robustness import hydra_config
from fcl_robustness.data import create_windows as dpsp
from grid_protection_robustness import dpsp as dpsp_protocol
from grid_protection_robustness.run_matrix import REFERENCE, RATE, episode_folds, parameters, relay_buses
from gridwaveforms.constants import TIME_OUTPUT_NAME
from gridwaveforms.windows_helper import create_sliding_windows
from sparse_fault_detect.data import create_windows as eusipco

WINDOWS = sorted(pd.read_csv(REFERENCE / "matrix.csv").window_ms.unique())
CONDITIONS = dpsp_protocol.protocol("CONDITIONS")
ONSETS = (0.25, 0.25001, 0.316250002340377, np.nextafter(0.25, -np.inf),
          np.nextafter(0.25, np.inf))
RELAYS = (
    "Bus_1_Line_01_02A", "Bus_1_Line_01_02B",
    "Bus_2_Line_01_02A", "Bus_2_Line_01_02B", "Bus_2_Line_02_03A", "Bus_2_Line_02_03B",
    "Bus_3_Line_02_03A", "Bus_3_Line_02_03B",
)
CHANNELS = [
    f"{relay}_{quantity}_L{phase}_{unit}"
    for relay in RELAYS
    for quantity, unit in (("cur", "A"), ("vol", "V"))
    for phase in (1, 2, 3)
]


def recording():
    rows = np.arange(1, RATE + 1)
    frame = pd.DataFrame((rows[:, None] * 64 + np.arange(48)).astype("float32"), columns=CHANNELS)
    # Model the six-decimal time base in the released recordings.
    frame.insert(0, "timestamp", np.round(rows / RATE, 6))
    return frame


def label(onset):
    return {"t_evnt_start": onset, "t_evnt_end": 0.6, "fault_target": "Line_1_2_a",
            "sc_location": 40.0, "phase_select": 0, "sc_type": 0, "fault_resistance": 0.1}


def select(frame, event, config, module, crop="recorded_timestamps"):
    geometry = config.window_extraction
    rate = config.dataset.sampling_frequency
    dt = geometry.time_diff if module is eusipco else 1 / rate
    width = ceil(geometry.window_length / dt)
    stride = ceil(geometry.step_length_seconds / dt)
    if width <= stride:
        stride = width // 2
        if module is eusipco:
            stride = max(1, stride)
    if stride < 1:
        raise ValueError("The reference stride must advance")

    settings = SimpleNamespace(
        dataset=SimpleNamespace(sampling_frequency=rate, event_start_column="t_evnt_start"),
        window_extraction=SimpleNamespace(
            window_length=width / rate,
            step_length_seconds=stride / rate,
            period_of_interest=geometry.period_of_interest,
            alignment="interval_start",
            crop_boundary=crop,
        ),
    )
    source = frame.rename(columns={"timestamp": TIME_OUTPUT_NAME})
    return [window.rename(columns={TIME_OUTPUT_NAME: "timestamp"})
            for window in create_sliding_windows(source, event, settings)]


def compare_array(expected, actual, *, context):
    assert actual.shape == expected.shape, context
    assert actual.dtype == expected.dtype, context
    np.testing.assert_array_equal(actual, expected, err_msg=context)


def compare_selector(module, frame, event, config, context):
    legacy = module.create_sliding_windows(frame.copy(), event, config)
    candidate = select(frame.copy(), event, config, module)
    assert legacy, context
    assert len(legacy) == len(candidate), f"{context}: window count"
    source_times = frame.timestamp.to_numpy()
    for window, (expected, actual) in enumerate(zip(legacy, candidate)):
        key = f"{context}, window {window}"
        assert list(actual.columns) == list(expected.columns) == ["timestamp", *CHANNELS], key
        expected_rows = np.searchsorted(source_times, expected.timestamp.to_numpy())
        actual_rows = np.searchsorted(source_times, actual.timestamp.to_numpy())
        compare_array(expected_rows, actual_rows, context=f"{key}: source rows")
        compare_array(expected[CHANNELS].to_numpy(), actual[CHANNELS].to_numpy(),
                      context=f"{key}: waveforms")
    return candidate


@pytest.fixture(scope="module")
def eusipco_labels():
    # Two synthetic episodes per fold, with the same label family in every fold.
    return pd.DataFrame([label(onset) for onset in ONSETS * 2], index=range(100, 110))


@pytest.mark.parametrize("window_ms", WINDOWS)
def test_eusipco_windows(monkeypatch, eusipco_labels, window_ms):
    config = parameters(window_ms)
    frame = recording()
    def extract():
        results = [eusipco.extract_windows_from_dataframe(frame.copy(), event, episode, config)
                   for episode, event in eusipco_labels.iterrows()]
        return np.concatenate([x for x, _ in results]).astype("float32"), pd.concat(
            [y for _, y in results], ignore_index=True
        )

    assert sum(map(len, relay_buses(CHANNELS).values())) == 8
    reference_x, reference_y = extract()
    folds = episode_folds(eusipco_labels)
    assert set(folds) == set(range(1, 6))
    reference_y["fold"] = reference_y.sample_id.map(folds)
    assert set(reference_y.fault) == {0, 1}
    with monkeypatch.context() as patch:
        legacy = eusipco.create_sliding_windows

        def candidate(dataframe, labels_series, config):
            return select(dataframe, labels_series, config, eusipco)

        for episode, event in eusipco_labels.iterrows():
            compare_selector(eusipco, frame, event, config, f"EUSIPCO {window_ms} ms, episode {episode}")
        patch.setattr(eusipco, "create_sliding_windows", candidate)
        actual_x, actual_y = extract()
    assert eusipco.create_sliding_windows is legacy
    actual_y["fold"] = actual_y.sample_id.map(folds)
    compare_array(reference_x, actual_x, context=f"EUSIPCO {window_ms} ms")
    pd.testing.assert_frame_equal(actual_y, reference_y, check_exact=True)


@pytest.fixture(scope="module")
def dpsp_folds():
    saved = pd.read_csv(dpsp_protocol.PROTOCOL / "episode_folds.csv")
    return saved.groupby("fold", sort=True).head(1).set_index("episode_id").fold


@pytest.mark.parametrize("condition", CONDITIONS, ids=lambda c: c["tag"])
def test_dpsp_condition(monkeypatch, dpsp_folds, condition):
    config_dir = str(Path(hydra_config.__file__).parent)
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        config = compose(config_name="main-config", overrides=condition["overrides"])
    assert dpsp.sparsity_tag(config) == condition["tag"]

    ids = list(dpsp_folds.index)
    labels = pd.DataFrame([label(onset) for onset in ONSETS], index=ids)

    def extract():
        x, target_rows = dpsp.extract_and_label_windows(
            [recording() for _ in ids], ids, labels.copy(), config
        )
        y = pd.DataFrame(target_rows, columns=dpsp.LABEL_COLUMNS)
        y["fold"] = y.sample_id.map(dpsp_folds)
        return x, y

    expected_x, expected_y = extract()
    assert set(expected_y.fault) == {0, 1}
    assert set(expected_y["fold"]) == set(range(1, 6))
    for episode, event in labels.iterrows():
        compare_selector(dpsp, recording(), event, config,
                         f"DPSP {condition['tag']}, episode {episode}")

    with monkeypatch.context() as patch:
        def candidate(dataframe, labels_series, config):
            return select(dataframe, labels_series, config, dpsp)

        patch.setattr(dpsp, "create_sliding_windows", candidate)
        actual_x, actual_y = extract()
    compare_array(expected_x, actual_x, context=f"DPSP {condition['tag']} after perturbation")
    pd.testing.assert_frame_equal(actual_y, expected_y, check_exact=True)


def test_fitted_grid_can_shift_the_first_source_row():
    frame = recording()
    event = pd.Series(label(0.316250002340377))
    config = parameters(50)
    expected = eusipco.create_sliding_windows(frame.copy(), event, config)[0]
    fitted = select(frame.copy(), event, config, eusipco, crop="fitted_grid")[0]
    recorded = select(frame.copy(), event, config, eusipco)[0]
    assert expected.timestamp.iat[0] == 0.236406
    assert fitted.timestamp.iat[0] == 0.23625
    pd.testing.assert_frame_equal(recorded, expected, check_exact=True)


@pytest.mark.parametrize("module", [eusipco, dpsp], ids=["eusipco", "dpsp"])
def test_fractional_width_and_overlap_fallback(module):
    config = parameters(10)
    config.window_extraction.window_length = 5.2 / RATE
    config.window_extraction.step_length_seconds = 8.2 / RATE
    windows = compare_selector(module, recording(), pd.Series(label(0.25)), config,
                               "fractional width and overlap fallback")
    assert len(windows[0]) == 6
    assert windows[1][CHANNELS[0]].iat[0] - windows[0][CHANNELS[0]].iat[0] == 3 * 64


def test_eusipco_candidate_preserves_channel_order_rejection(monkeypatch):
    frame = recording()
    bad = frame[["timestamp", CHANNELS[1], CHANNELS[0], *CHANNELS[2:]]]
    config = parameters(10)
    event = pd.Series(label(0.25))
    with pytest.raises(ValueError, match="expected each relay"):
        eusipco.extract_windows_from_dataframe(bad.copy(), event, 100, config)
    with monkeypatch.context() as patch:
        def candidate(dataframe, labels_series, config):
            pytest.fail("the benchmark must reject channel order before calling the slicer")

        patch.setattr(eusipco, "create_sliding_windows", candidate)
        with pytest.raises(ValueError, match="expected each relay"):
            eusipco.extract_windows_from_dataframe(bad.copy(), event, 100, config)


def test_dpsp_candidate_preserves_batch_channel_order_rejection(monkeypatch):
    frame = recording()
    bad = frame[["timestamp", *CHANNELS[6:12], *CHANNELS[:6], *CHANNELS[12:]]]
    labels = pd.DataFrame([label(0.25), label(0.25001)], index=[100, 101])
    config_dir = str(Path(hydra_config.__file__).parent)
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        config = compose(config_name="main-config")

    def extract():
        return dpsp.extract_and_label_windows([frame.copy(), bad.copy()], [100, 101], labels, config)

    with pytest.raises(dpsp.ChannelLayoutError, match="different channel order"):
        extract()
    with monkeypatch.context() as patch:
        def candidate(dataframe, labels_series, config):
            return select(dataframe, labels_series, config, dpsp)

        patch.setattr(dpsp, "create_sliding_windows", candidate)
        with pytest.raises(dpsp.ChannelLayoutError, match="different channel order"):
            extract()
