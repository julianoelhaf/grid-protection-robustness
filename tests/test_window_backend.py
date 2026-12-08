"""Behavioral checks for the optional shared slicer and the published targets."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir

from fcl_robustness.data import create_windows as dpsp
from grid_protection_robustness.jobs import publish_json
from grid_protection_robustness.run_matrix import parameters
from grid_protection_robustness.window_backend import backend_binding, gridwaveforms_slicer
from grid_protection_robustness.window_parity import compare_eusipco_waveforms, compare_waveforms
from sparse_fault_detect.data import create_windows as eusipco

RATE = 6400
EPS = 0.001


@pytest.fixture
def recording():
    names = [f"Bus_1_Line_01_02A_{quantity}_L{phase}_{unit}"
             for quantity, unit in (("cur", "A"), ("vol", "V"))
             for phase in (1, 2, 3)]
    samples = np.arange(1, RATE + 1)
    frame = pd.DataFrame(samples[:, None] * 10 + np.arange(1, 7), columns=names)
    frame.insert(0, "timestamp", samples / RATE)
    return frame


def label(onset):
    return pd.Series({
        "t_evnt_start": onset, "t_evnt_end": 0.6, "fault_target": "Line_1_2_a",
        "sc_location": 40.0, "phase_select": 0, "sc_type": 0, "fault_resistance": 0.1,
    })


@pytest.mark.parametrize("module", [eusipco, dpsp])
@pytest.mark.parametrize("duration", [10, 20, 30, 40, 50])
@pytest.mark.parametrize("onset, first, last", [(0.25, 1088, 2112), (0.25001, 1089, 2112),
                                                (0.0006, 1, 515)])
def test_published_geometry_and_targets(recording, module, duration, onset, first, last):
    pytest.importorskip("gridwaveforms")
    record = label(onset)
    config = parameters(duration)
    shared = gridwaveforms_slicer(config)
    actual, targets = module.extract_windows_from_dataframe(
        recording, record, 17, config, slice_episode=shared
    )
    width = duration * 64 // 10
    starts = np.arange(first, last - width + 2, 32)
    rows = starts[:, None] + np.arange(width)
    expected = rows[:, :, None] * 10 + np.arange(1, 7)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(targets["start_time"], starts / RATE)
    np.testing.assert_array_equal(targets["fault"],
                                  (starts / RATE < onset - EPS) & (rows[:, -1] / RATE > onset + EPS))
    assert targets["sample_id"].eq(17).all()
    assert recording.columns[0] == "timestamp"


@pytest.mark.parametrize("module", [eusipco, dpsp])
def test_rounded_published_timestamps_preserve_legacy_window_start(recording, module):
    pytest.importorskip("gridwaveforms")
    # Model the six-decimal time axis and onset of PROTECT-90 episode 5309.
    recording["timestamp"] = recording["timestamp"].round(6)
    record = label(0.316250002340377)
    config = parameters(50)
    legacy, legacy_labels = module.extract_windows_from_dataframe(recording, record, 5309, config)
    shared, shared_labels = module.extract_windows_from_dataframe(
        recording, record, 5309, config, slice_episode=gridwaveforms_slicer(config)
    )
    assert legacy_labels["start_time"].iat[0] == 0.236406
    pd.testing.assert_frame_equal(legacy_labels, shared_labels, check_exact=True)
    np.testing.assert_array_equal(legacy, shared)


def test_modern_onset_status_must_not_replace_legacy_target(recording):
    pytest.importorskip("gridwaveforms")
    from gridwaveforms.windows_helper import create_episode_labels, label_episode_windows_to_df

    config = parameters(10)
    config.dataset.event_start_column = "t_evnt_start"
    config.dataset.topology = "hv_double_line_90kv"
    config.dataset.duration = 1.0
    record = label(0.0006)
    _, legacy = eusipco.extract_windows_from_dataframe(
        recording, record, 17, config, slice_episode=gridwaveforms_slicer(config)
    )
    modern = label_episode_windows_to_df(
        create_episode_labels(record, 17, config), legacy["start_time"], 0.010, config
    )
    assert modern.iloc[0]["status"] == "fault_start"
    assert legacy.iloc[0]["fault"] == 0


@pytest.mark.parametrize("module", [eusipco, dpsp])
def test_strict_onset_margin(module):
    onset = 0.125
    for start, end in ((onset - EPS, onset + 0.01), (onset - 0.01, onset + EPS)):
        assert module.assign_window_labels(pd.DataFrame({"timestamp": [start, end]}),
                                           onset, 0.5) == 0
    assert module.assign_window_labels(
        pd.DataFrame({"timestamp": [onset - EPS - 1e-6, onset + EPS + 1e-6]}), onset, 0.5
    ) == 1


def test_dpsp_masks_voltage_after_shared_slicing(recording):
    pytest.importorskip("gridwaveforms")
    import fcl_robustness.hydra_config as config_package

    with initialize_config_dir(config_dir=str(Path(config_package.__file__).parent), version_base=None):
        config = compose(config_name="main-config", overrides=["+experiment=voltage_loss"])
    labels = pd.DataFrame([label(0.25)], index=[17])
    actual, targets = dpsp.extract_and_label_windows(
        [recording], [17], labels, config, slice_episode=gridwaveforms_slicer(config)
    )
    rows = np.arange(1088, 2112 - 320 + 2, 32)[:, None] + np.arange(320)
    assert actual.shape == (len(rows), 320 * 6)
    actual = actual.reshape(len(rows), 320, 6)
    np.testing.assert_array_equal(actual[:, :, :3], rows[:, :, None] * 10 + np.arange(1, 4))
    assert not actual[:, :, 3:].any()
    assert set(targets[:, 5]) == {17}


def test_backend_binding_preserves_legacy_receipt_and_rejects_mixing(tmp_path, monkeypatch):
    from grid_protection_robustness import window_backend

    manifest = tmp_path / "run.json"
    assert backend_binding(manifest, "legacy") == {}
    monkeypatch.setattr(window_backend, "require_gridwaveforms", lambda: None)
    candidate = backend_binding(manifest, "gridwaveforms")
    publish_json(manifest, candidate)
    assert backend_binding(manifest, None) == candidate
    with pytest.raises(ValueError, match="Run is bound to the gridwaveforms window backend"):
        publish_json(manifest, backend_binding(manifest, "legacy"))


def test_comparator_reports_first_displaced_window():
    source = np.arange(12, dtype=np.float32).reshape(3, 2, 2)
    labels = pd.DataFrame({"sample_id": [3, 4, 5], "start_time": [0.1, 0.2, 0.3]})
    altered = source.copy()
    altered[1] = altered[1, :, ::-1]
    with pytest.raises(ValueError, match="3 waveform rows for 2 label rows"):
        compare_waveforms(source, altered, labels.iloc[:2], "eusipco")
    with pytest.raises(ValueError, match="row 1, episode 4, start_time 0.2"):
        compare_waveforms(source, altered, labels, "eusipco")


def test_eusipco_comparator_accounts_for_preallocated_capacity():
    source = np.arange(12, dtype=np.float32).reshape(3, 2, 2)
    labels = pd.DataFrame({"sample_id": [3, 4], "start_time": [0.1, 0.2]})
    candidate = source.copy()
    candidate[2] = 0  # The fitter never consumes this row.
    compare_eusipco_waveforms(source, candidate, labels, "eusipco")
    with pytest.raises(ValueError, match="capacity or dtype differs"):
        compare_eusipco_waveforms(source, candidate[:2], labels, "eusipco")


def test_eusipco_gridwaveforms_channel_masks_match_published_positions():
    pytest.importorskip("gridwaveforms")
    from grid_protection_robustness import run_matrix

    names = protect90_channels()
    windows = np.arange(1, 3 * 128 * 48 + 1, dtype=np.float32).reshape(3, 128, 48)
    matrix = pd.read_csv(Path(run_matrix.REFERENCE) / "matrix.csv", dtype={"value": str})
    cases = matrix.loc[matrix.window_ms.eq(20), ["condition", "value"]].drop_duplicates()
    mapping = {str(bus): indices for bus, indices in run_matrix.relay_buses(names).items()}
    for condition, value in cases.itertuples(index=False, name=None):
        expected = run_matrix.masked(windows, condition, value, parameters(20), mapping)
        actual = run_matrix.masked(windows, condition, value, parameters(20), mapping, channels=names)
        np.testing.assert_array_equal(actual, expected, err_msg=f"EUSIPCO {condition} {value}")


def protect90_channels():
    relays = ((1, 1, 2), (2, 1, 2), (2, 2, 3), (3, 2, 3))
    return [
        f"Bus_{bus}_Line_{left:02d}_{right:02d}{circuit}_{quantity}_L{phase}_{unit}"
        for bus, left, right in relays
        for circuit in "AB"
        for quantity, unit in (("cur", "A"), ("vol", "V"))
        for phase in (1, 2, 3)
    ]


def test_dpsp_gridwaveforms_channel_masks_match_all_published_conditions():
    pytest.importorskip("gridwaveforms")
    import fcl_robustness.hydra_config as config_package
    from fcl_robustness.data_sparsity import apply_sparsity_transform
    from grid_protection_robustness.dpsp import protocol

    names = protect90_channels()
    windows = np.arange(1, 3 * 320 * 48 + 1, dtype=np.float32).reshape(3, 320, 48)
    with initialize_config_dir(config_dir=str(Path(config_package.__file__).parent), version_base=None):
        for condition in protocol("CONDITIONS"):
            config = compose(config_name="main-config", overrides=condition["overrides"])
            expected, expected_shape = apply_sparsity_transform(windows, config, names)
            actual, actual_shape = apply_sparsity_transform(
                windows, config, names, window_backend="gridwaveforms"
            )
            assert actual_shape == expected_shape
            np.testing.assert_array_equal(actual, expected, err_msg=condition["tag"])
