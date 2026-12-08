"""Compare both published window consumers against the pinned GridWaveforms selector."""

import shutil
from math import ceil
from importlib.metadata import entry_points
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from sklearn.model_selection import GroupKFold

from fcl_robustness import hydra_config
from fcl_robustness.data import create_windows as dpsp
from grid_protection_robustness import audit, execution, run_matrix
from grid_protection_robustness import dpsp as dpsp_protocol
from grid_protection_robustness.jobs import read_json
from grid_protection_robustness import window_backend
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


def eusipco_candidate(dataframe, labels_series, config):
    return select(dataframe, labels_series, config, eusipco)


def dpsp_candidate(dataframe, labels_series, config):
    return select(dataframe, labels_series, config, dpsp)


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

        for episode, event in eusipco_labels.iterrows():
            compare_selector(eusipco, frame, event, config, f"EUSIPCO {window_ms} ms, episode {episode}")
        patch.setattr(eusipco, "create_sliding_windows", eusipco_candidate)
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
        patch.setattr(dpsp, "create_sliding_windows", dpsp_candidate)
        actual_x, actual_y = extract()
    compare_array(expected_x, actual_x, context=f"DPSP {condition['tag']} after perturbation")
    pd.testing.assert_frame_equal(actual_y, expected_y, check_exact=True)


@pytest.mark.parametrize("module", [eusipco, dpsp], ids=["eusipco", "dpsp"])
def test_fitted_grid_can_shift_the_first_source_row(module):
    frame = recording()
    event = pd.Series(label(0.316250002340377))
    config = parameters(50)
    expected = module.create_sliding_windows(frame.copy(), event, config)[0]
    fitted = select(frame.copy(), event, config, module, crop="fitted_grid")[0]
    recorded = select(frame.copy(), event, config, module)[0]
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
        patch.setattr(dpsp, "create_sliding_windows", dpsp_candidate)
        with pytest.raises(dpsp.ChannelLayoutError, match="different channel order"):
            extract()

EPISODE_OFFSET = 2 ** 19


@pytest.fixture
def prepared_fixture(tmp_path, eusipco_labels):
    data = tmp_path / "input"
    samples = data / dpsp_protocol.WAVEFORMS
    samples.mkdir(parents=True)
    label_file = data / run_matrix.LABEL_FILE
    labels = eusipco_labels.assign(sc_location=np.linspace(10, 90, len(eusipco_labels)))
    labels.rename_axis("sample_id").to_csv(label_file)
    folds = episode_folds(labels).rename("fold")
    receipts = labels[["sc_type", "fault_target"]].join(folds).rename_axis("episode_id")
    episode_codes = {}
    for code, episode in enumerate(receipts.index, 1):
        episode_codes[episode] = code
        frame = recording()
        frame[CHANNELS] += np.float32(code * EPISODE_OFFSET)
        path = samples / f"{episode}_sample_{dpsp_protocol.TOPOLOGY}.pkl"
        frame.rename(columns={"timestamp": "time_s"}).to_pickle(path)
        receipts.loc[episode, "waveform_sha256"] = run_matrix.digest(path)
    return data, receipts, episode_codes


def assert_episode_rows(x, rows, episode_codes):
    first_channel = x.reshape(len(x), -1)[:, 0]
    np.testing.assert_array_equal(
        (first_channel // EPISODE_OFFSET).astype(int),
        rows.sample_id.map(episode_codes).to_numpy(),
    )


def eusipco_fixture_protocol(monkeypatch, tmp_path, data, receipts):
    reference = tmp_path / "reference"
    reference.mkdir()
    receipts.to_csv(reference / "episode_folds.csv")
    receipts.index.to_frame(index=False).to_csv(reference / "smoke_episodes.csv", index=False)
    protocol = {**run_matrix.PROTOCOL,
                "labels_md5": run_matrix.digest(data / run_matrix.LABEL_FILE, "md5")}
    monkeypatch.setattr(run_matrix, "PROTOCOL", protocol)
    monkeypatch.setattr(run_matrix, "LABEL_COUNTS", receipts.sc_type.value_counts().to_dict())
    monkeypatch.setattr(run_matrix, "REFERENCE", reference)
    monkeypatch.setattr(execution, "PROTOCOL", protocol)
    monkeypatch.setattr(execution, "REFERENCE", reference)
    monkeypatch.setattr(audit, "PROTOCOL_DIR", reference)


def test_eusipco_prepare_and_reopen(monkeypatch, tmp_path, prepared_fixture):
    data, receipts, episode_codes = prepared_fixture
    eusipco_fixture_protocol(monkeypatch, tmp_path, data, receipts)
    samples = tmp_path / "eusipco-samples"
    samples.mkdir()
    for episode in receipts.index:
        original = data / dpsp_protocol.WAVEFORMS / f"{episode}_sample_{dpsp_protocol.TOPOLOGY}.pkl"
        (samples / f"{episode}.pkl").hardlink_to(original)

    def prepare(name):
        cache = execution.prepare_case_inputs(
            tmp_path / name, data, 20, smoke=True, sample_dir=samples, window_backend="legacy"
        )
        metadata = read_json(cache / "meta.json")
        # Match fit_case's consumed slice and audit the serialized row map.
        x = np.load(cache / "x.npy", mmap_mode="r")[:metadata["rows"]]
        rows = audit.read_rows(cache / "windows.csv", smoke=True)
        assert_episode_rows(x, rows, episode_codes)
        assert set(rows.fold) == set(range(1, 6))
        assert metadata["names"] == CHANNELS
        return x, rows, metadata

    expected_x, expected_y, expected_meta = prepare("eusipco-legacy")
    monkeypatch.setattr(eusipco, "create_sliding_windows", eusipco_candidate)
    actual_x, actual_y, actual_meta = prepare("eusipco-gridwaveforms")
    compare_array(expected_x, actual_x, context="EUSIPCO prepared cache")
    pd.testing.assert_frame_equal(actual_y, expected_y, check_exact=True)
    assert actual_meta == expected_meta


@pytest.mark.parametrize("task", ["fc", "fl"])
def test_dpsp_prepare_and_reopen(monkeypatch, tmp_path, prepared_fixture, task):
    from fcl_robustness.models.run_model import get_sample_ids_and_fault_targets

    data, _, episode_codes = prepared_fixture
    condition = CONDITIONS[0]
    assert condition["tag"] == "baseline"
    config_dir = str(Path(hydra_config.__file__).parent)

    def stage_fixture(source, destination, smoke):
        assert smoke
        shutil.copytree(source, destination, dirs_exist_ok=True)

    def launch_builder(module, work, args):
        # Keep the installed Hydra builder in process so only the slicer is substituted.
        assert module == "fcl_robustness.data.create_windows"
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            config = compose(config_name="main-config", overrides=[*args, "batch_size=3"])
        dpsp.create_windows(config)

    monkeypatch.setattr(dpsp_protocol, "stage_data", stage_fixture)
    monkeypatch.setattr(dpsp_protocol, "launch", launch_builder)

    def prepare(name):
        run = tmp_path / name
        dpsp_protocol.prepare(run, data, condition, smoke=True, window_backend="legacy")
        dpsp_protocol.check_cache(run, condition)
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            config = compose(config_name="main-config", overrides=[
                f"task={task}", f"dataset.dataset_directory={run}",
                f"window_extraction.windows_local_dir={run / 'windows'}",
            ])
        x, rows, _ = dpsp.load_windows_and_labels(config)
        assert_episode_rows(x, rows, episode_codes)
        if task == "fl":
            assert rows.fault.eq(1).all()
        else:
            assert set(rows.fault) == {0, 1}
        groups, target = get_sample_ids_and_fault_targets(rows, config)
        splits = list(GroupKFold(n_splits=config.training.n_splits).split(
            x, target, groups=groups
        ))
        for train, test in splits:
            assert set(groups[train]).isdisjoint(groups[test])
        return x, rows, target, splits

    expected_x, expected_y, expected_target, expected_folds = prepare("dpsp-legacy")
    monkeypatch.setattr(dpsp, "create_sliding_windows", dpsp_candidate)
    actual_x, actual_y, actual_target, actual_folds = prepare("dpsp-gridwaveforms")
    compare_array(expected_x, actual_x, context=f"DPSP {task} prepared cache")
    pd.testing.assert_frame_equal(actual_y, expected_y, check_exact=True)
    compare_array(expected_target, actual_target, context=f"DPSP {task} model targets")
    assert len(expected_folds) == len(actual_folds) == 5
    for fold, ((expected_train, expected_test), (actual_train, actual_test)) in enumerate(
        zip(expected_folds, actual_folds), 1
    ):
        compare_array(expected_train, actual_train, context=f"DPSP {task} fold {fold} train rows")
        compare_array(expected_test, actual_test, context=f"DPSP {task} fold {fold} test rows")

@pytest.mark.parametrize("study", ["eusipco", "dpsp"])
def test_installed_cli_uses_gridwaveforms_only_as_the_fresh_run_default(
    monkeypatch, tmp_path, prepared_fixture, capsys, study
):
    data, receipts, _ = prepared_fixture
    samples = data / dpsp_protocol.WAVEFORMS
    with ZipFile(data / f"{dpsp_protocol.WAVEFORMS}.zip", "w") as archive:
        for path in sorted(samples.glob("*.pkl")):
            archive.write(path, path.name)

    if study == "eusipco":
        eusipco_fixture_protocol(monkeypatch, tmp_path, data, receipts)
        # Exercise the real prepare/audit path while keeping this test about selection.
        monkeypatch.setattr(execution, "run_case", lambda *args, **kwargs: None)
        manifest_name = "run.json"
        cache_path = Path("smoke-cache/20")
        cache_files = ("x.npy", "windows.csv", "meta.json")
    else:
        protocol_dir = tmp_path / "dpsp-protocol"
        shutil.copytree(dpsp_protocol.PROTOCOL, protocol_dir)
        receipts.to_csv(protocol_dir / "episode_folds.csv")
        provenance = protocol_dir / "provenance.json"
        document = read_json(provenance)
        document["input"]["labels_sha256"] = run_matrix.digest(data / dpsp_protocol.LABELS)
        provenance.write_text(json.dumps(document))
        monkeypatch.setattr(dpsp_protocol, "PROTOCOL", protocol_dir)
        monkeypatch.setattr(dpsp_protocol, "fit", lambda *args, **kwargs: None)
        manifest_name = "dpsp-run.json"
        cache_path = Path("windows/baseline")
        cache_files = tuple(f"{axis}_{dpsp_protocol.SUFFIX}" for axis in ("X", "y"))

    command, = entry_points(group="console_scripts", name="grid-protection-robustness")
    invoke = command.load()

    def run(root, *args):
        monkeypatch.setattr(sys, "argv", [
            command.name, study, "smoke", "--data", str(data), "--run", str(root), *args,
        ])
        invoke()

    implicit, explicit, legacy = (tmp_path / name for name in ("default", "explicit", "legacy"))
    run(implicit)
    run(explicit, "--window-backend", "gridwaveforms")
    run(legacy, "--window-backend", "legacy")

    expected = {"name": "gridwaveforms", "revision": window_backend.GRIDWAVEFORMS_REVISION}
    assert read_json(implicit / manifest_name)["window_backend"] == expected
    assert read_json(explicit / manifest_name)["window_backend"] == expected
    assert "window_backend" not in read_json(legacy / manifest_name)
    for name in cache_files:
        hashes = {run_matrix.digest(root / cache_path / name) for root in (implicit, explicit, legacy)}
        assert len(hashes) == 1, name

    for root, other in ((legacy, "gridwaveforms"), (implicit, "legacy")):
        old_manifest = (root / manifest_name).read_bytes()
        run(root)
        with pytest.raises(SystemExit) as exc:
            run(root, "--window-backend", other)
        assert exc.value.code == 1
        assert "Run is bound to the " in capsys.readouterr().err
        assert (root / manifest_name).read_bytes() == old_manifest


@pytest.mark.parametrize("study", ["eusipco", "dpsp"])
def test_installed_cli_missing_gridwaveforms_creates_no_run(monkeypatch, tmp_path, capsys, study):
    def missing(_):
        raise window_backend.PackageNotFoundError("gridwaveforms")

    monkeypatch.setattr(window_backend, "distribution", missing)
    command, = entry_points(group="console_scripts", name="grid-protection-robustness")
    root = tmp_path / "new-run"
    monkeypatch.setattr(sys, "argv", [
        command.name, study, "smoke", "--data", str(tmp_path), "--run", str(root),
    ])
    with pytest.raises(SystemExit) as exc:
        command.load()()
    assert exc.value.code == 1
    assert window_backend.GRIDWAVEFORMS_REQUIREMENT in capsys.readouterr().err
    assert not root.exists()
