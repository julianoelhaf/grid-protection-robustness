"""PROTECT-90 recipe regressions exercised against the installed replay package."""

import importlib.util
import json
from pathlib import Path
import pickle
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from gridwaveforms import sidecars_for
from gridwaveforms.io.feature_meta import build_channels_descriptor, save_feature_metadata
from gridwaveforms.windows.manifest import feature_hash_from_meta

from grid_protection_stress.inputs import file_sha256
from grid_protection_stress.stressors import waveform_sha256


def load_example(name):
    folder = Path(__file__).resolve().parents[2] / "examples" / "stress_replay"
    spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


recipe = load_example("prepare_protect90")
demo = load_example("make_demo")


@pytest.fixture
def partition(tmp_path):
    raw = tmp_path / "X_release.raw"
    files = sidecars_for(raw)
    folds = []
    scenarios = []
    labels = []
    windows = []
    recordings = {}
    for sample_id in range(8):
        kind = sample_id % 4
        fault = "Line_1_2_b" if kind in (0, 3) else "Line_2_3_a"
        start_tick = 640 + sample_id * 32
        recordings[sample_id] = pd.DataFrame({
            "time_s": (start_tick + np.arange(recipe.LAST + 1)) / recipe.RATE,
        })
        scenarios.append({
            "sample_id": sample_id,
            "fault_target": fault,
            "line_1_2_b_on": "False" if kind == 2 else "True",
            "t_evnt_start": (start_tick + recipe.ONSET - (1.25 if sample_id == 4 else 0.25)) / recipe.RATE,
            "t_evnt_end": (start_tick + recipe.LAST + (0 if kind == 3 else 32)) / recipe.RATE,
        })
        folds.append({"sample_id": sample_id, "fold": 2 if sample_id < 4 else 1})
        signal = demo.signal("required_trip" if kind in (0, 3) else "external_fault", sample_id)
        for index in range(recipe.WINDOWS):
            start = index * recipe.STRIDE
            offset = demo.ONSET - recipe.ONSET
            waveform = signal[start + offset:start + offset + recipe.LENGTH]
            windows.append(np.tile(waveform, (1, 8)))
            label = demo.label_row(sample_id, index, start + offset, "required_trip")
            label["window_start_time"] = (start_tick + start) / recipe.RATE
            label["y_fault_line"] = fault
            labels.append(label)
    waveforms = np.asarray(windows, dtype=np.float32)
    waveforms.tofile(raw)
    cubicles = [
        f"Bus_{bus}_Line_0{left}_0{left + 1}{circuit}"
        for left in (1, 2) for circuit in ("A", "B") for bus in (left, left + 1)
    ]
    names = [f"{cubicle}_{quantity}_L{phase}_{unit}" for cubicle in cubicles
             for quantity, unit in (("cur", "A"), ("vol", "V")) for phase in (1, 2, 3)]
    save_feature_metadata(raw, shape=waveforms.shape, dtype="float32", feature_names=names,
                          channels=build_channels_descriptor(names))
    files["manifest"].write_text(json.dumps({
        "status": "complete", "shape": dict(zip(("n", "l", "f"), waveforms.shape)),
        "feature_hash": feature_hash_from_meta(str(raw)),
        "config_fingerprint": {
            "topology": "hv_double_line_90kv", "sampling_frequency": recipe.RATE,
            "window_length": recipe.LENGTH / recipe.RATE,
            "step_length_seconds": recipe.STRIDE / recipe.RATE,
        },
    }))
    labels = pd.DataFrame(labels)
    labels.to_parquet(files["y"], index=False)
    scenarios = pd.DataFrame(scenarios)
    folds = pd.DataFrame(folds)
    scenario_path, fold_path = tmp_path / "release.csv", tmp_path / "folds.csv"
    # Preserve the exact CSV clearing timestamp of the endpoint case.
    scenarios.to_csv(scenario_path, index=False, float_format="%.17g")
    folds.to_csv(fold_path, index=False)
    archive = tmp_path / "release.zip"
    with ZipFile(archive, "w") as archive_file:
        for sample_id, recording in recordings.items():
            archive_file.writestr(f"{sample_id}_sample_hv_double_line_90kv.pkl", pickle.dumps(recording))
    return raw, scenario_path, fold_path, scenarios, folds, labels, archive


def test_episode_1710_uses_actual_recorded_sample_after_onset():
    # Episode 1710 starts at source tick 1871. The released clock is rounded
    # to microseconds and these are its neighboring onset timestamps.
    time = np.round((1871 + np.arange(recipe.LAST + 1)) / recipe.RATE, 6)
    time[511:513] = [0.372187, 0.372344]
    window_starts = time[::recipe.STRIDE][:recipe.WINDOWS].astype(np.float32)
    event = 0.372187661300647
    assert np.ceil((event - float(window_starts[0])) * recipe.RATE) == 511
    _, onset, _ = recipe.recorded_clock(time, window_starts, event, 1710)
    assert onset == 512
    assert onset - 16 == 496


def test_audit_labels_and_sample_clock(partition):
    _, _, _, scenarios, folds, labels, archive = partition
    audit = recipe.audit_episodes(scenarios, folds, labels, archive)
    assert audit.eligible.tolist() == [True, True, False, False] * 2
    assert audit.exclusion_reason.tolist() == ["", "", "out_of_service", "cleared_by_last_decision"] * 2
    assert audit.scenario.tolist() == ["required_trip", "external_fault", "external_fault", "required_trip"] * 2
    assert audit.split.tolist() == ["train"] * 4 + ["evaluation"] * 4
    assert audit.time_origin_s.iloc[0] == 0.1


def test_audit_uses_allowed_neighboring_recorded_sample(partition):
    _, _, _, scenarios, folds, labels, archive = partition
    before = recipe.audit_episodes(scenarios, folds, labels, archive)
    scenarios.loc[0, "t_evnt_start"] += 1 / recipe.RATE
    after = recipe.audit_episodes(scenarios, folds, labels, archive)
    assert before.onset_sample.iloc[0] == recipe.ONSET
    assert after.onset_sample.iloc[0] == recipe.ONSET + 1


@pytest.mark.parametrize(("damage", "error"), [
    ("duplicate", "unique integer sample IDs"),
    ("missing", "one valid assignment"),
    ("bad_fold", "one valid assignment"),
    ("bad_flag", "must use the release"),
    ("disconnected_fault", "out-of-service circuit"),
    ("unknown_line", "Unknown fault target"),
    ("wrong_line", "fault lines differ"),
    ("lost_window", "29 consecutive"),
    ("clock", "replay sample clock"),
    ("onset", "replay sample clock"),
])
def test_rejects_noncanonical_episode_data(partition, damage, error):
    _, _, _, scenarios, folds, labels, archive = partition
    if damage == "duplicate":
        scenarios.loc[1, "sample_id"] = 0
    elif damage == "missing":
        folds = folds.iloc[1:]
    elif damage == "bad_fold":
        folds.loc[0, "fold"] = 0
    elif damage == "bad_flag":
        scenarios.loc[0, "line_1_2_b_on"] = "yes"
    elif damage == "disconnected_fault":
        scenarios.loc[0, "line_1_2_b_on"] = "False"
    elif damage == "unknown_line":
        scenarios.loc[0, "fault_target"] = "unknown"
    elif damage == "wrong_line":
        labels.loc[0, "y_fault_line"] = "Line_2_3_a"
    elif damage == "lost_window":
        labels = labels.iloc[1:]
    elif damage == "clock":
        labels.loc[1, "window_start_time"] += 1 / recipe.RATE
    elif damage == "onset":
        scenarios.loc[0, "t_evnt_start"] += 2 / recipe.RATE
    with pytest.raises(ValueError, match=error):
        recipe.audit_episodes(scenarios, folds, labels, archive)


def prepare(partition, out):
    raw, csv, folds, _, _, labels, archive = partition
    recipe.prepare(raw, csv, archive, out, fold_path=folds, reference={
        "archive": file_sha256(archive), "scenarios": file_sha256(csv), "folds": file_sha256(folds),
        "x": file_sha256(raw), "ordered_labels": recipe.ordered_label_digest(labels),
    })


def replay(prepared, report):
    subprocess.run(
        [Path(sys.executable).with_name("grid-protection-stress"), "replay",
         "--plan", prepared / "plan.json", "--out", report],
        cwd=report.parent, check=True, capture_output=True, text=True,
    )
    return json.loads((report / "manifest.json").read_bytes())


def test_installed_replay_pairs_inputs_and_freezes_calibration(partition, tmp_path):
    raw, _, _, _, _, labels, _ = partition
    prepared, first, repeat = (tmp_path / name for name in ("prepared", "first", "repeat"))
    prepare(partition, prepared)
    baseline = replay(prepared, first)
    replay(prepared, repeat)
    for name in ("manifest.json", "episodes.csv", "summary.json"):
        assert (first / name).read_bytes() == (repeat / name).read_bytes()

    plan = json.loads((prepared / "plan.json").read_bytes())
    assert plan["deadline_samples"] == 128
    assert plan["stress"]["gap"] == {"start_sample": 496, "samples": 32}
    assert [row["onset_sample"] for row in plan["episodes"]] == [512, None, 511, None]
    assert [row["gap_start_sample"] for row in plan["episodes"]] == [496, 496, 495, 496]
    assert [channel["quantity"] for channel in baseline["channels"]] == ["I"] * 3 + ["V"] * 3
    rows = pd.read_csv(first / "episodes.csv")
    assert len(rows) == 16 and len(json.loads((first / "summary.json").read_bytes())) == 16
    fingerprints = rows.groupby(["sample_id", "condition"]).waveform_sha256
    assert fingerprints.size().eq(2).all() and fingerprints.nunique().eq(1).all()
    offset = demo.ONSET - recipe.ONSET
    expected_gap = demo.signal("required_trip", 4)[offset:offset + recipe.LAST + 1].copy()
    expected_gap[495:527] = 0
    measured = rows.loc[rows.sample_id.eq(4) & rows.condition.eq("measurement_gap")]
    assert measured.waveform_sha256.eq(waveform_sha256(expected_gap)).all()

    waveforms = np.memmap(raw, mode="r+", dtype=np.float32, shape=(len(labels), 128, 48))
    waveforms[labels.sample_id.eq(4).to_numpy()] *= 2
    waveforms.flush()
    del waveforms
    changed = tmp_path / "changed"
    prepare(partition, changed)
    trial = replay(changed, tmp_path / "changed-report")
    new_plan = json.loads((changed / "plan.json").read_bytes())
    assert trial["partition_sha256"]["x"] != baseline["partition_sha256"]["x"]
    assert trial["algorithms"] == baseline["algorithms"]
    assert new_plan == plan
