"""Capacitor-pilot checks run against the installed robustness wheel."""

import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import tarfile

import numpy as np
import pandas as pd
import pytest
from gridwaveforms import sidecars_for
from gridwaveforms.io.feature_meta import build_channels_descriptor, save_feature_metadata
from gridwaveforms.windows.manifest import feature_hash_from_meta

from grid_protection_stress.algorithms import first_trip
from grid_protection_stress.checks import score_trip
from grid_protection_stress.inputs import file_sha256, read_plan, Recordings
from grid_protection_stress.stressors import waveform_sha256


def load_example(name):
    path = Path(__file__).resolve().parents[2] / "examples" / "stress_replay" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


recipe = load_example("prepare_evemtbench_capacitor")
reporting = load_example("summarize_evemtbench_capacitor")


def test_paired_report_covers_all_transitions_and_missed_control():
    class Scripted:
        def reset_episode(self):
            pass

        def decide(self, trip):
            return trip

    audit = pd.DataFrame({
        "sample_id": range(5), "split": ["evaluation"] * 5, "eligible": [True] * 5,
        "scenario": ["switching_restraint"] * 4 + ["required_trip"],
    })
    rows = []
    for algorithm in reporting.ALGORITHMS:
        for index, condition in enumerate(reporting.CONDITIONS):
            for episode in audit.itertuples():
                clean_gap_trip = [(False, False), (False, True), (True, False),
                                  (True, True), (False, False)]
                trip = first_trip(Scripted(), [(800, clean_gap_trip[episode.sample_id][index])])
                plan_episode = SimpleNamespace(
                    should_trip=episode.scenario == "required_trip", onset_sample=769,
                )
                timing = SimpleNamespace(sampling_frequency_hz=9600, deadline_samples=192)
                rows.append(dict(sample_id=episode.sample_id, scenario=episode.scenario,
                                 algorithm=algorithm, condition=condition, waveform_sha256="paired",
                                 **score_trip(plan_episode, trip, timing)))
    data = pd.DataFrame(rows)
    for result in reporting.summarize(audit, data).values():
        assert list(result["paired_counts"].values()) == [1, 1, 1, 1]
        assert result["false_trips"] == {"clean": 2, "measurement_gap": 2}
        assert result["gap_only_episode_ids"] == [1]
        assert result["clean_only_episode_ids"] == [2]
        assert result["own_line_controls"]["clean"]["timing_outcomes"] == {"missed_trip": 1}
    with pytest.raises(ValueError, match="do not match"):
        reporting.summarize(audit, data.iloc[:-1])


@pytest.fixture
def pilot(tmp_path):
    raw = tmp_path / "X_pilot.raw"
    files = sidecars_for(raw)
    archive_path = tmp_path / "adapt_grid-DoubleLine.tar.gz"
    settings, window_labels, waveforms = [], [], []
    with tarfile.open(archive_path, "w:gz") as archive:
        for sample_id in range(5):
            time = 1 + np.arange(recipe.LAST + 1) / recipe.RATE
            event_time = time[768] - 1e-7
            time[768] -= 2e-7
            fault = sample_id % 2 == 1
            event = "flt_1phg_shc" if fault else "switch_cap_on"
            target = "MainLn1-2A" if fault else "Cap1"
            settings.append(dict(zip(recipe.SETTINGS_COLUMNS, (sample_id, event, target, event_time))))
            # Episode 4 is outside the allowlist. It must never be parsed.
            payload = ("EvemtResult\nb:tnow in s\n" + "\n".join(map(str, time))
                       if sample_id != 4 else "not a recording").encode()
            member = tarfile.TarInfo(f"DoubleLine/data/result{sample_id}.csv")
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
            signal = np.full((recipe.LAST + 1, 6), [20, 15, 21, 100, 105, 110], dtype=np.float32)
            signal[769:, 0] = 250 if fault else 35
            for window_idx in range(recipe.WINDOWS):
                start = window_idx * recipe.STRIDE
                waveforms.append(np.tile(signal[start:start + recipe.LENGTH], (1, 11)))
                window_labels.append({
                    "sample_id": sample_id, "window_idx": window_idx, "window_start_time": time[start],
                    "event_type": event, "y_fault_line": "Line_1-2A" if fault else None,
                })

    cube_names = [recipe.RELAY] + [f"Bus_{index}_Line_{index}-{index + 1}A" for index in range(2, 12)]
    names = [f"{cubicle}_{quantity}_L{phase}_{unit}" for cubicle in cube_names
             for quantity, unit in (("cur", "A"), ("vol", "V")) for phase in (1, 2, 3)]
    array = np.asarray(waveforms, dtype=np.float32)
    array.tofile(raw)
    save_feature_metadata(raw, shape=array.shape, dtype="float32", feature_names=names,
                          channels=build_channels_descriptor(names))
    files["manifest"].write_text(json.dumps({
        "status": "complete", "shape": dict(zip(("n", "l", "f"), array.shape)),
        "feature_hash": feature_hash_from_meta(str(raw)),
        "config_fingerprint": {
            "topology": "hv_double_line_110kv", "sampling_frequency": recipe.RATE,
            "window_length": recipe.LENGTH / recipe.RATE, "step_length_seconds": 0.005,
        },
    }))
    labels = pd.DataFrame(window_labels)
    labels.to_parquet(files["y"], index=False)
    settings_path = tmp_path / "settings_clean.csv"
    pd.DataFrame(settings).to_csv(settings_path, index=False)
    splits = {name: tmp_path / f"{name}.txt" for name in ("train", "evaluation")}
    for path, ids in zip(splits.values(), ((0, 1), (2, 3)), strict=True):
        path.write_text("".join(f"{recipe.SPLIT_PREFIX}{sample_id}\n" for sample_id in ids))
    return raw, archive_path, settings_path, splits, labels


def prepare(pilot, out):
    raw, archive, settings, splits, _ = pilot
    recipe.prepare(raw, archive, settings, splits, out,
                   split_hashes={name: file_sha256(path) for name, path in splits.items()})


def run_cli(prepared, out, *, decision_trace=False, check=True):
    command = [Path(sys.executable).with_name("grid-protection-stress"), "replay",
               "--plan", prepared / "plan.json", "--out", out]
    if decision_trace:
        command.append("--decision-trace")
    result = subprocess.run(
        command,
        cwd=out.parent, check=check, capture_output=True, text=True,
    )
    if not check:
        return result
    return json.loads((out / "manifest.json").read_bytes())


def test_installed_cli_aligns_gap_and_freezes_fitting(pilot, tmp_path):
    prepared, replay = tmp_path / "prepared", tmp_path / "replay"
    prepare(pilot, prepared)
    baseline = run_cli(prepared, replay)
    repeat = tmp_path / "repeat"
    traced = run_cli(prepared, repeat, decision_trace=True)
    for name in ("episodes.csv", "summary.json"):
        assert (replay / name).read_bytes() == (repeat / name).read_bytes()
    trace_path = repeat / "decisions.csv"
    assert traced["decision_trace"]["sha256"] == file_sha256(trace_path)
    plan = read_plan(prepared / "plan.json")
    receipt = json.loads((prepared / "preparation.json").read_bytes())
    assert plan.partition_sha256 == baseline["partition_sha256"] == {
        name: receipt["input_sha256"][name] for name in sidecars_for(pilot[0])
    }
    assert plan.conditions == ("clean", "measurement_gap")
    assert all(episode.gap_start_sample == 745 for episode in plan.episodes)
    assert [channel["quantity"] for channel in baseline["channels"]] == ["I"] * 3 + ["V"] * 3
    rows = pd.read_csv(replay / "episodes.csv")
    audit = pd.read_csv(prepared / "eligibility.csv")
    assert len(rows) == 8 and sorted(audit.sample_id) == [0, 1, 2, 3]
    assert set(rows.condition) == {"clean", "measurement_gap"}
    assert reporting.summarize(audit, rows) == reporting.summarize(
        audit, pd.read_csv(repeat / "episodes.csv"),
    )
    keys = ["sample_id", "algorithm", "condition"]
    trace = pd.read_csv(trace_path).groupby(keys, sort=False)
    assert trace.size().eq(23).all()
    assert len(trace) == len(rows)
    clock = Recordings(plan).decisions
    for row in rows.itertuples(index=False):
        decisions = trace.get_group((row.sample_id, row.algorithm, row.condition))
        np.testing.assert_array_equal(decisions.decision_sample, clock)
        asserted = decisions.loc[decisions.asserted.eq(1), "decision_sample"]
        if asserted.empty:
            assert pd.isna(row.first_trip_sample)
        else:
            assert asserted.iloc[0] == row.first_trip_sample

    paired = rows.groupby(["sample_id", "condition"])["waveform_sha256"]
    assert paired.size().eq(2).all() and paired.nunique().eq(1).all()
    cap = next(episode for episode in plan.episodes if episode.sample_id == 2)
    recording = Recordings(plan)
    expected = recording.signal(cap).copy()
    expected[745:793] = 0
    gapped = rows[rows.sample_id.eq(2) & rows.condition.eq("measurement_gap")]
    assert gapped.waveform_sha256.eq(waveform_sha256(expected)).all()

    raw, _, _, _, labels = pilot
    array = np.memmap(raw, mode="r+", dtype=np.float32, shape=(len(labels), 480, 66))
    array[labels.sample_id.eq(2).to_numpy()] *= 2
    array.flush()
    del array
    changed = tmp_path / "changed"
    prepare(pilot, changed)
    trial = run_cli(changed, tmp_path / "changed-report", decision_trace=True)
    assert trial["algorithms"] == baseline["algorithms"]
    assert trial["partition_sha256"]["x"] != baseline["partition_sha256"]["x"]


def test_replay_rejects_partition_changed_after_preparation(pilot, tmp_path):
    prepared = tmp_path / "prepared"
    prepare(pilot, prepared)
    raw, _, _, _, labels = pilot
    array = np.memmap(raw, mode="r+", dtype=np.float32, shape=(len(labels), 480, 66))
    array[labels.sample_id.eq(0).to_numpy()] *= 2
    array.flush()
    del array

    report = tmp_path / "stale-report"
    result = run_cli(prepared, report, decision_trace=True, check=False)
    assert result.returncode == 1
    assert "Prepared partition checksum mismatch for x" in result.stderr
    assert not report.exists()
    assert not list(tmp_path.glob(".stress-replay-*"))


@pytest.mark.parametrize(("damage", "message"), [
    ("overlap", "overlap"), ("duplicate", "duplicate"), ("settings", "cover every"),
    ("target", "disagree with settings"), ("gap", "outside the observation"),
    ("cohort", "needs eligible capacitor"),
])
def test_bad_inputs(pilot, tmp_path, damage, message):
    _, _, settings, splits, labels = pilot
    metadata = pd.read_csv(settings)
    members = {name: recipe.read_split(path) for name, path in splits.items()}
    if damage == "duplicate":
        splits["train"].write_text(f"{recipe.SPLIT_PREFIX}0\n" * 2)
        with pytest.raises(ValueError, match=message):
            recipe.read_split(splits["train"])
        return
    if damage == "overlap":
        members["evaluation"].add(0)
    elif damage == "settings":
        metadata = metadata[metadata["general/sim_idx"].ne(0)]
    elif damage == "target":
        labels.loc[labels.sample_id.eq(1), "y_fault_line"] = "Line_1-2B"
    elif damage == "gap":
        metadata.loc[0, "events/event_start"] = 1
    elif damage == "cohort":
        metadata.loc[2, "events/event_type"] = "switch_cap_off"
    with pytest.raises(ValueError, match=message):
        recipe.audit_episodes(metadata, labels, members, pilot[1])
