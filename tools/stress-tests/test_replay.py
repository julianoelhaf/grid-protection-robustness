"""Installed stress-replay regressions using a generated GridWaveforms partition."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from grid_protection_stress import runner
from grid_protection_stress.algorithms import CurrentPickup, first_trip
from grid_protection_stress.checks import score_trip
from grid_protection_stress.inputs import Recordings, file_sha256, read_plan
from grid_protection_stress.stressors import stressed_signals, waveform_sha256
from gridwaveforms.contract_check import validate_window_set


DEMO = Path(__file__).resolve().parents[2] / "examples" / "stress_replay" / "make_demo.py"


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    work = tmp_path_factory.mktemp("demo")
    subprocess.run([sys.executable, DEMO, work / "inputs"], cwd=work, check=True)
    return work / "inputs" / "plan.json"


def test_demo_conforms_to_gridwaveforms_contract(demo):
    partition = demo.parent / json.loads(demo.read_text())["partition"]
    assert validate_window_set(partition) == []


def replay(plan, out, *, check=True):
    return subprocess.run(
        [Path(sys.executable).with_name("grid-protection-stress"), "replay",
         "--plan", plan, "--out", out],
        cwd=out.parent, check=check, capture_output=True, text=True,
    )


@pytest.mark.parametrize(("should_trip", "trip", "correctness", "timing", "reason"), [
    (True, 105, "pass", "pass", "on_time"),
    (True, 120, "pass", "pass", "on_time"),
    (True, 121, "pass", "fail", "late_trip"),
    (True, None, "fail", "fail", "missed_trip"),
    (True, 99, "fail", "fail", "premature_trip"),
    (False, None, "pass", "not_applicable", "restraint_episode"),
    (False, 105, "fail", "not_applicable", "restraint_episode"),
])
def test_trip_boundaries(should_trip, trip, correctness, timing, reason):
    verdict = score_trip(SimpleNamespace(should_trip=should_trip, onset_sample=100), trip,
                         SimpleNamespace(deadline_samples=20, sampling_frequency_hz=1000))
    assert verdict["trip_correctness"] == correctness
    assert verdict["decision_timing"] == timing
    assert verdict["decision_timing_reason"] == reason
    assert verdict["latency_ms"] == (trip - 100 if should_trip and trip is not None else None)
    if not should_trip and trip is not None:
        assert verdict["trip_correctness_reason"] == "false_trip"


def test_replay_is_causal_and_resets_the_adapter(demo):
    plan = read_plan(demo)
    recordings = Recordings(plan)
    episode = next(ep for ep in plan.episodes if ep.split == "evaluation" and ep.should_trip)
    signal = recordings.signal(episode)
    instant = int(recordings.decisions[12])
    future = signal.copy()
    future[instant + 1:] += 10_000
    relay = CurrentPickup(plan.pickup_a)
    for (tick, original), (other_tick, changed) in zip(
        recordings.windows(signal), recordings.windows(future), strict=True
    ):
        assert tick == other_tick
        if tick > instant:
            break
        np.testing.assert_array_equal(original, changed)
        assert relay.decide(original) == relay.decide(changed)

    class Stateful:
        def reset_episode(self):
            self.seen = 0

        def decide(self, window):
            assert not window.flags.writeable
            self.seen += 1
            return self.seen == 2

    tracker = Stateful()
    for _, stressed in stressed_signals(signal, episode.sample_id, plan):
        assert first_trip(tracker, recordings.windows(stressed)) == recordings.decisions[1]


@pytest.mark.parametrize("assertions", [True, False], ids=["reassertion", "restraint"])
def test_decision_trace_preserves_first_trip_and_records_later_decisions(
    demo, tmp_path, monkeypatch, assertions,
):
    class ScriptedDetector:
        name = "scripted"

        def __init__(self):
            self.calls_per_run = []

        def reset_episode(self):
            self.calls_per_run.append(0)

        def decide(self, window):
            self.calls_per_run[-1] += 1
            return assertions and self.calls_per_run[-1] in (2, 4)

        def settings(self):
            return {}

    detector = ScriptedDetector()
    monkeypatch.setattr(runner, "fit_algorithms", lambda recordings, plan: (detector,))
    plan = read_plan(demo)
    clock = Recordings(plan).decisions
    cases = sum(ep.split == "evaluation" for ep in plan.episodes) * len(plan.conditions)

    default, traced = tmp_path / "default", tmp_path / "traced"
    assert runner.run(demo, default) == cases
    assert detector.calls_per_run == [2 if assertions else len(clock)] * cases
    detector.calls_per_run.clear()
    assert runner.run(demo, traced, decision_trace=True) == cases
    assert detector.calls_per_run == [len(clock)] * cases
    assert not (default / "decisions.csv").exists()
    for filename in ("episodes.csv", "summary.json"):
        assert (traced / filename).read_bytes() == (default / filename).read_bytes()

    trace_path = traced / "decisions.csv"
    trace = pd.read_csv(trace_path)
    assert trace.columns.tolist() == ["sample_id", "algorithm", "condition", "decision_sample", "asserted"]
    assert len(trace) == cases * len(clock)
    for _, decisions in trace.groupby(["sample_id", "algorithm", "condition"]):
        np.testing.assert_array_equal(decisions.decision_sample, clock)
        assert decisions.asserted.iloc[:4].tolist() == [0, int(assertions), 0, int(assertions)]
        assert not decisions.asserted.iloc[4:].any()

    manifest = json.loads((traced / "manifest.json").read_bytes())
    assert manifest.pop("decision_trace") == {
        "path": "decisions.csv",
        "schema_version": 1,
        "sha256": file_sha256(trace_path),
    }
    assert manifest == json.loads((default / "manifest.json").read_bytes())


def test_episode_stress_has_consistent_samples_and_a_repeatable_seed(demo):
    plan = read_plan(demo)
    recordings = Recordings(plan)
    episode = plan.episodes[0]
    signal = recordings.signal(episode)
    variants = dict(stressed_signals(signal, episode.sample_id, plan))
    np.testing.assert_array_equal(variants["clean"], signal)
    assert not variants["clean"].flags.writeable
    assert not variants["l1_current_dropout"][:, 0].any()
    np.testing.assert_array_equal(variants["l1_current_dropout"][:, 1:], signal[:, 1:])
    start = plan.gap_start_sample
    stop = start + plan.gap_samples
    gap = variants["measurement_gap"]
    assert not gap[start:stop].any()
    np.testing.assert_array_equal(gap[:start], signal[:start])
    np.testing.assert_array_equal(gap[stop:], signal[stop:])
    assert start % plan.stride_samples != 0
    crossings = 0
    for (tick, clean_window), (_, gap_window) in zip(recordings.windows(signal),
                                                     recordings.windows(gap), strict=True):
        indices = np.arange(tick - recordings.window_samples + 1, tick + 1)
        if ((indices >= start) & (indices < stop)).any():
            crossings += 1
        expected = clean_window.copy()
        expected[(indices >= start) & (indices < stop)] = 0
        np.testing.assert_array_equal(gap_window, expected)
    assert crossings > 1

    repeat = dict(stressed_signals(signal, episode.sample_id, plan))
    np.testing.assert_array_equal(variants["additive_noise"], repeat["additive_noise"])
    assert waveform_sha256(variants["additive_noise"]) != waveform_sha256(signal)
    different_id = dict(stressed_signals(signal, episode.sample_id + 1, plan))
    assert waveform_sha256(variants["additive_noise"]) != waveform_sha256(different_id["additive_noise"])


def test_installed_replay_pairs_both_tasks_and_detects_pickup_failure(demo, tmp_path):
    original_files = {p.name: file_sha256(p) for p in demo.parent.iterdir()}
    first, repeat = tmp_path / "report", tmp_path / "repeat"
    replay(demo, first)
    replay(demo, repeat)
    rows = pd.read_csv(first / "episodes.csv")
    summary = json.loads((first / "summary.json").read_text())
    assert len(rows) == 48
    assert len(summary) == 16
    assert all(row["episodes"] == 6 for row in summary)
    assert set(rows["algorithm"]) == {"current_pickup", "learned_detector"}
    assert set(rows["condition"]) == {"clean", "l1_current_dropout", "measurement_gap", "additive_noise"}
    paired = rows.groupby(["sample_id", "condition"])["waveform_sha256"]
    assert paired.size().eq(2).all() and paired.nunique().eq(1).all()
    required = rows[(rows.algorithm == "current_pickup") & (rows.scenario == "required_trip")]
    assert required[required.condition.eq("clean")].decision_timing.eq("pass").all()
    assert required[required.condition.eq("l1_current_dropout")].trip_correctness_reason.eq("missed_trip").all()
    assert rows[rows.scenario.ne("required_trip")].decision_timing.eq("not_applicable").all()
    for filename in ("manifest.json", "episodes.csv", "summary.json"):
        assert (first / filename).read_bytes() == (repeat / filename).read_bytes()
    assert {p.name: file_sha256(p) for p in demo.parent.iterdir()} == original_files
    result = replay(demo, first, check=False)
    assert result.returncode == 1 and "new report directory" in result.stderr


def test_changing_evaluation_waveforms_does_not_change_fitted_parameters(demo, tmp_path):
    copy = tmp_path / "changed-input"
    shutil.copytree(demo.parent, copy)
    labels = pd.read_parquet(copy / "y_demo.parquet")
    plan = read_plan(copy / "plan.json")
    target = next(ep for ep in plan.episodes if ep.split == "evaluation")
    waveform = np.memmap(plan.partition, mode="r+", dtype=np.float32,
                         shape=(len(labels), 128, 6))
    waveform[labels.sample_id.eq(target.sample_id).to_numpy()] *= 2
    waveform.flush()
    del waveform

    control, changed = tmp_path / "control", tmp_path / "changed"
    replay(demo, control)
    replay(copy / "plan.json", changed)
    baseline = json.loads((control / "manifest.json").read_text())
    trial = json.loads((changed / "manifest.json").read_text())
    assert baseline["partition_sha256"]["x"] != trial["partition_sha256"]["x"]
    assert baseline["algorithms"]["learned_detector"] == trial["algorithms"]["learned_detector"]


@pytest.mark.parametrize(("issue", "message"), [
    ("split", "occurs more than once"),
    ("relay", "Unknown cubicle"),
    ("deadline", "does not reach the deadline"),
    ("sample_rate", "sampling frequencies differ"),
    ("episode_gap", "measurement gap extends beyond the observation"),
    ("schedule", "ambiguous or incomplete window schedule"),
    ("overlap", "Conflicting overlapping samples"),
])
def test_invalid_inputs_cannot_publish_a_report(demo, tmp_path, issue, message):
    copy = tmp_path / "input"
    shutil.copytree(demo.parent, copy)
    plan_path = copy / "plan.json"
    plan = json.loads(plan_path.read_text())
    if issue == "split":
        plan["episodes"].append({**plan["episodes"][0], "split": "evaluation"})
    elif issue == "relay":
        plan["relay"] = "missing"
    elif issue == "deadline":
        plan["deadline_samples"] = 2000
    elif issue == "sample_rate":
        plan["sampling_frequency_hz"] = 3200
    elif issue == "episode_gap":
        plan["episodes"][0]["gap_start_sample"] = plan["observation"]["end_sample"]
    elif issue == "schedule":
        path = copy / "y_demo.parquet"
        labels = pd.read_parquet(path)
        labels.loc[1, "window_start_time"] += 0.00006
        labels.to_parquet(path, index=False)
    elif issue == "overlap":
        waveform = np.memmap(copy / "X_demo.raw", mode="r+", dtype=np.float32)
        waveform[128 * 6] += 1
        waveform.flush()
        del waveform
    plan_path.write_text(json.dumps(plan))
    report = tmp_path / "report"
    result = replay(plan_path, report, check=False)
    assert result.returncode == 1
    assert message in result.stderr
    assert not report.exists()


@pytest.mark.parametrize(("view_id", "graph_id", "accepted"), [
    (104, 1, False),  # A held-out view of the same simulation.
    (104, 2, True),   # Result IDs can repeat across graphs.
    (101, 1, True),   # Two views of the same simulation in training.
])
def test_parent_episode_split(demo, tmp_path, view_id, graph_id, accepted):
    inputs = tmp_path / "multi-view"
    shutil.copytree(demo.parent, inputs)
    labels_path = inputs / "y_demo.parquet"
    labels = pd.read_parquet(labels_path)
    labels["graph_id"] = 1
    labels["result_id"] = labels.sample_id
    labels.loc[labels.sample_id.eq(view_id), ["graph_id", "result_id"]] = (graph_id, 100)
    labels.to_parquet(labels_path, index=False)

    report = tmp_path / "report"
    result = replay(inputs / "plan.json", report, check=False)
    if accepted:
        assert result.returncode == 0, result.stderr
        assert (report / "episodes.csv").is_file()
    else:
        assert result.returncode == 1
        assert "Source episode (1, 100) spans train and evaluation" in result.stderr
        assert not report.exists()


def test_manifest_records_the_plan_used_for_replay(demo, tmp_path, monkeypatch):
    inputs = tmp_path / "editable-plan"
    shutil.copytree(demo.parent, inputs)
    plan_path = inputs / "plan.json"
    original_bytes = plan_path.read_bytes()
    original_plan = json.loads(original_bytes)
    edited_plan = {**original_plan, "pickup_a": 999}
    original_fit = runner.fit_algorithms

    def replace_plan_during_run(recordings, plan):
        algorithms = original_fit(recordings, plan)
        replacement = plan_path.with_suffix(".tmp")
        replacement.write_text(json.dumps(edited_plan))
        replacement.replace(plan_path)
        return algorithms

    monkeypatch.setattr(runner, "fit_algorithms", replace_plan_during_run)
    report = tmp_path / "report"
    runner.run(plan_path, report)

    assert json.loads(plan_path.read_bytes()) == edited_plan
    manifest = json.loads((report / "manifest.json").read_bytes())
    assert manifest["plan"] == original_plan
    assert manifest["plan_sha256"] == hashlib.sha256(original_bytes).hexdigest()
    assert manifest["algorithms"]["current_pickup"]["pickup_a_rms"] == original_plan["pickup_a"]


@pytest.mark.parametrize(("issue", "error"), [
    ("missing", "Grouped partitions need graph_id and result_id labels"),
    ("inconsistent", "Episode 100 needs one complete source episode key"),
])
def test_grouped_partition_requires_consistent_parent_ids(demo, tmp_path, issue, error):
    inputs = tmp_path / "grouped"
    shutil.copytree(demo.parent, inputs)
    manifest_path = inputs / "X_demo.raw.manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["parent_episode_columns"] = ["graph_id", "result_id"]
    manifest_path.write_text(json.dumps(manifest))

    labels_path = inputs / "y_demo.parquet"
    labels = pd.read_parquet(labels_path)
    labels["graph_id"] = "grid-1"
    if issue == "inconsistent":
        labels["result_id"] = labels.sample_id
        labels.loc[1, "result_id"] = 999
    labels.to_parquet(labels_path, index=False)

    report = tmp_path / "report"
    result = replay(inputs / "plan.json", report, check=False)
    assert result.returncode == 1
    assert error in result.stderr
    assert not report.exists()


@pytest.mark.parametrize("stable_stat", [False, True], ids=["changed-file-state", "changed-bytes-only"])
@pytest.mark.parametrize("decision_trace", [False, True], ids=["first-trip", "trace"])
def test_waveform_changed_during_replay_prevents_report(demo, tmp_path, monkeypatch, stable_stat, decision_trace):
    inputs = tmp_path / "mutable-waveform"
    shutil.copytree(demo.parent, inputs)
    plan_path = inputs / "plan.json"
    raw = inputs / "X_demo.raw"
    if stable_stat:
        original_stat = raw.stat()
        stat = Path.stat

        def preserve_original_stat(path, **kwargs):
            return original_stat if path == raw else stat(path, **kwargs)

        # Exercise the checksum check even when the file metadata appears unchanged.
        monkeypatch.setattr(Path, "stat", preserve_original_stat)
    original_digest = file_sha256(raw)
    labels = pd.read_parquet(inputs / "y_demo.parquet")
    held_out_trip = labels.sample_id.eq(116).to_numpy()
    original_fit = runner.fit_algorithms

    def change_waveform_after_hashing(recordings, plan):
        assert recordings.input_digests["x"] == original_digest
        algorithms = original_fit(recordings, plan)
        waveforms = np.memmap(raw, mode="r+", dtype=np.float32, shape=(len(labels), 128, 6))
        # Change every overlapping copy of the held-out relay currents consistently.
        waveforms[held_out_trip, :, :3] = 0
        waveforms.flush()
        return algorithms

    monkeypatch.setattr(runner, "fit_algorithms", change_waveform_after_hashing)
    report = tmp_path / "report"
    with pytest.raises(ValueError, match=r"Input partition changed during replay: .*X_demo\.raw"):
        runner.run(plan_path, report, decision_trace=decision_trace)
    assert file_sha256(raw) != original_digest
    assert not report.exists()
    assert not list(tmp_path.glob(".stress-replay-*"))


@pytest.mark.parametrize("plan_rate", [6400, 3200], ids=["matches-grid", "wrong-grid"])
def test_sliding_partition_without_recorded_sample_rate(demo, tmp_path, plan_rate):
    inputs = tmp_path / "historical"
    shutil.copytree(demo.parent, inputs)
    manifest_path = inputs / "X_demo.raw.manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    del manifest["config_fingerprint"]["sampling_frequency"]
    manifest_path.write_text(json.dumps(manifest))
    plan_path = inputs / "plan.json"
    plan = json.loads(plan_path.read_bytes())
    plan["sampling_frequency_hz"] = plan_rate
    plan_path.write_text(json.dumps(plan))

    report = tmp_path / "report"
    result = replay(plan_path, report, check=False)
    if plan_rate == 6400:
        assert result.returncode == 0, result.stderr
        assert len(pd.read_csv(report / "episodes.csv")) == 48
    else:
        assert result.returncode == 1
        assert "ambiguous or incomplete window schedule" in result.stderr
        assert not report.exists()


def test_symlinked_waveform_keeps_sidecars_next_to_link(demo, tmp_path):
    inputs = tmp_path / "partition"
    shutil.copytree(demo.parent, inputs)
    raw = inputs / "X_demo.raw"
    shared = tmp_path / "shared-waveform.bin"
    raw.rename(shared)
    raw.symlink_to(shared)
    assert validate_window_set(raw) == []

    report = tmp_path / "report"
    replay(inputs / "plan.json", report)
    manifest = json.loads((report / "manifest.json").read_bytes())
    assert manifest["partition_sha256"]["x"] == file_sha256(shared)
    assert len(pd.read_csv(report / "episodes.csv")) == 48
