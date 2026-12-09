"""Train on clean calibration episodes and evaluate paired causal replays."""

import csv
import hashlib
import json
from collections import Counter
from importlib.metadata import distribution, version
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from .algorithms import CurrentPickup, LearnedDetector, first_trip, rms
from .checks import score_trip
from .inputs import Recordings, read_plan
from .stressors import stressed_signals, waveform_sha256


TASKS = ("trip_correctness", "decision_timing")


def fit_algorithms(recordings, plan):
    features, targets = [], []
    for episode in plan.episodes:
        if episode.split != "train":
            continue
        for decision, window in recordings.windows(recordings.signal(episode)):
            features.append(rms(window))
            targets.append(int(episode.should_trip and decision >= episode.onset_sample))
    learned = LearnedDetector()
    learned.fit(features, targets)
    return (CurrentPickup(plan.pickup_a), learned)


def summarize(rows, algorithms, conditions):
    summaries = []
    for algorithm, task, condition in product(algorithms, TASKS, conditions):
        clean = {row["sample_id"]: row[task] for row in rows
                 if row["algorithm"] == algorithm.name and row["condition"] == "clean"}
        selected = [row for row in rows
                    if row["algorithm"] == algorithm.name and row["condition"] == condition]
        counts = Counter(row[task] for row in selected)
        failures = [
            row["sample_id"] for row in selected
            if row[task] == "fail" and clean[row["sample_id"]] == "pass"
        ]
        summaries.append({
            "algorithm": algorithm.name,
            "task": task,
            "condition": condition,
            "episodes": len(selected),
            "passed": counts["pass"],
            "failed": counts["fail"],
            "not_applicable": counts["not_applicable"],
            "new_failures_vs_clean": failures,
        })
    return summaries


def run(plan_path, out):
    if out.exists() or out.is_symlink():
        raise ValueError(f"Choose a new report directory: {out}")
    plan = read_plan(plan_path)
    recordings = Recordings(plan)
    algorithms = fit_algorithms(recordings, plan)
    rows = []
    for episode in plan.episodes:
        if episode.split != "evaluation":
            continue
        signal = recordings.signal(episode)
        for condition, stressed in stressed_signals(
            signal, episode.sample_id, plan, gap_start_sample=episode.gap_start_sample
        ):
            fingerprint = waveform_sha256(stressed)
            for algorithm in algorithms:
                trip = first_trip(algorithm, recordings.windows(stressed))
                rows.append({
                    "sample_id": episode.sample_id,
                    "scenario": episode.scenario,
                    "algorithm": algorithm.name,
                    "condition": condition,
                    "waveform_sha256": fingerprint,
                    "onset_sample": episode.onset_sample,
                    "deadline_sample": (
                        episode.onset_sample + plan.deadline_samples if episode.should_trip else None
                    ),
                    **score_trip(episode, trip, plan),
                })

    origin = distribution("gridwaveforms").read_text("direct_url.json")
    manifest = {
        "plan_sha256": hashlib.sha256(plan.source_bytes).hexdigest(),
        "partition_sha256": recordings.input_digests,
        "plan": json.loads(plan.source_bytes),
        "channels": recordings.relay.channels,
        "window_samples": recordings.window_samples,
        "latency_clock": "waveform_sample_clock",
        "algorithms": {algorithm.name: algorithm.settings() for algorithm in algorithms},
        "software": {name: version(name) for name in
                     ("grid-protection-robustness", "gridwaveforms", "numpy", "scikit-learn")},
        "gridwaveforms_revision": (json.loads(origin or "{}")
                                   .get("vcs_info", {}).get("commit_id")),
    }
    summary = summarize(rows, algorithms, plan.conditions)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".stress-replay-", dir=out.parent) as temp:
        staging = Path(temp)
        for filename, data in (("manifest.json", manifest), ("summary.json", summary)):
            (staging / filename).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        with (staging / "episodes.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        recordings.verify_input_files()
        if out.exists() or out.is_symlink():
            raise ValueError(f"Choose a new report directory: {out}")
        staging.rename(out)
    return len(rows)
