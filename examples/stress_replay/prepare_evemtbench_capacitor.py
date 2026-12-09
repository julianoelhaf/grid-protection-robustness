"""Prepare the fixed DoubleLine capacitor-energization replay pilot."""

import argparse
import csv
import json
from pathlib import Path
import re
import tarfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from gridwaveforms import open_windows, sidecars_for

from grid_protection_stress.algorithms import rms
from grid_protection_stress.inputs import file_sha256

RELAY = "Bus_1_Line_1-2A"
RATE, LENGTH, STRIDE, WINDOWS = 9600, 480, 48, 23
LAST = (WINDOWS - 1) * STRIDE + LENGTH - 1
DEADLINE = 192
SPLIT_PREFIX = "adapt_grid:double_line:"
SPLIT_SHA256 = {
    "train": "eb6df4100cc48d26b9645e54d4fc8dde046e42ba4a4d6f00881d4935523458f3",
    "evaluation": "08e24ca0d82305c977c3797c9cd0866edeafcd16bb8955fc3b58747610ef6e7e",
}
SETTINGS_COLUMNS = ("general/sim_idx", "events/event_type", "events/event_target", "events/event_start")
SHORT_CIRCUITS = {"flt_1phg_shc", "flt_2ph_shc", "flt_2phg_shc", "flt_3ph_shc"}
LINE_PATTERN = re.compile(r"(?:main)?(?:line|ln)[_ ]?0?(\d+)[_-]0?(\d+)[_-]?([ab])", re.I)


def read_split(path):
    ids = []
    for line in path.read_text().splitlines():
        if not re.fullmatch(r"adapt_grid:double_line:\d+", line):
            raise ValueError(f"{path}: unexpected DoubleLine split entry {line!r}")
        ids.append(int(line.removeprefix(SPLIT_PREFIX)))
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"{path}: split is empty or contains duplicate IDs")
    return set(ids)


def own_line(target):
    match = LINE_PATTERN.fullmatch(str(target).strip())
    return match is not None and (
        {int(match[1]), int(match[2])} == {1, 2} and match[3].lower() == "a"
    )


def recorded_timing(time, starts, event, sample_id):
    """Match the stored windows to actual samples before locating inception."""
    if (time.ndim != 1 or not np.isfinite(time).all()
            or not np.all(np.diff(time) > 0) or not np.isfinite(event)):
        raise ValueError(f"Episode {sample_id} has invalid recorded timing")
    origin = np.searchsorted(time, starts[0] - 1e-7)
    indices = origin + np.arange(WINDOWS) * STRIDE
    if origin + LAST >= len(time) or not np.allclose(time[indices], starts, atol=1e-7, rtol=0):
        raise ValueError(f"Episode {sample_id} recorded times disagree with partition windows")
    onset = int(np.searchsorted(time, event, side="left") - origin)
    if onset - STRIDE // 2 < 0 or onset + STRIDE // 2 > LAST + 1:
        raise ValueError(f"Episode {sample_id} measurement gap is outside the observation")
    return float(time[origin]), onset


def read_time(stream):
    # The DoubleLine producer uses a two-row PowerFactory header. Read only time.
    top = next(csv.reader([stream.readline().decode("utf-8-sig")]))
    sub = next(csv.reader([stream.readline().decode("utf-8")]))
    matches = [
        index for index, (first, second) in enumerate(zip(top, sub, strict=True))
        if first.strip() == "EvemtResult" and second.strip() == "b:tnow in s"
    ]
    if len(matches) != 1:
        raise ValueError("Expected one DoubleLine PowerFactory timestamp column")
    return pd.read_csv(stream, header=None, usecols=matches).iloc[:, 0].to_numpy(dtype=float)


def archive_timings(path, requested):
    clocks = {}
    with tarfile.open(path, "r|*") as archive:
        for member in archive:
            match = re.fullmatch(r"result(\d+)\.csv", Path(member.name).name)
            if not member.isfile() or match is None:
                continue
            sample_id = int(match[1])
            if sample_id not in requested:
                continue
            if sample_id in clocks:
                raise ValueError(f"Archive contains duplicate recording {sample_id}")
            starts, event = requested[sample_id]
            with archive.extractfile(member) as stream:
                time = read_time(stream)
            clocks[sample_id] = recorded_timing(time, starts, event, sample_id)
    missing = requested.keys() - clocks.keys()
    if missing:
        raise ValueError(f"Missing original recording for episode {min(missing)}")
    return clocks


def audit_episodes(settings, labels, splits, archive):
    train, evaluation = splits["train"], splits["evaluation"]
    if train & evaluation:
        raise ValueError("Train and validation lists overlap")
    allowed = train | evaluation
    settings = settings.loc[:, list(SETTINGS_COLUMNS)].rename(columns={
        "general/sim_idx": "sample_id", "events/event_type": "event_type",
        "events/event_target": "target", "events/event_start": "event_time_s",
    })
    settings = settings[settings.sample_id.isin(allowed)].set_index("sample_id").sort_index()
    labels = labels[labels.sample_id.isin(allowed)]
    if not settings.index.is_unique or set(settings.index) != allowed:
        raise ValueError("Settings must cover every allowlisted episode exactly once")
    groups = {int(sample_id): rows.sort_values("window_idx") for sample_id, rows in labels.groupby("sample_id")}
    if set(groups) != allowed:
        raise ValueError("Partition labels must cover every allowlisted episode")
    outcomes, requested, training_windows = [], {}, {}
    for row in settings.itertuples():
        sample_id = int(row.Index)
        split = "train" if sample_id in train else "evaluation"
        scenario = None
        if row.event_type == "switch_cap_on":
            scenario = "switching_restraint"
        elif row.event_type in SHORT_CIRCUITS and own_line(row.target):
            scenario = "required_trip"
        outcome = {
            "sample_id": sample_id, "split": split, "event_type": row.event_type,
            "event_target": row.target, "scenario": scenario, "eligible": scenario is not None,
            "exclusion_reason": "" if scenario else "outside_pilot_event_or_target",
        }
        outcomes.append(outcome)
        if scenario is None:
            continue
        episode = groups[sample_id]
        if (not episode.event_type.eq(row.event_type).all()
                or (scenario == "required_trip" and not episode.y_fault_line.map(own_line).all())):
            raise ValueError(f"Episode {sample_id} partition labels disagree with settings")
        if not np.array_equal(episode.window_idx, np.arange(WINDOWS)):
            raise ValueError(f"Episode {sample_id} needs {WINDOWS} consecutive windows")
        starts = episode.window_start_time.to_numpy(dtype=float)
        if not np.all(np.abs((starts - starts[0]) * RATE - np.arange(WINDOWS) * STRIDE) <= 0.1):
            raise ValueError(f"Episode {sample_id} has an invalid window clock")
        requested[sample_id] = (starts, float(row.event_time_s))
        if split == "train":
            training_windows[sample_id] = episode.index.to_numpy()
    clocks = archive_timings(archive, requested)
    episodes = []
    for outcome in outcomes:
        if not outcome["eligible"]:
            continue
        sample_id = outcome["sample_id"]
        origin, onset = clocks[sample_id]
        requires_trip = outcome["scenario"] == "required_trip"
        if requires_trip and (onset <= LENGTH - 1 or onset + DEADLINE > LAST):
            raise ValueError(f"Episode {sample_id} cannot score the own-line control deadline")
        outcome.update(time_origin_s=origin, recorded_onset_sample=onset, gap_start_sample=onset - 24)
        episodes.append({
            "sample_id": sample_id, "split": outcome["split"], "scenario": outcome["scenario"],
            "time_origin_s": origin, "onset_sample": onset if requires_trip else None,
            "gap_start_sample": onset - 24,
        })
    for split in splits:
        cohort = {episode["scenario"] for episode in episodes if episode["split"] == split}
        if cohort != {"switching_restraint", "required_trip"}:
            raise ValueError(f"{split} needs eligible capacitor events and own-line short circuits")
    return pd.DataFrame(outcomes), episodes, training_windows


def calibrate_pickup(relay, episodes, training_windows):
    pre, post, restraint, all_amplitudes = [], [], [], []
    ticks = np.arange(WINDOWS) * STRIDE + LENGTH - 1
    for episode in episodes:
        if episode["split"] != "train":
            continue
        rows = training_windows[episode["sample_id"]]
        amplitudes = np.array([rms(relay.x[int(row)])[:3].max() for row in rows])
        all_amplitudes.extend(amplitudes)
        onset = episode["onset_sample"]
        if onset is None:
            restraint.append(amplitudes.max())
        else:
            pre.append(amplitudes[ticks < onset].max())
            post.append(amplitudes[ticks >= onset].max())
    if not np.isfinite(all_amplitudes).all():
        raise ValueError("Pickup calibration encountered nonfinite measurements")
    candidates = np.unique(np.percentile(all_amplitudes, np.arange(1, 100)))
    candidates = candidates[candidates > 0]
    if not candidates.size:
        raise ValueError("Calibration found no positive pickup threshold")
    pre, post, restraint = map(np.asarray, (pre, post, restraint))

    def objective(threshold):
        trip = ((pre < threshold) & (post >= threshold)).mean()
        return (trip + (restraint < threshold).mean()) / 2, threshold

    return float(max(candidates, key=objective))


def prepare(partition, archive, settings_path, split_paths, out, *, split_hashes=SPLIT_SHA256):
    if out.exists() or out.is_symlink():
        raise ValueError(f"Choose a new preparation directory: {out}")
    partition_files = sidecars_for(partition)
    sources = {"archive": archive, "settings": settings_path, **split_paths, **partition_files}
    digests = {name: file_sha256(path) for name, path in sources.items()}
    for name, expected in split_hashes.items():
        if digests[name] != expected:
            raise ValueError(f"{name} split does not match the pinned EvEMTBench split")
    splits = {name: read_split(path) for name, path in split_paths.items()}
    windows = open_windows(partition)
    if windows.x.shape[1:] != (LENGTH, 66) or windows.timing["sampling_frequency_hz"] != RATE:
        raise ValueError("Expected the 50 ms DoubleLine global partition at 9.6 kHz")
    relay = windows.relay(RELAY, order="current-first")
    table, episodes, training_windows = audit_episodes(
        pd.read_csv(settings_path), windows.labels, splits, archive
    )
    pickup = calibrate_pickup(relay, episodes, training_windows)
    plan = {
        "partition": str(partition.absolute()), "relay": RELAY,
        "partition_sha256": {name: digests[name] for name in partition_files},
        "conditions": ["clean", "measurement_gap"],
        "sampling_frequency_hz": RATE, "stride_samples": STRIDE,
        "observation": {"start_sample": 0, "end_sample": LAST},
        "deadline_samples": DEADLINE, "pickup_a": pickup, "seed": 2026,
        "stress": {"gap": {"start_sample": episodes[0]["gap_start_sample"], "samples": STRIDE}},
        "episodes": episodes,
    }
    receipt = {"input_sha256": digests, "relay": RELAY, "channels": relay.channels, "pickup_a": pickup,
               "allowed_episodes": {name: len(ids) for name, ids in splits.items()},
               "eligible": {split: table.loc[table.eligible & table.split.eq(split), "scenario"]
                            .value_counts().sort_index().to_dict() for split in splits}}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".capacitor-", dir=out.parent) as temp:
        staging = Path(temp)
        for name, data in (("plan.json", plan), ("preparation.json", receipt)):
            (staging / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        table.to_csv(staging / "eligibility.csv", index=False, lineterminator="\n")
        if out.exists() or out.is_symlink():
            raise ValueError(f"Choose a new preparation directory: {out}")
        staging.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("partition", "archive", "settings", "train-split", "val-split", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    try:
        prepare(args.partition, args.archive, args.settings,
                {"train": args.train_split, "evaluation": args.val_split}, args.out)
    except (OSError, KeyError, ValueError, tarfile.TarError) as exc:
        parser.exit(1, f"DoubleLine preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
