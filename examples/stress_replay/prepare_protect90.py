"""Prepare the fixed PROTECT-90 fold-1 stress replay from verified public inputs."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from gridwaveforms import open_windows, sidecars_for
from gridwaveforms.constants import FAULT_LABEL_TO_ID
from gridwaveforms.contract_check import validate_window_set

from grid_protection_stress.algorithms import rms
from grid_protection_stress.inputs import file_sha256

RATE = 6400
LENGTH = 128
STRIDE = 32
WINDOWS = 29
ONSET = 512
LAST = (WINDOWS - 1) * STRIDE + LENGTH - 1
RELAY = "Bus_1_Line_01_02B"
OWN_LINE = "line_1_2_b"
FOLD_FILE = Path(__file__).with_name("protect90_episode_folds.csv")
DOI = "10.5281/zenodo.21109169"
FRAMEWORK_REVISION = "f916e00cbc8899cf186b990a1c14680d7717ddb5"
GRIDWAVEFORMS_REVISION = "c20d6a3b56666690f7880e6a5a3c3097bc0349e3"
REFERENCE_SHA256 = {
    "scenarios": "c1f35ae428894fea893514986d0e55685b66e96bec2d15299f1c7ba3ec93a402",
    "folds": "3253114414b45b2867004f0162e5fd790a4cc6e4eb2ce4cf4c8c578251ae6d58",
    "x": "324cbf50077a18dfc6738375bf4c80fd424b4c872495957288e661bd8052c78e",
    "ordered_labels": "ba26703fa585ea112fc583bb7acd872b93bd758bf3a3d3161771c76a50cfc087",
}
LABEL_COLUMNS = (
    "sample_id", "window_idx", "window_start_time", "status", "event_type",
    "y_phase_A", "y_phase_B", "y_phase_C", "y_is_grounded", "y_fault_present",
)
SCENARIO_COLUMNS = (
    "sample_id", "fault_target", "line_1_2_b_on", "t_evnt_start", "t_evnt_end",
)
CIRCUITS = {
    key: key for key in ("line_1_2_a", "line_1_2_b", "line_2_3_a", "line_2_3_b")
}
CIRCUITS.update({f"line_0{key[5]}_0{key[7]}{key[-1]}": key for key in tuple(CIRCUITS)})


def normalize_circuit(names):
    result = names.str.lower().map(CIRCUITS)
    if result.isna().any():
        raise ValueError(f"Unknown fault target: {names[result.isna()].iloc[0]!r}")
    return result


def require_episode_ids(frame, source):
    ids = frame["sample_id"]
    if ids.isna().any() or not pd.api.types.is_integer_dtype(ids) or not ids.is_unique:
        raise ValueError(f"{source} needs unique integer sample IDs")


def ordered_label_digest(labels):
    """Use the framework's reference CSV representation and fault-class IDs."""
    reference = labels.loc[:, list(LABEL_COLUMNS)].copy()
    phases = [
        "".join(letter for letter, flag in zip("ABC", flags, strict=True) if flag)
        for flags in reference[["y_phase_A", "y_phase_B", "y_phase_C"]].itertuples(
            index=False, name=None
        )
    ]
    reference["fault_class"] = [
        FAULT_LABEL_TO_ID[f"{event}_{phase}{'G' if ground else ''}"]
        if status == "fault_start" else FAULT_LABEL_TO_ID["no_fault"]
        for event, phase, ground, status in zip(
            reference.event_type, phases, reference.y_is_grounded, reference.status, strict=True
        )
    ]
    return hashlib.sha256(
        reference.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()
    ).hexdigest()


def audit_episodes(scenarios, folds, labels):
    """Bind the release topology, verified split, and waveform clock per episode."""
    scenarios = scenarios.loc[:, list(SCENARIO_COLUMNS)].copy()
    require_episode_ids(scenarios, "Scenario CSV")
    require_episode_ids(folds, "Fold CSV")
    if set(scenarios.sample_id) != set(folds.sample_id) or not folds.fold.isin(range(1, 6)).all():
        raise ValueError("Fold CSV needs one valid assignment for every release episode")
    if not scenarios.line_1_2_b_on.isin(("True", "False")).all():
        raise ValueError("line_1_2_b_on must use the release's True or False values")
    table = scenarios.merge(folds, on="sample_id", validate="one_to_one").sort_values("sample_id")
    table["circuit"] = normalize_circuit(table.fault_target)
    own_line = table.circuit.eq(OWN_LINE)
    in_service = table.line_1_2_b_on.eq("True")
    if (own_line & ~in_service).any():
        raise ValueError("Release marks an own-line fault on an out-of-service circuit")
    event_times = table[["t_evnt_start", "t_evnt_end"]].to_numpy(dtype=float)
    if not np.isfinite(event_times).all() or (event_times[:, 0] >= event_times[:, 1]).any():
        raise ValueError("Release fault inception and clearing times must form finite intervals")

    expected_ids = np.repeat(table.sample_id.to_numpy(), WINDOWS)
    if (not np.array_equal(labels.sample_id, expected_ids)
            or not np.array_equal(labels.window_idx, np.tile(np.arange(WINDOWS), len(table)))):
        raise ValueError("Partition needs exactly 29 consecutive ordered windows for each release episode")
    circuits = normalize_circuit(labels.y_fault_line)
    if not np.array_equal(circuits, np.repeat(table.circuit.to_numpy(), WINDOWS)):
        raise ValueError("Partition fault lines differ from the scenario CSV")

    times = labels.window_start_time.to_numpy(dtype=float).reshape(-1, WINDOWS)
    ticks = (times - times[:, :1]) * RATE
    grid = np.arange(WINDOWS) * STRIDE
    inception = np.ceil((event_times[:, 0] - times[:, 0]) * RATE)
    if (not np.isfinite(ticks).all() or not np.all(np.abs(ticks - grid) <= 0.1)
            or not np.isin(inception, (ONSET - 1, ONSET)).all()):
        raise ValueError("Partition timestamps or fault inception disagree with the replay sample clock")

    table["time_origin_s"] = times[:, 0]
    table["onset_sample"] = inception.astype(int)
    table["last_decision_s"] = times[:, 0] + LAST / RATE
    table["split"] = np.where(table.fold.eq(1), "evaluation", "train")
    table["scenario"] = np.where(own_line, "required_trip", "external_fault")
    table["exclusion_reason"] = np.select(
        [~in_service, own_line & table.t_evnt_end.le(table.last_decision_s)],
        ["out_of_service", "cleared_by_last_decision"], default="",
    )
    table["eligible"] = table.exclusion_reason.eq("")
    return table


def calibrate(table, relay):
    training = table.eligible & table.split.eq("train")
    required = table.scenario.eq("required_trip").to_numpy()[training]
    if not required.any() or required.all():
        raise ValueError("Calibration requires eligible own-line and external training faults")

    # The validated row order has one contiguous block per episode.
    features = np.asarray([
        [rms(window) for window in relay.x[row * WINDOWS:(row + 1) * WINDOWS]]
        for row in np.flatnonzero(training)
    ])
    if not np.isfinite(features).all():
        raise ValueError("Calibration encountered nonfinite training measurements")
    decisions = np.arange(WINDOWS) * STRIDE + LENGTH - 1
    before_onset = decisions < table.loc[training, "onset_sample"].to_numpy()[:, None]
    amplitude = features[:, :, :3].max(axis=2)
    pre_max = np.where(before_onset[required], amplitude[required], -np.inf).max(axis=1)
    post_max = np.where(~before_onset[required], amplitude[required], -np.inf).max(axis=1)
    restraint_max = amplitude[~required].max(axis=1)
    candidates = np.unique(np.percentile(amplitude, np.arange(1, 100)))
    candidates = candidates[candidates > 0]
    if not candidates.size:
        raise ValueError("Calibration found no positive pickup threshold")
    # Equivalent to first-trip correctness: own-line trips must start at or
    # after onset; external episodes must never cross pickup.
    def objective(threshold):
        trip = ((pre_max < threshold) & (post_max >= threshold)).mean()
        restraint = (restraint_max < threshold).mean()
        return (trip + restraint) / 2, threshold

    pickup = float(max(candidates, key=objective))
    scales = np.median(features[before_onset], axis=0)
    if (scales <= 0).any():
        raise ValueError("Calibration requires positive pre-inception RMS for all six channels")
    return pickup, scales.tolist()


def prepare(partition, scenario_path, out, *, fold_path=FOLD_FILE, reference=REFERENCE_SHA256):
    if out.exists() or out.is_symlink():
        raise ValueError(f"Choose a new preparation directory: {out}")
    files = sidecars_for(partition)
    sources = {"scenarios": scenario_path, "folds": fold_path, **files}
    digests = {name: file_sha256(path) for name, path in sources.items()}
    for key in ("scenarios", "folds", "x"):
        if digests[key] != reference[key]:
            raise ValueError(f"PROTECT-90 reference checksum differs for {key}")
    problems = validate_window_set(partition)
    if problems:
        raise ValueError(f"Invalid GridWaveforms partition: {'; '.join(problems)}")
    windows = open_windows(partition)
    relay = windows.relay(RELAY, order="current-first")
    labels = windows.labels
    digests["ordered_labels"] = ordered_label_digest(labels)
    if digests["ordered_labels"] != reference["ordered_labels"]:
        raise ValueError("PROTECT-90 reference checksum differs for ordered labels")
    scenarios = pd.read_csv(scenario_path, dtype={"line_1_2_b_on": str}, float_precision="round_trip")
    table = audit_episodes(scenarios, pd.read_csv(fold_path), labels)
    if windows.x.shape != (len(table) * WINDOWS, LENGTH, 48):
        raise ValueError("Unexpected PROTECT-90 reference partition dimensions")
    pickup, scales = calibrate(table, relay)
    episodes = [
        {"sample_id": row.sample_id, "split": row.split, "scenario": row.scenario,
         "time_origin_s": row.time_origin_s,
         "onset_sample": row.onset_sample if row.scenario == "required_trip" else None,
         "gap_start_sample": row.onset_sample - 16}
        for row in table.loc[table.eligible].itertuples(index=False)
    ]
    plan = {
        "partition": str(partition.absolute()), "relay": RELAY,
        "sampling_frequency_hz": RATE, "stride_samples": STRIDE,
        "observation": {"start_sample": 0, "end_sample": LAST},
        "deadline_samples": LENGTH, "pickup_a": pickup, "seed": 2026,
        "stress": {
            "gap": {"start_sample": ONSET - 16, "samples": STRIDE},
            "noise": {"relative_std": 0.01, "channel_scales": scales},
        },
        "episodes": episodes,
    }
    outcomes = table.exclusion_reason.mask(table.eligible, table.scenario)
    counts = table.assign(outcome=outcomes).groupby(["split", "outcome"]).size()
    receipt = {
        "dataset_doi": DOI, "framework_revision": FRAMEWORK_REVISION,
        "reference_gridwaveforms_revision": GRIDWAVEFORMS_REVISION,
        "input_sha256": digests, "relay": RELAY, "channels": relay.channels,
        "clock": "6.4 kHz recorded grid, episode starts at the first stored window",
        "onset_samples": sorted(table.onset_sample.unique().tolist()), "last_decision_sample": LAST,
        "pickup_a": pickup, "noise_channel_scales": scales,
        "counts": {split: counts[split].to_dict() for split in counts.index.levels[0]},
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".protect90-", dir=out.parent) as temp:
        staging = Path(temp)
        for filename, data in (("plan.json", plan), ("preparation.json", receipt)):
            (staging / filename).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        table.assign(relay=RELAY).to_csv(staging / "eligibility.csv", index=False, lineterminator="\n")
        if out.exists() or out.is_symlink():
            raise ValueError(f"Choose a new preparation directory: {out}")
        staging.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        prepare(args.partition, args.scenarios, args.out)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"PROTECT-90 preparation failed: {exc}\n")
    print(args.out / "plan.json")


if __name__ == "__main__":
    main()
