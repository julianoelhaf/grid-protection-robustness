"""Diagnose GridWaveforms slicing and verify independently prepared replay caches."""

import argparse
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile

import numpy as np
import pandas as pd

from . import dpsp, run_matrix
from .waveforms import digest, read_episode
from .window_backend import gridwaveforms_slicer, require_gridwaveforms
from fcl_robustness.data.create_windows import LABEL_COLUMNS, extract_windows_from_dataframe as dpsp_extract
from sparse_fault_detect.data.create_windows import extract_windows_from_dataframe as eusipco_extract


def compare_waveforms(legacy, candidate, labels, context):
    """Compare exact bytes in bounded chunks and report the first differing row."""
    if legacy.shape != candidate.shape or legacy.dtype != candidate.dtype:
        raise ValueError(
            f"{context}: waveform shape/dtype {legacy.shape}/{legacy.dtype} "
            f"vs {candidate.shape}/{candidate.dtype}"
        )
    if len(legacy) != len(labels):
        raise ValueError(f"{context}: {len(legacy)} waveform rows for {len(labels)} label rows")
    for start in range(0, len(labels), 256):
        a = legacy[start:start + 256]
        b = candidate[start:start + 256]
        if a.tobytes() != b.tobytes():
            offset = next(i for i, (x, y) in enumerate(zip(a, b)) if x.tobytes() != y.tobytes())
            row = start + offset
            episode = labels["sample_id"].iloc[row]
            start_time = labels["start_time"].iloc[row]
            raise ValueError(
                f"{context}: waveform bytes differ, row {row}, "
                f"episode {episode}, start_time {start_time}"
            )


def compare_labels(legacy, candidate, context):
    try:
        pd.testing.assert_frame_equal(legacy, candidate, check_exact=True)
    except AssertionError as exc:
        raise ValueError(f"{context}: label rows or fields differ\n{exc}") from exc


def check_episode(study, data, episode_id, window):
    require_gridwaveforms()
    labels_path = data / run_matrix.LABEL_FILE
    if digest(labels_path, "md5") != run_matrix.PROTOCOL["labels_md5"]:
        raise ValueError("Labels must be from PROTECT-90 v1.0.0 (Zenodo 21109169)")
    ledger = run_matrix.REFERENCE if study == "eusipco" else dpsp.PROTOCOL
    pinned = pd.read_csv(ledger / "episode_folds.csv").set_index("episode_id")
    labels = pd.read_csv(labels_path).set_index("sample_id").loc[episode_id]

    name = f"{episode_id}_sample_{dpsp.TOPOLOGY}.pkl"
    with ZipFile(data / run_matrix.WAVEFORM_FILE) as archive:
        members = [entry for entry in archive.namelist() if Path(entry).name == name]
        if len(members) != 1:
            raise ValueError(f"Expected one archive entry for {name}, found {len(members)}")
        payload = archive.read(members[0])
    frame, channels = read_episode(
        payload, pinned.loc[episode_id, "waveform_sha256"], episode_id, None, run_matrix.RATE
    )
    extract = eusipco_extract if study == "eusipco" else dpsp_extract
    config = run_matrix.parameters(window)
    expected, expected_labels = extract(frame.copy(), labels, episode_id, config)
    actual, actual_labels = extract(
        frame.copy(), labels, episode_id, config, slice_episode=gridwaveforms_slicer(config)
    )
    context = f"{study} {window} ms, episode {episode_id}"
    compare_labels(expected_labels, actual_labels, context)
    compare_waveforms(expected, actual, expected_labels, context)
    if actual.shape[2] != len(channels):
        raise ValueError(f"{context}: channel count differs from the original recording")
    print(f"PASS {context}: {actual.shape}, label rows, sample bytes, channel count and order")


def compare_eusipco_waveforms(legacy, candidate, labels, context):
    """Compare the populated prefix of equal-capacity EUSIPCO arrays."""
    if legacy.shape != candidate.shape or legacy.dtype != candidate.dtype:
        raise ValueError(f"{context}: EUSIPCO cache capacity or dtype differs")
    compare_waveforms(legacy[:len(labels)], candidate[:len(labels)], labels, context)


def compare_eusipco_caches(legacy, candidate, window):
    name = f"{window} ms"
    legacy, candidate = [run / "cache" / str(window) for run in (legacy, candidate)]
    labels = pd.read_csv(legacy / "windows.csv")
    compare_labels(labels, pd.read_csv(candidate / "windows.csv"), name)
    arrays = [np.load(folder / "x.npy", mmap_mode="r") for folder in (legacy, candidate)]
    compare_eusipco_waveforms(*arrays, labels, name)
    for file in ("windows.csv", "meta.json"):
        expected = run_matrix.PROTOCOL["executed_window_sha256"][f"cache/{window}/{file}"]
        if any(digest(folder / file) != expected for folder in (legacy, candidate)):
            raise ValueError(f"{name}: {file} differs from its published SHA-256")


def compare_dpsp_caches(legacy, candidate, condition_id):
    condition = dpsp.protocol("CONDITIONS")[condition_id]
    folders = [dpsp.windows(run, condition) for run in (legacy, candidate)]
    pinned = dpsp.protocol("cache_hashes")[condition_id]
    labels_name = f"y_{dpsp.SUFFIX}"
    waveforms_name = f"X_{dpsp.SUFFIX}"
    actual = [[digest(folder / name) for folder in folders]
              for name in (labels_name, waveforms_name)]
    context = condition["tag"]
    if actual[0][0] != actual[0][1]:
        frames = []
        for folder in folders:
            # Cache labels are the trusted outputs of the two prepare commands.
            with np.load(folder / labels_name, allow_pickle=True) as labels:
                frames.append(pd.DataFrame(labels["y"], columns=LABEL_COLUMNS))
        compare_labels(*frames, context)
    if actual[1][0] != actual[1][1]:
        with tempfile.TemporaryDirectory(prefix="dpsp-compare-") as directory:
            arrays = []
            for index, folder in enumerate(folders):
                path = Path(directory) / f"{index}.npy"
                with ZipFile(folder / waveforms_name) as archive, archive.open("X.npy") as stream:
                    with path.open("wb") as target:
                        shutil.copyfileobj(stream, target)
                arrays.append(np.load(path, mmap_mode="r"))
            with np.load(folders[0] / labels_name, allow_pickle=True) as labels:
                frame = pd.DataFrame(labels["y"], columns=LABEL_COLUMNS)
            compare_waveforms(*arrays, frame, context)
    for axis, pair in zip(("y", "x"), actual):
        if any(sha != pinned[f"{axis}_sha256"] for sha in pair):
            raise ValueError(f"{context}: serialized {axis} cache differs from its published SHA-256")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("episode", "cache"):
        command = commands.add_parser(name)
        command.add_argument("study", choices=("eusipco", "dpsp"))
    episode = commands.choices["episode"]
    episode.add_argument("--data", type=Path, required=True)
    episode.add_argument("--episode", type=int, required=True)
    episode.add_argument("--window", type=int, choices=run_matrix.WINDOWS, default=50)
    cache = commands.choices["cache"]
    cache.add_argument("--legacy-run", type=Path, required=True)
    cache.add_argument("--candidate-run", type=Path, required=True)
    cache.add_argument("--window", type=int, choices=run_matrix.WINDOWS, default=50)
    cache.add_argument("--condition", type=int, choices=range(29), default=0)
    args = parser.parse_args()
    try:
        if args.command == "episode":
            check_episode(args.study, args.data, args.episode, args.window)
        elif args.legacy_run.resolve() == args.candidate_run.resolve():
            raise ValueError("Compare two independent run directories.")
        elif args.study == "eusipco":
            compare_eusipco_caches(args.legacy_run, args.candidate_run, args.window)
            print(f"PASS EUSIPCO {args.window} ms published cache")
        else:
            compare_dpsp_caches(args.legacy_run, args.candidate_run, args.condition)
            print(f"PASS DPSP condition {args.condition} published cache")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
