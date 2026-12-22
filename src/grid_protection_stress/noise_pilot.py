"""One-fold, provisional PROTECT-90 noise pilot; not a published benchmark."""

from __future__ import annotations

import argparse
import csv
import io
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, mean_absolute_error

from .noise_pilot_data import load_episode, windows_for_episode
from .noise_provenance import software_identity
from .noise_training import fit_grouped, grouped_inner_split

CONDITIONS = {
    "clean": None,
    "white": {"kind": "white", "seed": 42, "snr_db": 20.0},
    "power_law": {"kind": "power_law", "beta": 1.0, "seed": 42, "snr_db": 20.0},
    "narrowband": {"kind": "narrowband", "frequency_hz": 250.0, "seed": 42, "snr_db": 20.0},
}
LABEL_SHA = "c1f35ae428894fea893514986d0e55685b66e96bec2d15299f1c7ba3ec93a402"
LEDGER_SHA = "639e619600f9b2236d749f6f2ab691e2258590de89af511e6c472d44baece559"


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def trusted_ledger(folds_path):
    """Authenticate the ledger bytes before trusting any waveform digest."""
    raw = Path(folds_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != LEDGER_SHA:
        raise ValueError("DPSP episode ledger checksum mismatch")
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"), newline="")))


def prepare(data, folds_path, out, *, wheel_path, subset=None):
    """Verify source episodes and build immutable, paired condition caches."""
    identity = software_identity(wheel_path)
    ledger = trusted_ledger(folds_path)
    if out.exists():
        raise ValueError(f"output already exists: {out}")
    label_path = data / "hv_double_line_90kv_labels.csv"
    if digest(label_path) != LABEL_SHA:
        raise ValueError("labels checksum mismatch")
    labels = pd.read_csv(label_path).set_index("sample_id")
    if subset is not None:
        # A smoke subset never counts as a fold pilot.
        ledger = [r for r in ledger if int(r["episode_id"]) in subset]
    if not ledger:
        raise ValueError("empty episode ledger")
    episode_ids = np.array([int(r["episode_id"]) for r in ledger])
    if len(np.unique(episode_ids)) != len(episode_ids):
        raise ValueError("duplicate episodes")
    test_ids = {int(r["episode_id"]) for r in ledger if int(r["fold"]) == 1}
    training_ids = np.array([i for i in episode_ids if i not in test_ids])
    train, val = grouped_inner_split(training_ids)
    train_ids, val_ids = set(training_ids[train]), set(training_ids[val])
    splits = {i: ("test" if i in test_ids else "train" if i in train_ids else "validation")
              for i in episode_ids}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".noise-prepare-", dir=out.parent) as tmp:
        work = Path(tmp)
        nrows = len(ledger) * 23
        arrays = {name: np.lib.format.open_memmap(work / f"{name}.npy", mode="w+", dtype="float32",
                                                  shape=(nrows, 320, 48)) for name in CONDITIONS}
        ids = np.empty(nrows, dtype=np.int64)
        fc = np.empty(nrows, dtype=np.int64)
        fl = np.empty(nrows, dtype=np.float64)
        fault = np.empty(nrows, dtype=bool)
        split = np.empty(nrows, dtype="U10")
        substitutions = {name: 0 for name in CONDITIONS}
        with zipfile.ZipFile(data / "hv_double_line_90kv_preprocessed_data.zip") as archive:
            for i, record in enumerate(ledger):
                sample = int(record["episode_id"])
                frame = load_episode(archive, sample, record["waveform_sha256"])
                sl = slice(i * 23, (i + 1) * 23)
                for name, condition in CONDITIONS.items():
                    windows, classes, locations, mask, info = windows_for_episode(
                        frame, labels.loc[sample], sample, condition=condition, stream=splits[sample])
                    if len(windows) != 23:
                        raise ValueError(f"episode {sample}: expected 23 windows, got {len(windows)}")
                    if name == "clean":
                        ids[sl], fc[sl], fl[sl], fault[sl], split[sl] = sample, classes, locations, mask, splits[sample]
                    elif not (np.array_equal(fc[sl], classes) and np.array_equal(fl[sl], locations)
                              and np.array_equal(fault[sl], mask)):
                        raise ValueError(f"condition changed labels for episode {sample}")
                    arrays[name][sl] = windows
                    substitutions[name] += len(info["substituted_channels"])
                if (i + 1) % 100 == 0:
                    print(f"prepared {i + 1}/{len(ledger)} episodes", flush=True)
        for a in arrays.values():
            a.flush()
        arrays.clear()
        np.savez(work / "labels.npz", ids=ids, fc=fc, fl=fl, fault=fault, split=split)
        files = [f"{name}.npy" for name in CONDITIONS] + ["labels.npz"]
        write_json(work / "manifest.json", {"pilot": True, "subset": subset is not None,
            "fold": 1, "conditions": CONDITIONS, "rows": nrows, "labels_sha256": LABEL_SHA,
            "ledger_sha256": LEDGER_SHA, "software": identity, "substitution_counts": substitutions,
            "files": {name: digest(work / name) for name in files}})
        if software_identity(wheel_path) != identity:
            raise ValueError("software environment changed during preparation")
        os.rename(work, out)


def verify(run, required=None, *, wheel_path):
    manifest = json.loads((run / "manifest.json").read_text())
    if "software" not in manifest:
        raise ValueError("legacy pilot manifest has no software identity; start a new run")
    if manifest.get("ledger_sha256") != LEDGER_SHA:
        raise ValueError("pilot ledger identity mismatch")
    if software_identity(wheel_path) != manifest["software"]:
        raise ValueError("pilot software environment or wheel differs from preparation")
    if manifest["conditions"] != CONDITIONS:
        raise ValueError("pilot condition mismatch")
    for name, expected in manifest["files"].items():
        if required is not None and name not in required:
            continue
        if digest(run / name) != expected:
            raise ValueError(f"pilot input changed: {name}")
    return manifest


def fit(run, task, condition, *, wheel_path, max_epochs=2000, patience=20, hidden_layers=None):
    manifest = verify(run, {"labels.npz", f"{condition}.npy"}, wheel_path=wheel_path)
    out = run / "fits" / f"{task}-{condition}"
    if out.exists():
        raise ValueError(f"fit already exists: {out}")
    with np.load(run / "labels.npz", allow_pickle=False) as labels:
        split, fault = labels["split"], labels["fault"]
        y = labels[task]
        eligible = np.ones(len(y), dtype=bool) if task == "fc" else fault
        train = np.flatnonzero((split == "train") & eligible)
        val = np.flatnonzero((split == "validation") & eligible)
    x = np.load(run / f"{condition}.npy", mmap_mode="r")
    scaler, model, report = fit_grouped(x[train], y[train], x[val], y[val], task=task,
                                        max_epochs=max_epochs, patience=patience,
                                        hidden_layers=hidden_layers)
    out.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fit-", dir=out.parent) as tmp:
        temp = Path(tmp)
        joblib.dump((scaler, model), temp / "model.joblib")
        write_json(temp / "receipt.json", {"task": task, "condition": condition,
            "manifest_sha256": digest(run / "manifest.json"), "input_sha256": manifest["files"][f"{condition}.npy"],
            "model_sha256": digest(temp / "model.joblib"), "training": report,
            "max_epochs": max_epochs, "patience": patience, "hidden_layers": hidden_layers})
        verify(run, {"labels.npz", f"{condition}.npy"}, wheel_path=wheel_path)
        os.rename(temp, out)


def evaluate(run, task, condition, *, wheel_path):
    verify(run, {"labels.npz", f"{condition}.npy"}, wheel_path=wheel_path)
    out = run / "evaluations" / f"{task}-{condition}"
    if out.exists():
        raise ValueError(f"evaluation already exists: {out}")
    with np.load(run / "labels.npz", allow_pickle=False) as labels:
        eligible = (labels["split"] == "test") & (np.ones(len(labels["fc"]), dtype=bool)
                    if task == "fc" else labels["fault"])
        indices = np.flatnonzero(eligible)
        y = labels[task][indices]
        ids = labels["ids"][indices]
    x = np.load(run / f"{condition}.npy", mmap_mode="r")
    predictions = {}
    metrics = {}
    for train_condition in dict.fromkeys(("clean", condition)):
        folder = run / "fits" / f"{task}-{train_condition}"
        receipt = json.loads((folder / "receipt.json").read_text())
        if (receipt["manifest_sha256"] != digest(run / "manifest.json") or
                receipt["model_sha256"] != digest(folder / "model.joblib")):
            raise ValueError("fit receipt mismatch")
        scaler, model = joblib.load(folder / "model.joblib")
        parts = []
        for start in range(0, len(indices), 512):
            block = x[indices[start:start + 512]].reshape(-1, 320 * 48)
            parts.append(model.predict(scaler.transform(block)))
        pred = np.concatenate(parts)
        predictions[train_condition] = pred
        metrics[train_condition] = float(f1_score(y, pred, average="macro", zero_division=0)
                                         if task == "fc" else mean_absolute_error(y, pred))
    out.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".eval-", dir=out.parent) as tmp:
        temp = Path(tmp)
        np.savez_compressed(temp / "predictions.npz", indices=indices, ids=ids, target=y, **predictions)
        write_json(temp / "receipt.json", {"task": task, "condition": condition, "metrics": metrics,
            "manifest_sha256": digest(run / "manifest.json"), "predictions_sha256": digest(temp / "predictions.npz")})
        verify(run, {"labels.npz", f"{condition}.npy"}, wheel_path=wheel_path)
        os.rename(temp, out)
    print(json.dumps({"task": task, "condition": condition, "metrics": metrics}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--data", type=Path, required=True)
    prep.add_argument("--folds", type=Path, required=True)
    prep.add_argument("--run", type=Path, required=True)
    prep.add_argument("--wheel", type=Path, required=True)
    for name in ("fit", "evaluate"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--run", type=Path, required=True)
        cmd.add_argument("--wheel", type=Path, required=True)
        cmd.add_argument("--task", choices=("fc", "fl"), required=True)
        cmd.add_argument("--condition", choices=tuple(CONDITIONS), required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.data, args.folds, args.run, wheel_path=args.wheel)
    elif args.action == "fit":
        fit(args.run, args.task, args.condition, wheel_path=args.wheel)
    else:
        evaluate(args.run, args.task, args.condition, wheel_path=args.wheel)


if __name__ == "__main__":
    main()
