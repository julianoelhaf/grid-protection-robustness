"""Preparation and fitting for the controlled PROTECT-90 noise study.

This module does not submit jobs. Input ledgers and waveforms are authenticated
before reading pickle data. Study artifacts must not be mixed with pilot runs.
"""

from __future__ import annotations

import json
import os
import tempfile
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .noise_pilot import LABEL_SHA, LEDGER_SHA, digest, trusted_ledger, write_json
from .noise_pilot_data import load_episode, windows_for_episode
from .noise_provenance import software_identity
from .noise_study_design import FAMILIES, FOLDS, MODEL_SEEDS, TASKS, TRAIN_CONDITIONS, episode_split, noise_seed
from .noise_training import fit_grouped


def condition_spec(family, level, *, fold, realization, stream):
    """Define one synthetic noise condition with a stream-specific seed."""
    if family == "clean":
        if level is not None:
            raise ValueError("clean condition has no SNR")
        return None
    if family not in FAMILIES or level not in (10, 20, 30):
        raise ValueError("unknown study condition")
    result = {"kind": family, "snr_db": float(level),
              "seed": noise_seed(fold=fold, realization=realization, stream=stream)}
    if family == "power_law":
        result["beta"] = 1.0
    elif family == "narrowband":
        result["frequency_hz"] = 250.0
    return result


def study_identity(wheel):
    """Verify all study-defining loaded modules against the supplied wheel."""
    identity = software_identity(wheel)
    import importlib
    import hashlib
    with zipfile.ZipFile(wheel) as archive:
        for name in ("grid_protection_stress.noise_study_design",
                     "grid_protection_stress.noise_study_runner"):
            actual = Path(importlib.import_module(name).__file__).read_bytes()
            try:
                expected = archive.read(name.replace(".", "/") + ".py")
            except KeyError as exc:
                raise ValueError(f"study wheel is missing {name}") from exc
            if actual != expected:
                raise ValueError(f"loaded study code differs from wheel: {name}")
            identity["modules_sha256"][name] = hashlib.sha256(actual).hexdigest()
    return identity


def prepare(data, ledger_path, out, *, fold, wheel):
    """Create bounded fold-local clean and 20 dB training caches atomically."""
    data, out = Path(data), Path(out)
    if fold not in FOLDS or out.exists():
        raise ValueError("invalid fold or existing output")
    identity = study_identity(wheel)
    ledger = trusted_ledger(ledger_path)
    label_path = data / "hv_double_line_90kv_labels.csv"
    if digest(label_path) != LABEL_SHA:
        raise ValueError("labels checksum mismatch")
    labels = pd.read_csv(label_path).set_index("sample_id")
    split = episode_split(ledger, fold=fold)
    membership = {int(i): name for name, ids in split.items() for i in ids}
    rows = len(ledger) * 23
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".study-prepare-", dir=out.parent) as tmp:
        path = Path(tmp)
        arrays = {name: np.lib.format.open_memmap(path / f"{name}.npy", mode="w+",
                  dtype="float32", shape=(rows, 320, 48)) for name in TRAIN_CONDITIONS}
        ids = np.empty(rows, dtype=np.int64)
        fc = np.empty(rows, dtype=np.int64)
        fl = np.empty(rows, dtype=np.float64)
        fault = np.empty(rows, dtype=bool)
        partitions = np.empty(rows, dtype="U10")
        substitutions = {name: 0 for name in FAMILIES}
        exclusions = {name: 0 for name in FAMILIES}
        with zipfile.ZipFile(data / "hv_double_line_90kv_preprocessed_data.zip") as archive:
            for i, record in enumerate(ledger):
                sample = int(record["episode_id"])
                stream = membership[sample]
                frame = load_episode(archive, sample, record["waveform_sha256"])
                block = slice(i * 23, (i + 1) * 23)
                for name in TRAIN_CONDITIONS:
                    spec = condition_spec(name, None if name == "clean" else 20,
                                          fold=fold, realization=0, stream=stream)
                    x, cls, loc, mask, info = windows_for_episode(frame, labels.loc[sample], sample,
                                                                  condition=spec, stream=stream, topology_aware=True)
                    if len(x) != 23:
                        raise ValueError(f"unexpected window count for episode {sample}")
                    if name == "clean":
                        ids[block], fc[block], fl[block], fault[block], partitions[block] = sample, cls, loc, mask, stream
                    elif not (np.array_equal(fc[block], cls) and np.array_equal(fl[block], loc)
                              and np.array_equal(fault[block], mask)):
                        raise ValueError("noise changed labels")
                    arrays[name][block] = x
                    if name != "clean":
                        substitutions[name] += len(info["substituted_channels"])
                        exclusions[name] += len(info["excluded_channels"])
                if (i + 1) % 100 == 0:
                    print(f"prepared {i + 1}/{len(ledger)} episodes", flush=True)
        for array in arrays.values():
            array.flush()
        arrays.clear()
        np.savez(path / "labels.npz", ids=ids, fc=fc, fl=fl, fault=fault, split=partitions)
        names = ["labels.npz", *(f"{name}.npy" for name in TRAIN_CONDITIONS)]
        write_json(path / "manifest.json", {"kind": "noise-study-fold-v2", "fold": fold,
            "noise_policy": "exclude_off_b_line_currents_v1",
            "ledger_sha256": LEDGER_SHA, "labels_sha256": LABEL_SHA, "software": identity,
            "substitution_counts": substitutions, "excluded_channel_counts": exclusions,
            "files": {name: digest(path / name) for name in names}})
        if study_identity(wheel) != identity:
            raise ValueError("software changed during preparation")
        os.rename(path, out)


def verify(run, *, wheel, required):
    """Verify the run identity and all files required by an operation."""
    run = Path(run)
    manifest = json.loads((run / "manifest.json").read_text())
    if (manifest.get("kind") != "noise-study-fold-v2" or
            manifest.get("noise_policy") != "exclude_off_b_line_currents_v1" or manifest.get("fold") not in FOLDS
            or manifest.get("ledger_sha256") != LEDGER_SHA or manifest.get("labels_sha256") != LABEL_SHA):
        raise ValueError("invalid study manifest")
    if manifest.get("software") != study_identity(wheel):
        raise ValueError("study wheel or runtime changed")
    for name in required:
        if name not in manifest["files"] or digest(run / name) != manifest["files"][name]:
            raise ValueError(f"study input changed: {name}")
    return manifest


def fit(run, *, task, condition, model_seed, wheel, max_epochs=2000, patience=20, hidden_layers=None):
    """Fit one uniquely identified model and publish it only after verification."""
    run = Path(run)
    if task not in TASKS or condition not in TRAIN_CONDITIONS or model_seed not in MODEL_SEEDS:
        raise ValueError("fit outside approved design")
    required = ("labels.npz", f"{condition}.npy")
    manifest = verify(run, wheel=wheel, required=required)
    out = run / "fits" / f"{task}-{condition}-{model_seed}"
    if out.exists():
        raise ValueError("fit already exists")
    with np.load(run / "labels.npz", allow_pickle=False) as labels:
        eligible = np.ones(len(labels[task]), dtype=bool) if task == "fc" else labels["fault"]
        train = np.flatnonzero((labels["split"] == "train") & eligible)
        val = np.flatnonzero((labels["split"] == "validation") & eligible)
        y = labels[task].copy()
    x = np.load(run / f"{condition}.npy", mmap_mode="r")
    scaler, model, report = fit_grouped(x[train], y[train], x[val], y[val], task=task,
        seed=model_seed, max_epochs=max_epochs, patience=patience, hidden_layers=hidden_layers)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".study-fit-", dir=out.parent) as tmp:
        path = Path(tmp)
        joblib.dump((scaler, model), path / "model.joblib")
        write_json(path / "receipt.json", {"kind": "noise-study-fit-v1", "fold": manifest["fold"],
            "task": task, "condition": condition, "model_seed": model_seed,
            "manifest_sha256": digest(run / "manifest.json"), "model_sha256": digest(path / "model.joblib"),
            "training": report, "max_epochs": max_epochs, "patience": patience, "hidden_layers": hidden_layers})
        verify(run, wheel=wheel, required=required)
        os.rename(path, out)


def evaluate(run, data, ledger_path, *, task, train_condition, model_seed,
             condition, level, realization, wheel):
    """Evaluate one predeclared case on authenticated outer-fold test episodes."""
    from sklearn.metrics import f1_score, mean_absolute_error
    from .noise_study_design import Evaluation, Fit, bounded_topology_evaluations, evaluations

    run, data, ledger_path = Path(run), Path(data), Path(ledger_path)
    manifest = verify(run, wheel=wheel, required=("labels.npz",))
    fold = manifest["fold"]
    case = Evaluation(Fit(fold, model_seed, task, train_condition), condition, level, realization)
    if case not in evaluations() and case not in bounded_topology_evaluations():
        raise ValueError("evaluation outside approved matrix")
    suffix = "clean" if condition == "clean" else f"{condition}-{level}db-r{realization}"
    fit_dir = run / "fits" / f"{task}-{train_condition}-{model_seed}"
    out = run / "evaluations" / f"{task}-{train_condition}-{model_seed}-{suffix}"
    if out.exists():
        raise ValueError("evaluation already exists")
    manifest_hash = digest(run / "manifest.json")
    fit_receipt = json.loads((fit_dir / "receipt.json").read_text())
    model_path = fit_dir / "model.joblib"
    model_hash = digest(model_path)
    if (fit_receipt.get("kind") != "noise-study-fit-v1" or
        fit_receipt.get("manifest_sha256") != manifest_hash or
        fit_receipt.get("model_sha256") != model_hash or
        (fit_receipt.get("max_epochs"), fit_receipt.get("patience"), fit_receipt.get("hidden_layers")) != (2000, 20, None) or
        (fit_receipt.get("fold"), fit_receipt.get("task"), fit_receipt.get("condition"),
         fit_receipt.get("model_seed")) != (fold, task, train_condition, model_seed)):
        raise ValueError("fit receipt mismatch")
    ledger = trusted_ledger(ledger_path)
    label_path = data / "hv_double_line_90kv_labels.csv"
    if digest(label_path) != LABEL_SHA:
        raise ValueError("labels checksum mismatch")
    labels = pd.read_csv(label_path).set_index("sample_id")
    archive_path = data / "hv_double_line_90kv_preprocessed_data.zip"
    archive_hash = digest(archive_path)
    scaler, model = joblib.load(model_path)
    spec = condition_spec(condition, level, fold=fold,
                          realization=0 if realization is None else realization, stream="test")
    episode_ids, positions, targets, predictions = [], [], [], []
    with zipfile.ZipFile(archive_path) as archive:
        for record in ledger:
            if int(record["fold"]) != fold:
                continue
            sample = int(record["episode_id"])
            frame = load_episode(archive, sample, record["waveform_sha256"])
            x, cls, loc, mask, _ = windows_for_episode(frame, labels.loc[sample], sample,
                                                        condition=spec, stream="test", topology_aware=True)
            selected = np.arange(len(x)) if task == "fc" else np.flatnonzero(mask)
            if len(x) != 23:
                raise ValueError("unexpected window count")
            if not len(selected):
                continue
            target = cls[selected] if task == "fc" else loc[selected]
            prediction = model.predict(scaler.transform(x[selected].reshape(len(selected), -1)))
            episode_ids.extend([sample] * len(selected))
            positions.extend(selected.tolist())
            targets.extend(target.tolist())
            predictions.extend(prediction.tolist())
    if not targets:
        raise ValueError("no eligible test windows")
    score = float(f1_score(targets, predictions, average="macro", zero_division=0)
                  if task == "fc" else mean_absolute_error(targets, predictions))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".study-eval-", dir=out.parent) as tmp:
        path = Path(tmp)
        np.savez_compressed(path / "predictions.npz", episode_id=episode_ids, window=positions,
                            target=targets, prediction=predictions)
        write_json(path / "receipt.json", {"kind": "noise-study-evaluation-v1", "fold": fold,
            "task": task, "train_condition": train_condition, "model_seed": model_seed,
            "condition": condition, "snr_db": level, "realization": realization,
            "metric": score, "manifest_sha256": manifest_hash, "model_sha256": model_hash,
            "archive_sha256": archive_hash, "predictions_sha256": digest(path / "predictions.npz")})
        verify(run, wheel=wheel, required=("labels.npz",))
        if (digest(run / "manifest.json") != manifest_hash or digest(model_path) != model_hash or
                digest(label_path) != LABEL_SHA or digest(archive_path) != archive_hash):
            raise ValueError("study input changed during evaluation")
        trusted_ledger(ledger_path)
        os.rename(path, out)
    return score


def main():
    """Run one explicitly selected preparation, fit or evaluation operation."""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--data", type=Path, required=True)
    prep.add_argument("--ledger", type=Path, required=True)
    prep.add_argument("--run", type=Path, required=True)
    prep.add_argument("--wheel", type=Path, required=True)
    prep.add_argument("--fold", type=int, choices=FOLDS, required=True)
    for name in ("fit", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--run", type=Path, required=True)
        command.add_argument("--wheel", type=Path, required=True)
        command.add_argument("--task", choices=TASKS, required=True)
        command.add_argument("--train-condition", choices=TRAIN_CONDITIONS, required=True)
        command.add_argument("--model-seed", type=int, choices=MODEL_SEEDS, required=True)
        if name == "evaluate":
            command.add_argument("--data", type=Path, required=True)
            command.add_argument("--ledger", type=Path, required=True)
            command.add_argument("--condition", choices=TRAIN_CONDITIONS, required=True)
            command.add_argument("--snr-db", type=int, choices=(10, 20, 30))
            command.add_argument("--realization", type=int, choices=(0, 1, 2))
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.data, args.ledger, args.run, fold=args.fold, wheel=args.wheel)
    elif args.command == "fit":
        fit(args.run, task=args.task, condition=args.train_condition,
            model_seed=args.model_seed, wheel=args.wheel)
    else:
        result = evaluate(args.run, args.data, args.ledger, task=args.task,
            train_condition=args.train_condition, model_seed=args.model_seed,
            condition=args.condition, level=args.snr_db, realization=args.realization, wheel=args.wheel)
        print(json.dumps({"metric": result}))


if __name__ == "__main__":
    main()
