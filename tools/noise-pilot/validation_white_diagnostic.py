"""Paired white-noise severity diagnostic on the pilot's validation episodes.

This is exploratory: the clean models used these episodes for early stopping.
It evaluates no held-out test episode and does not refit a model.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import f1_score, mean_absolute_error

from grid_protection_stress.noise_pilot import digest, verify


def scale_white(clean, white20, snr_db):
    """Use the same 20 dB perturbation for all three fixed severity levels."""
    if snr_db not in (20, 15, 10):
        raise ValueError("diagnostic levels are 20, 15, and 10 dB")
    if np.shape(clean) != np.shape(white20):
        raise ValueError("clean and white arrays must have the same shape")
    if snr_db == 20:
        return np.asarray(white20).copy()
    return (np.asarray(clean, dtype=np.float64) +
            (np.asarray(white20, dtype=np.float64) - clean) * 10 ** ((20 - snr_db) / 20)).astype(clean.dtype)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run, out = args.run, args.out
    if out.exists():
        raise ValueError("choose a new output directory")
    manifest = verify(run, {"clean.npy", "white.npy", "labels.npz"})
    models = {}
    for task in ("fc", "fl"):
        folder = run / "fits" / f"{task}-clean"
        receipt = json.loads((folder / "receipt.json").read_text())
        if receipt["manifest_sha256"] != digest(run / "manifest.json") or receipt["model_sha256"] != digest(folder / "model.joblib"):
            raise ValueError(f"model receipt mismatch: {task}")
        models[task] = joblib.load(folder / "model.joblib")
    with np.load(run / "labels.npz", allow_pickle=False) as d:
        ids, split, fault, fc, fl = (d[k].copy() for k in ("ids", "split", "fault", "fc", "fl"))
    rows = np.flatnonzero(split == "validation")
    if not len(rows) or np.any(split[rows] != "validation"):
        raise ValueError("no validation windows")
    clean = np.load(run / "clean.npy", mmap_mode="r")
    white = np.load(run / "white.npy", mmap_mode="r")
    predictions = {name: {"fc": [], "fl": []} for name in ("clean", "20", "15", "10")}
    snr = {str(level): {quantity: [] for quantity in ("current", "voltage")} for level in (20, 15, 10)}
    class_indices = {"current": np.array([i for i in range(48) if i % 6 < 3]),
                     "voltage": np.array([i for i in range(48) if i % 6 >= 3])}
    for start in range(0, len(rows), 128):
        index = rows[start:start + 128]
        a, b = clean[index], white[index]
        fault_mask = fault[index]
        for level in (None, 20, 15, 10):
            key = "clean" if level is None else str(level)
            x = a if level is None else scale_white(a, b, level)
            scaler, model = models["fc"]
            predictions[key]["fc"].append(model.predict(scaler.transform(x.reshape(len(x), -1))))
            scaler, model = models["fl"]
            if fault_mask.any():
                f = x[fault_mask]
                predictions[key]["fl"].append(model.predict(scaler.transform(f.reshape(len(f), -1))))
            if level is not None:
                for quantity, cols in class_indices.items():
                    # Distribution over nonzero signal channel-windows; values are
                    # computed from exactly the float32 model inputs.
                    c = a[:, :, cols].astype(np.float64)
                    delta = x[:, :, cols].astype(np.float64) - c
                    signal_rms = np.sqrt(np.mean(c ** 2, axis=1))
                    noise_rms = np.sqrt(np.mean(delta ** 2, axis=1))
                    valid = (signal_rms > 0) & (noise_rms > 0) & fault_mask[:, None]
                    ratios = 20 * np.log10(signal_rms[valid] / noise_rms[valid])
                    snr[key][quantity].append(ratios)
    for values in predictions.values():
        for task in values:
            values[task] = np.concatenate(values[task])
    ids_val, y_fc, y_fl = ids[rows], fc[rows], fl[rows][fault[rows]]
    ids_fl = ids_val[fault[rows]]
    baseline = predictions["clean"]["fc"]
    results = {}
    for level in ("clean", "20", "15", "10"):
        cls, loc = predictions[level]["fc"], predictions[level]["fl"]
        classes = np.unique(y_fc)
        f1s = f1_score(y_fc, cls, labels=classes, average=None, zero_division=0)
        changed = cls != baseline
        wrong = cls != y_fc
        episode_mae = [float(np.mean(np.abs(loc[ids_fl == ep] - y_fl[ids_fl == ep]))) for ep in np.unique(ids_fl)]
        results[level] = {"classification_macro_f1": float(f1_score(y_fc, cls, average="macro", zero_division=0)),
            "classification_errors": int(wrong.sum()), "classification_episodes_any_error": int(len(np.unique(ids_val[wrong]))),
            "episodes_prediction_changed_vs_clean": int(len(np.unique(ids_val[changed]))),
            "class_f1": {str(c): float(v) for c, v in zip(classes, f1s)},
            "localization_mae_percent_line": float(mean_absolute_error(y_fl, loc)),
            "localization_episode_mean_mae_percent_line": float(np.mean(episode_mae))}
        if level != "clean":
            results[level]["onset_snr_db"] = {}
            for quantity in class_indices:
                data = np.concatenate(snr[level][quantity])
                results[level]["onset_snr_db"][quantity] = {
                    "channel_windows": int(len(data)), "p10": float(np.percentile(data, 10)),
                    "median": float(np.median(data)), "p90": float(np.percentile(data, 90))}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".validation-diagnostic-", dir=out.parent) as temp:
        staging = Path(temp)
        np.savez_compressed(staging / "predictions.npz", rows=rows, ids=ids_val, fault=fault[rows],
                            y_fc=y_fc, y_fl=y_fl,
                            **{f"{level}_{task}": values[task] for level, values in predictions.items() for task in values})
        examples = []
        for level in ("20", "15", "10"):
            changes = np.flatnonzero(predictions[level]["fc"] != baseline)
            for k in changes[:3]:
                examples.append({"level_db": int(level), "sample_id": int(ids_val[k]),
                    "row_index": int(rows[k]), "true_class": int(y_fc[k]),
                    "clean_prediction": int(baseline[k]), "noisy_prediction": int(predictions[level]["fc"][k])})
        payload = {"purpose": "exploratory validation; validation used for early stopping",
            "levels_db": [20, 15, 10], "reference_db": 20, "test_rows_used": 0,
            "validation_episodes": int(len(np.unique(ids_val))), "classification_windows": int(len(y_fc)),
            "localization_windows": int(len(y_fl)), "original_manifest_sha256": digest(run / "manifest.json"),
            "input_hashes": {name: manifest["files"][name] for name in ("clean.npy", "white.npy", "labels.npz")},
            "model_hashes": {task: digest(run / "fits" / f"{task}-clean" / "model.joblib") for task in models},
            "prediction_sha256": digest(staging / "predictions.npz"), "results": results, "changed_examples": examples}
        (staging / "diagnostic.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        with (staging / "changed_examples.csv").open("w", newline="") as f:
            columns = ("level_db", "sample_id", "row_index", "true_class", "clean_prediction", "noisy_prediction")
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader(); writer.writerows(examples)
        verify(run, {"clean.npy", "white.npy", "labels.npz"})
        if any(digest(run / "fits" / f"{task}-clean" / "model.joblib") != payload["model_hashes"][task] for task in models):
            raise ValueError("clean model changed during diagnostic")
        if out.exists():
            raise ValueError("output appeared during diagnostic")
        os.rename(staging, out)
    print(json.dumps({"status": "complete", "out": str(out), "results": results}, indent=2), flush=True)


if __name__ == "__main__":
    main()
