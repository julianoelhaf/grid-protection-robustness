"""Verify a complete fold/seed rehearsal before reporting its results."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, mean_absolute_error

from grid_protection_stress.noise_pilot import digest
from grid_protection_stress.noise_study_design import bounded_topology_evaluations
from grid_protection_stress.noise_study_runner import verify


def audit(run, wheel, fold, model_seed):
    manifest = verify(run, wheel=wheel, required=("labels.npz",))
    if manifest["fold"] != fold:
        raise ValueError("fold mismatch")
    manifest_hash = digest(run / "manifest.json")
    cases = [case for case in bounded_topology_evaluations() if case.fit.fold == fold and case.fit.model_seed == model_seed]
    if len(cases) != 152:
        raise ValueError("invalid rehearsal matrix")
    seen = set()
    baselines = {}
    with np.load(run / "labels.npz", allow_pickle=False) as labels:
        for task in ("fc", "fl"):
            mask = labels["split"] == "test"
            if task == "fl":
                mask = mask & labels["fault"]
            positions = np.flatnonzero(mask)
            baselines[task] = (labels["ids"][positions].copy(), positions % 23, labels[task][positions].copy())
    archive_hashes = set()
    results = []
    for case in cases:
        fit = case.fit
        suffix = "clean" if case.condition == "clean" else f"{case.condition}-{case.snr_db}db-r{case.realization}"
        name = f"{fit.task}-{fit.train_condition}-{model_seed}-{suffix}"
        if name in seen:
            raise ValueError("duplicate evaluation")
        seen.add(name)
        folder = run / "evaluations" / name
        receipt = json.loads((folder / "receipt.json").read_text())
        expected = (fold, fit.task, fit.train_condition, model_seed, case.condition, case.snr_db, case.realization)
        actual = tuple(receipt.get(k) for k in ("fold", "task", "train_condition", "model_seed", "condition", "snr_db", "realization"))
        fit_path = run / "fits" / f"{fit.task}-{fit.train_condition}-{model_seed}" / "model.joblib"
        if (receipt.get("kind") != "noise-study-evaluation-v1" or actual != expected or
            receipt.get("manifest_sha256") != manifest_hash or receipt.get("model_sha256") != digest(fit_path) or
            receipt.get("predictions_sha256") != digest(folder / "predictions.npz")):
            raise ValueError(f"receipt mismatch: {name}")
        archive_hashes.add(receipt["archive_sha256"])
        with np.load(folder / "predictions.npz", allow_pickle=False) as data:
            identity = (data["episode_id"].copy(), data["window"].copy(), data["target"].copy())
            if fit.task in baselines:
                if any(not np.array_equal(a, b) for a, b in zip(identity, baselines[fit.task])):
                    raise ValueError(f"test rows or labels differ: {name}")
            else:
                baselines[fit.task] = identity
            metric = (f1_score(data["target"], data["prediction"], average="macro", zero_division=0)
                      if fit.task == "fc" else mean_absolute_error(data["target"], data["prediction"]))
        if not np.isclose(metric, receipt["metric"], rtol=0, atol=1e-12):
            raise ValueError(f"metric mismatch: {name}")
        results.append({"case": name, "metric": float(metric)})
    if len(archive_hashes) != 1:
        raise ValueError("evaluations used different source archives")
    return {"status": "PASS", "fold": fold, "model_seed": model_seed,
            "evaluations": len(results), "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--model-seed", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.run, args.wheel, args.fold, args.model_seed), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
