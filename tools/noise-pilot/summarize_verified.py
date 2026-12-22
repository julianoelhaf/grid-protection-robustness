"""Verify and summarize completed one-fold pilot results."""
import argparse
import json
from pathlib import Path
import numpy as np
from grid_protection_stress.noise_pilot import CONDITIONS, digest, verify

p = argparse.ArgumentParser()
p.add_argument("--run", type=Path, required=True)
p.add_argument("--wheel", type=Path, required=True)
a = p.parse_args()
manifest = verify(a.run, wheel_path=a.wheel)
if manifest["subset"]:
    raise ValueError("a subset smoke cannot be reported as a full-fold pilot")
rows = []
for task in ("fc", "fl"):
    for condition in CONDITIONS:
        folder = a.run / "evaluations" / f"{task}-{condition}"
        receipt = json.loads((folder / "receipt.json").read_text())
        if receipt["manifest_sha256"] != digest(a.run / "manifest.json"):
            raise ValueError(f"manifest changed: {folder}")
        if receipt["predictions_sha256"] != digest(folder / "predictions.npz"):
            raise ValueError(f"predictions changed: {folder}")
        with np.load(folder / "predictions.npz", allow_pickle=False) as data:
            rows.append({"task": task, "condition": condition, "metrics": receipt["metrics"],
                         "test_windows": len(data["target"]),
                         "test_episodes": len(np.unique(data["ids"]))})
out = a.run / "pilot-summary.json"
if out.exists():
    raise ValueError("summary already exists")
tmp = a.run / ".pilot-summary.tmp"
tmp.write_text(json.dumps({"fold": 1, "model_seeds": 1, "test_realizations": 1,
                           "conditions": manifest["conditions"], "results": rows},
                          indent=2, allow_nan=False) + "\n")
tmp.replace(out)
print(out.read_text())
