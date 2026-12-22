"""Recompute paired classification metrics from the pilot predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score

p = argparse.ArgumentParser()
p.add_argument("--run", type=Path, required=True)
a = p.parse_args()
reference = None
reference_labels = None
results = {}
for condition in ("clean", "white", "power_law", "narrowband"):
    folder = a.run / "evaluations" / f"fc-{condition}"
    receipt = json.loads((folder / "receipt.json").read_text())
    path = folder / "predictions.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != receipt["predictions_sha256"]:
        raise ValueError(f"prediction checksum mismatch: {condition}")
    with np.load(path, allow_pickle=False) as data:
        indices, y = data["indices"], data["target"]
        if reference is None:
            reference, reference_labels = indices.copy(), y.copy()
        if not (np.array_equal(reference, indices) and np.array_equal(reference_labels, y)):
            raise ValueError(f"held-out rows or targets differ: {condition}")
        metrics = {name: float(f1_score(y, data[name], average="macro", zero_division=0))
                   for name in receipt["metrics"]}
        if any(not np.isclose(value, receipt["metrics"][name], atol=1e-12, rtol=0)
               for name, value in metrics.items()):
            raise ValueError(f"metrics differ: {condition}")
        results[condition] = metrics
print(json.dumps({"test_windows": len(reference), "results": results}, indent=2))
