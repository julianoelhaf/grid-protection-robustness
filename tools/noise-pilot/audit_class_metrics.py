"""Summarize class-level F1 for the paired classification pilot."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score

p = argparse.ArgumentParser()
p.add_argument("--run", type=Path, required=True)
a = p.parse_args()
rows = []
for condition in ("clean", "white", "power_law", "narrowband"):
    path = a.run / "evaluations" / f"fc-{condition}" / "predictions.npz"
    with np.load(path, allow_pickle=False) as d:
        y = d["target"]
        classes = np.unique(y)
        for model in ("clean",) if condition == "clean" else ("clean", condition):
            values = f1_score(y, d[model], labels=classes, average=None, zero_division=0)
            rows.append({"condition": condition, "model": model,
                         "class_f1": {int(k): round(float(v), 6) for k, v in zip(classes, values)}})
print(json.dumps(rows, indent=2))
