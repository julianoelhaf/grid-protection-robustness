"""Recompute validation-only diagnostic metrics from saved predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score, mean_absolute_error

p = argparse.ArgumentParser()
p.add_argument("--run", type=Path, required=True)
p.add_argument("--diagnostic", type=Path, required=True)
a = p.parse_args()
report = json.loads((a.diagnostic / "diagnostic.json").read_text())
pred_path = a.diagnostic / "predictions.npz"
if hashlib.sha256(pred_path.read_bytes()).hexdigest() != report["prediction_sha256"]:
    raise ValueError("prediction checksum mismatch")
with np.load(a.run / "labels.npz", allow_pickle=False) as labels, np.load(pred_path, allow_pickle=False) as d:
    rows = d["rows"]
    if np.any(labels["split"][rows] != "validation") or not np.array_equal(d["ids"], labels["ids"][rows]):
        raise ValueError("diagnostic includes non-validation rows or wrong episode ids")
    if not np.array_equal(d["y_fc"], labels["fc"][rows]):
        raise ValueError("classification labels differ")
    if not np.array_equal(d["y_fl"], labels["fl"][rows][labels["fault"][rows]]):
        raise ValueError("localization labels differ")
    for key in ("clean", "20", "15", "10"):
        f1 = float(f1_score(d["y_fc"], d[f"{key}_fc"], average="macro", zero_division=0))
        mae = float(mean_absolute_error(d["y_fl"], d[f"{key}_fl"]))
        expected = report["results"][key]
        if not (np.isclose(f1, expected["classification_macro_f1"], rtol=0, atol=1e-12)
                and np.isclose(mae, expected["localization_mae_percent_line"], rtol=0, atol=1e-12)):
            raise ValueError(f"metric mismatch: {key}")
    print(f"PASS: {len(rows)} validation windows; all four classification and localization metrics verified")
