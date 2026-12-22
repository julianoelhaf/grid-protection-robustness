"""Count validation prediction transitions without treating a change as harm."""
import argparse
import json
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--diagnostic", type=Path, required=True)
a = p.parse_args()
report = json.loads((a.diagnostic / "diagnostic.json").read_text())
with np.load(a.diagnostic / "predictions.npz", allow_pickle=False) as d:
    y, ids, clean = d["y_fc"], d["ids"], d["clean_fc"]
    good = clean == y
    out = {}
    for key in ("20", "15", "10"):
        noisy = d[f"{key}_fc"]
        degraded = good & (noisy != y)
        improved = ~good & (noisy == y)
        other_change = ~good & (noisy != y) & (noisy != clean)
        out[key] = {"correct_to_wrong_windows": int(degraded.sum()),
                    "correct_to_wrong_episodes": int(len(np.unique(ids[degraded]))),
                    "wrong_to_correct_windows": int(improved.sum()),
                    "wrong_to_correct_episodes": int(len(np.unique(ids[improved]))),
                    "wrong_to_different_wrong_windows": int(other_change.sum())}
print(json.dumps(out, indent=2))
