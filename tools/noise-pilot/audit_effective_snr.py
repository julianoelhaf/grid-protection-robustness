"""Describe achieved window-level noise relative to the waveform on pilot test episodes."""
import argparse
import json
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--run", type=Path, required=True)
p.add_argument("--max-episodes", type=int, default=200)
a = p.parse_args()
with np.load(a.run / "labels.npz", allow_pickle=False) as d:
    ids, split, fault = d["ids"], d["split"], d["fault"]
    selected = np.unique(ids[split == "test"])[:a.max_episodes]
    rows = np.flatnonzero((split == "test") & np.isin(ids, selected))
    status = fault[rows]
x = np.load(a.run / "clean.npy", mmap_mode="r")
noisy = np.load(a.run / "white.npy", mmap_mode="r")
current = np.array([i for i in range(48) if i % 6 < 3])
voltage = np.array([i for i in range(48) if i % 6 >= 3])
results = {}
for kind, cols in (("current", current), ("voltage", voltage)):
    groups = {"onset": [], "other": []}
    for first in range(0, len(rows), 128):
        idx = rows[first:first + 128]
        clean = x[idx][:, :, cols].astype(np.float64)
        changed = noisy[idx][:, :, cols].astype(np.float64)
        rms = np.sqrt(np.mean(clean ** 2, axis=1))
        sigma = np.sqrt(np.mean((changed - clean) ** 2, axis=1))
        snr = np.full(rms.shape, np.nan)
        valid = (rms > 0) & (sigma > 0)
        snr[valid] = 20 * np.log10(rms[valid] / sigma[valid])
        on = status[first:first + 128]
        for name, mask in (("onset", on), ("other", ~on)):
            vals = snr[mask]
            groups[name].append(vals[np.isfinite(vals)])
    results[kind] = {}
    for name, chunks in groups.items():
        values = np.concatenate(chunks)
        results[kind][name] = {"channel_windows": len(values), "p10_db": float(np.percentile(values, 10)),
                               "median_db": float(np.median(values)), "p90_db": float(np.percentile(values, 90))}
print(json.dumps({"episodes": len(selected), "windows": len(rows), "results": results,
                  "note": "other includes pre-onset and later windows; zero-reference channels excluded"}, indent=2))
