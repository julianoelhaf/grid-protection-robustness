"""Check every clean pilot waveform window against the existing release cache."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--run", type=Path, required=True)
p.add_argument("--partition", type=Path, required=True)
a = p.parse_args()
metadata = json.loads(Path(str(a.partition) + ".meta.json").read_text())
release = np.memmap(a.partition, dtype=metadata["dtype"], mode="r", shape=tuple(metadata["shape"]))
pilot = np.load(a.run / "clean.npy", mmap_mode="r")
if pilot.shape != release.shape:
    raise ValueError(f"shape mismatch: {pilot.shape} != {release.shape}")
for start in range(0, len(pilot), 512):
    if not np.array_equal(pilot[start:start + 512], release[start:start + 512]):
        raise ValueError(f"waveform mismatch in rows {start}..{min(start + 512, len(pilot))}")
labels = pd.read_parquet(a.partition.parent / "y_hv_double_line_90kv_W0p050_S0p005.parquet")
with np.load(a.run / "labels.npz", allow_pickle=False) as pilot_labels:
    if not np.array_equal(labels.sample_id.to_numpy(), pilot_labels["ids"]):
        raise ValueError("episode row order differs")
print(f"PASS: {len(pilot)} clean windows and episode ids match the release cache")
