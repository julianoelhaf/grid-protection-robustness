"""Read-only source-to-cache and noise checks for selected PROTECT-90 episodes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from grid_protection_stress.noise_pilot_data import load_episode, windows_for_episode
from grid_protection_stress.noise_pilot import trusted_ledger


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--partition", type=Path, required=True)
    p.add_argument("--folds", type=Path, required=True)
    p.add_argument("--ids", type=int, nargs="+", default=[0, 1710, 5309])
    args = p.parse_args()
    ledger = {int(row["episode_id"]): row for row in trusted_ledger(args.folds)}
    label_path = args.data / "hv_double_line_90kv_labels.csv"
    if hashlib.sha256(label_path.read_bytes()).hexdigest() != "c1f35ae428894fea893514986d0e55685b66e96bec2d15299f1c7ba3ec93a402":
        raise ValueError("PROTECT-90 labels checksum mismatch")
    labels = pd.read_csv(label_path).set_index("sample_id")
    partition = args.partition
    meta = json.loads(Path(str(partition) + ".meta.json").read_text())
    x = np.memmap(partition, mode="r", dtype=meta["dtype"], shape=tuple(meta["shape"]))
    y = pd.read_parquet(partition.parent / "y_hv_double_line_90kv_W0p050_S0p005.parquet")
    results = []
    with zipfile.ZipFile(args.data / "hv_double_line_90kv_preprocessed_data.zip") as z:
        for sample in args.ids:
            frame = load_episode(z, sample, ledger[sample]["waveform_sha256"])
            clean, classes, locations, fault, _ = windows_for_episode(frame, labels.loc[sample], sample)
            rows = np.flatnonzero(y["sample_id"].to_numpy() == sample)
            if not np.array_equal(clean, x[rows]):
                raise ValueError(f"source/cache window mismatch for episode {sample}")
            for name, extra in (("white", {}), ("power_law", {"beta": 1.}),
                                ("narrowband", {"frequency_hz": 250.})):
                condition = dict(kind=name, seed=42, snr_db=20., **extra)
                noisy, cls2, loc2, fault2, info = windows_for_episode(frame, labels.loc[sample],
                                                                        sample, condition=condition)
                if not (np.array_equal(noisy[0, 32:], noisy[1, :-32]) and
                        np.array_equal(classes, cls2) and np.array_equal(locations, loc2) and
                        np.array_equal(fault, fault2)):
                    raise ValueError(f"episode continuity or labels changed: {sample}/{name}")
                results.append({"sample_id": sample, "fold": ledger[sample]["fold"],
                                "condition": name, "windows": len(clean),
                                "substituted_channels": info["substituted_channels"]})
    print(json.dumps({"status": "pass", "checks": results}, indent=2))


if __name__ == "__main__":
    main()
