"""Check rehearsal preparation against the frozen fold-one pilot inputs."""

import argparse
import json
from pathlib import Path

import numpy as np

from grid_protection_stress.noise_pilot import digest
from grid_protection_stress.noise_study_runner import verify

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--run", type=Path, required=True)
p.add_argument("--pilot", type=Path, required=True)
p.add_argument("--wheel", type=Path, required=True)
a = p.parse_args()
manifest = verify(a.run, wheel=a.wheel,
                  required=("labels.npz", "clean.npy", "white.npy", "power_law.npy", "narrowband.npy"))
if manifest["fold"] != 1:
    raise ValueError("rehearsal must use fold one")
if any(n != 53142 for n in manifest["excluded_channel_counts"].values()):
    raise ValueError("off-line current exclusion count differs from topology audit")
if any(manifest["substitution_counts"].values()):
    raise ValueError("unexpected zero-reference fallback remains")
pilot = json.loads((a.pilot / "manifest.json").read_text())
if digest(a.pilot / "clean.npy") != pilot["files"]["clean.npy"]:
    raise ValueError("pilot clean cache changed")
if manifest["files"]["clean.npy"] != pilot["files"]["clean.npy"]:
    raise ValueError("clean windows differ from pilot")
with np.load(a.run / "labels.npz", allow_pickle=False) as new, np.load(a.pilot / "labels.npz", allow_pickle=False) as old:
    if set(new.files) != set(old.files):
        raise ValueError("label fields differ from pilot")
    for key in new.files:
        if not np.array_equal(new[key], old[key]):
            raise ValueError(f"fold split or label mismatch: {key}")
print(json.dumps({"status": "PASS", "fold": 1, "clean_sha256": manifest["files"]["clean.npy"],
                  "substitution_counts": manifest["substitution_counts"],
                  "excluded_channel_counts": manifest["excluded_channel_counts"],
                  "note": "training noise uses new independent stream seeds; noisy caches are not pilot-identical"}, indent=2))
