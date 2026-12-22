"""Plot a few exploratory validation windows whose class predictions changed."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from grid_protection_stress.noise_pilot import digest, verify
from validation_white_diagnostic import scale_white

p = argparse.ArgumentParser()
p.add_argument("--run", type=Path, required=True)
p.add_argument("--diagnostic", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
if a.out.exists():
    raise ValueError("choose a new output directory")
manifest = json.loads((a.diagnostic / "diagnostic.json").read_text())
if digest(a.diagnostic / "predictions.npz") != manifest["prediction_sha256"]:
    raise ValueError("diagnostic prediction checksum mismatch")
verify(a.run, {"clean.npy", "white.npy", "labels.npz"})
if digest(a.run / "manifest.json") != manifest["original_manifest_sha256"]:
    raise ValueError("pilot manifest changed")
with (a.diagnostic / "changed_examples.csv").open(newline="") as f:
    examples = list(csv.DictReader(f))
selected, seen = [], set()
for row in examples:
    if int(row["row_index"]) not in seen:
        seen.add(int(row["row_index"]))
        selected.append(row)
    if len(selected) == 3:
        break
x = np.load(a.run / "clean.npy", mmap_mode="r")
w = np.load(a.run / "white.npy", mmap_mode="r")
a.out.mkdir(parents=True)
t = np.arange(320) / 6400 * 1000
for number, item in enumerate(selected, 1):
    idx = int(item["row_index"])
    clean, white = x[idx], w[idx]
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), constrained_layout=True)
    for ax, col, title, unit in ((axes[0], 0, "Current, relay 1 phase L1", "A"),
                                  (axes[1], 3, "Voltage, relay 1 phase L1", "V")):
        ax.plot(t, clean[:, col], color="black", linewidth=1.2, label="clean")
        for db, color in ((20, "#0072b2"), (15, "#e69f00"), (10, "#d55e00")):
            noisy = scale_white(clean, white, db)
            ax.plot(t, noisy[:, col], color=color, alpha=.7, linewidth=.7, label=f"{db} dB")
        ax.set(title=title, ylabel=unit)
        ax.legend(ncol=4, frameon=False, fontsize=8)
    for db, color in ((20, "#0072b2"), (15, "#e69f00"), (10, "#d55e00")):
        noisy = scale_white(clean, white, db)
        axes[2].plot(t, noisy[:, 0] - clean[:, 0], color=color, alpha=.8, linewidth=.8, label=f"{db} dB")
    axes[2].set(title="Added current noise", ylabel="A", xlabel="Time in 50 ms window (ms)")
    axes[2].legend(ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f"Validation episode {item['sample_id']}: class {item['true_class']}, "
                 f"clean prediction {item['clean_prediction']}, {item['level_db']} dB prediction {item['noisy_prediction']}", fontsize=10)
    fig.savefig(a.out / f"validation-example-{number:02d}.png", dpi=140)
    plt.close(fig)
(a.out / "README.md").write_text("# Exploratory validation examples\n\nSelected because a classification prediction changed under noise. This selection is not representative. Validation episodes were used for early stopping.\n")
