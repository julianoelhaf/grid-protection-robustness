"""Render provisional pilot outputs after verifying saved prediction evidence."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score, mean_absolute_error
from grid_protection_stress.noise_pilot import CONDITIONS, digest

p = argparse.ArgumentParser()
p.add_argument("--run", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
summary = json.loads((a.run / "pilot-summary.json").read_text())
if summary["fold"] != 1 or summary["test_realizations"] != 1:
    raise ValueError("unexpected pilot protocol")
rows = []
for item in summary["results"]:
    task, condition = item["task"], item["condition"]
    folder = a.run / "evaluations" / f"{task}-{condition}"
    receipt = json.loads((folder / "receipt.json").read_text())
    if digest(folder / "predictions.npz") != receipt["predictions_sha256"]:
        raise ValueError("prediction checksum mismatch")
    with np.load(folder / "predictions.npz", allow_pickle=False) as data:
        metrics = {name: float(f1_score(data["target"], data[name], average="macro", zero_division=0)
                   if task == "fc" else mean_absolute_error(data["target"], data[name]))
                   for name in receipt["metrics"]}
        if any(not np.isclose(metrics[k], receipt["metrics"][k], rtol=1e-12, atol=1e-12) for k in metrics):
            raise ValueError("metrics do not match prediction evidence")
        rows.append(dict(task=task, condition=condition, clean_trained=metrics["clean"],
                         condition_trained=metrics.get(condition),
                         test_episodes=len(np.unique(data["ids"])), test_windows=len(data["target"])))
if a.out.exists():
    raise ValueError("choose a new report directory")
a.out.mkdir(parents=True)
with (a.out / "pilot-results.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
for ax, task, ylabel in zip(axes, ("fc", "fl"), ("Macro F1 (higher is better)", "MAE, % of line length (lower is better)")):
    data = [r for r in rows if r["task"] == task]
    x = np.arange(len(data)); width = .34
    ax.bar(x - width/2, [r["clean_trained"] for r in data], width, label="Clean-trained", color="#0072b2")
    ax.bar(x[1:] + width/2, [r["condition_trained"] for r in data[1:]], width,
           label="Condition-trained", color="#d55e00")
    ax.set_xticks(x, [r["condition"].replace("_", " ") for r in data], rotation=20)
    ax.set_ylabel(ylabel); ax.set_title("Fault classification" if task == "fc" else "Fault localization")
    ax.legend(frameon=False, fontsize=8)
fig.suptitle("PROTECT-90 noise pilot — one fold, one realization", fontsize=12)
fig.savefig(a.out / "pilot-results.svg")
(a.out / "README.md").write_text("# Preliminary noise pilot\n\nOne fold, one model seed and one test-noise realization. Synthetic 20 dB conditions; not hardware-calibrated. The grouped validation and early stopping differ from the DPSP rerun. Results do not establish trip security or certification.\n")
print(f"Wrote {a.out}")
