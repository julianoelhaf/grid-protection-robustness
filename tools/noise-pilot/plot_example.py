"""Plot one illustrative pre-fault window and its additive noise spectrum."""
import argparse
import csv
from pathlib import Path
import zipfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from grid_protection_stress.noise_pilot_data import load_episode, windows_for_episode
from grid_protection_stress.noise_pilot import CONDITIONS, digest, LABEL_SHA, trusted_ledger

p = argparse.ArgumentParser()
p.add_argument("--data", type=Path, required=True)
p.add_argument("--folds", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
labels_path = a.data / "hv_double_line_90kv_labels.csv"
if digest(labels_path) != LABEL_SHA:
    raise ValueError("labels checksum mismatch")
labels = pd.read_csv(labels_path).set_index("sample_id")
ledger = {int(row["episode_id"]): row for row in trusted_ledger(a.folds)}
sample = 1710
with zipfile.ZipFile(a.data / "hv_double_line_90kv_preprocessed_data.zip") as z:
    frame = load_episode(z, sample, ledger[sample]["waveform_sha256"])
clean = windows_for_episode(frame, labels.loc[sample], sample)[0][0, :, 0]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5), constrained_layout=True)
t = np.arange(len(clean)) / 6400 * 1000
ax1.plot(t, clean, color="black", linewidth=1.5, label="Clean")
for name, color in (("white", "#0072b2"), ("power_law", "#d55e00"), ("narrowband", "#009e73")):
    noisy = windows_for_episode(frame, labels.loc[sample], sample,
                                 condition=CONDITIONS[name])[0][0, :, 0]
    ax1.plot(t, noisy, alpha=.7, linewidth=.8, label=name.replace("_", " "))
    n = noisy.astype(float) - clean
    ax2.plot(np.fft.rfftfreq(len(n), 1 / 6400), np.abs(np.fft.rfft(n)) / len(n),
             color=color, linewidth=1, label=name.replace("_", " "))
ax1.set(xlabel="Time within window (ms)", ylabel="Current (A)",
        title="Illustrative pre-fault window, episode 1710")
ax1.legend(ncol=2, frameon=False)
ax2.set(xlabel="Frequency (Hz)", ylabel="Noise amplitude (A)", xlim=(0, 1000))
ax2.legend(ncol=3, frameon=False)
fig.savefig(a.out, dpi=160)
