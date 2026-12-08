"""Run the installed EUSIPCO smoke command through evidence publication and tamper detection."""

from importlib.metadata import entry_points
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from grid_protection_robustness import audit, execution, run_matrix
from grid_protection_robustness.jobs import read_json
from grid_protection_robustness.waveforms import digest


@pytest.fixture
def eusipco_release(tmp_path, monkeypatch):
    episodes = np.arange(100, 120)
    fold_ids = np.zeros(len(episodes), dtype=int)
    fault_types = np.zeros(len(episodes), dtype=int)
    for fold, (_, held_out) in enumerate(GroupKFold(n_splits=5).split(episodes, groups=episodes), 1):
        fold_ids[held_out] = fold
        fault_types[held_out] = np.arange(4)

    labels = pd.DataFrame({
        "sample_id": episodes,
        "sc_type": fault_types,
        "fault_target": np.where(fault_types % 2, "Line_1_2_b", "Line_1_2_a"),
        "phase_select": 0,
        "sc_location": 40.0,
        "t_evnt_start": 0.25001,
        "t_evnt_end": 0.6,
    })

    data = tmp_path / "input"
    samples = tmp_path / "samples"
    protocol_dir = tmp_path / "protocol"
    for directory in (data, samples, protocol_dir):
        directory.mkdir()
    labels_file = data / run_matrix.LABEL_FILE
    labels.to_csv(labels_file, index=False)

    relays = ((1, 1, 2), (2, 1, 2), (2, 2, 3), (3, 2, 3))
    channels = [
        f"Bus_{bus}_Line_{left:02d}_{right:02d}{circuit}_{quantity}_L{phase}_{unit}"
        for bus, left, right in relays
        for circuit in "AB"
        for quantity, unit in (("cur", "A"), ("vol", "V"))
        for phase in (1, 2, 3)
    ]
    rows = np.arange(1, run_matrix.RATE + 1)
    hashes = []
    for episode in episodes:
        sample = samples / f"{episode}.pkl"
        # Unique values per episode make a swapped waveform distinguishable from its metadata.
        values = (episode - episodes[0]) * 2**19 + rows[:, None] * 64 + np.arange(48)
        waveform = pd.DataFrame(values.astype("float32"), columns=channels)
        waveform.insert(0, "time_s", np.round(rows / run_matrix.RATE, 6))
        waveform.to_pickle(sample)
        hashes.append(digest(sample))

    expected = labels[["sample_id", "sc_type", "fault_target"]].rename(
        columns={"sample_id": "episode_id"}
    ).assign(fold=fold_ids, waveform_sha256=hashes)
    expected.to_csv(protocol_dir / "episode_folds.csv", index=False)
    expected[["episode_id"]].to_csv(protocol_dir / "smoke_episodes.csv", index=False)
    # Retain the shipped case matrix. Substitute only the frozen input receipts.
    (protocol_dir / "matrix.csv").write_bytes((run_matrix.REFERENCE / "matrix.csv").read_bytes())
    protocol = {**run_matrix.PROTOCOL, "labels_md5": digest(labels_file, "md5")}
    monkeypatch.setattr(run_matrix, "PROTOCOL", protocol)
    monkeypatch.setattr(run_matrix, "REFERENCE", protocol_dir)
    monkeypatch.setattr(run_matrix, "LABEL_COUNTS", labels.sc_type.value_counts().to_dict())
    monkeypatch.setattr(execution, "PROTOCOL", protocol)
    monkeypatch.setattr(execution, "REFERENCE", protocol_dir)
    monkeypatch.setattr(audit, "PROTOCOL_DIR", protocol_dir)
    return data, samples


def test_installed_eusipco_smoke_verifies_evidence_and_rejects_tampering(
    tmp_path, monkeypatch, eusipco_release
):
    console_entry, = entry_points(group="console_scripts", name="grid-protection-robustness")
    invoke = console_entry.load()
    data, samples = eusipco_release
    run = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", [
        "grid-protection-robustness", "eusipco", "smoke",
        "--data", str(data), "--sample-dir", str(samples), "--run", str(run), "--jobs", "1",
        "--window-backend", "legacy",
    ])
    invoke()

    rows = audit.read_rows(run / "smoke-cache" / "20" / "windows.csv", smoke=True)
    windows = np.load(run / "smoke-cache" / "20" / "x.npy", mmap_mode="r")[:len(rows)]
    np.testing.assert_array_equal((windows[:, 0, 0] // (2**19)).astype(int), rows.sample_id - 100)
    for case in (44, 62, 68, 86):
        result = run / "results" / f"{case:03d}"
        receipt = read_json(result / "STATUS.json")
        assert receipt["status"] == "complete"
        assert set(receipt["sha256"]) == {"fold-scores.csv", *(f"fold-{i}.npz" for i in range(1, 6))}
        for name, checksum in receipt["sha256"].items():
            assert digest(result / name) == checksum

    # Valid NumPy archive content plus trailing bytes is still a changed artifact.
    evidence = run / "results" / "044" / "fold-1.npz"
    marker = evidence.with_name("STATUS.json")
    original_receipt = marker.read_bytes()
    with evidence.open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(execution.DamagedCase, match="Damaged case 44:") as caught:
        invoke()
    assert "Checksum mismatch: fold-1.npz" in str(caught.value.__cause__)
    assert marker.read_bytes() == original_receipt
