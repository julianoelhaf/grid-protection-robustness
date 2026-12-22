import json
import numpy as np
import pytest
from grid_protection_stress.noise_pilot import CONDITIONS, LEDGER_SHA, digest, evaluate, fit, write_json


def test_paired_training_evaluation_and_mutation_guard(tmp_path, monkeypatch):
    monkeypatch.setattr("grid_protection_stress.noise_pilot.software_identity", lambda path: {"wheel_sha256": str(path)})
    rng = np.random.default_rng(42)
    x = rng.normal(size=(24, 320, 48)).astype("float32")
    split = np.array(["train"] * 16 + ["validation"] * 4 + ["test"] * 4)
    fc = np.tile([0, 1], 12)
    fault = np.ones(24, dtype=bool)
    np.savez(tmp_path / "labels.npz", ids=np.arange(24), fc=fc, fl=fc.astype(float), fault=fault, split=split)
    for name in CONDITIONS:
        np.save(tmp_path / f"{name}.npy", x if name == "clean" else x + .01)
    paths = ["labels.npz"] + [f"{n}.npy" for n in CONDITIONS]
    write_json(tmp_path / "manifest.json", {"conditions": CONDITIONS, "software": {"wheel_sha256": "test.whl"}, "ledger_sha256": LEDGER_SHA, "files": {p: digest(tmp_path / p) for p in paths}})
    for task in ("fc", "fl"):
        for condition in ("clean", "white"):
            fit(tmp_path, task, condition, wheel_path="test.whl", max_epochs=2, patience=1, hidden_layers=[4])
        evaluate(tmp_path, task, "white", wheel_path="test.whl")
        receipt = json.loads((tmp_path / "evaluations" / f"{task}-white" / "receipt.json").read_text())
        assert set(receipt["metrics"]) == {"clean", "white"}
        with np.load(tmp_path / "evaluations" / f"{task}-white" / "predictions.npz") as result:
            assert len(result["target"]) == 4
    with (tmp_path / "white.npy").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        fit(tmp_path, "fc", "white", wheel_path="test.whl", max_epochs=1)


def test_ledger_tampering_is_rejected_before_episode_loading(tmp_path, monkeypatch):
    import grid_protection_stress.noise_pilot as pilot
    monkeypatch.setattr(pilot, "software_identity", lambda _: {"wheel_sha256": "abc"})
    monkeypatch.setattr(pilot, "load_episode", lambda *a: pytest.fail("must not deserialize"))
    ledger = tmp_path / "ledger.csv"
    ledger.write_text("episode_id,fold,waveform_sha256\n0,1,forged\n")
    with pytest.raises(ValueError, match="ledger checksum"):
        pilot.prepare(tmp_path, ledger, tmp_path / "out", wheel_path="test.whl")
    assert not (tmp_path / "out").exists()


def test_runtime_or_wheel_mismatch_rejected(tmp_path, monkeypatch):
    import grid_protection_stress.noise_pilot as pilot
    manifest = {"conditions": CONDITIONS, "software": {"wheel_sha256": "original", "python_version": "3.12"},
                "ledger_sha256": LEDGER_SHA, "files": {}}
    write_json(tmp_path / "manifest.json", manifest)
    monkeypatch.setattr(pilot, "software_identity", lambda _: {"wheel_sha256": "modified", "python_version": "3.12"})
    with pytest.raises(ValueError, match="software environment"):
        pilot.verify(tmp_path, wheel_path="test.whl")
    monkeypatch.setattr(pilot, "software_identity", lambda _: {"wheel_sha256": "original", "python_version": "3.13"})
    with pytest.raises(ValueError, match="software environment"):
        pilot.verify(tmp_path, wheel_path="test.whl")


def test_legacy_manifest_is_not_silently_adopted(tmp_path):
    import grid_protection_stress.noise_pilot as pilot
    write_json(tmp_path / "manifest.json", {"conditions": CONDITIONS, "files": {}})
    with pytest.raises(ValueError, match="legacy pilot manifest"):
        pilot.verify(tmp_path, wheel_path="test.whl")
