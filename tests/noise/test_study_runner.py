"""Checks for study conditions, fit identity and mutation handling."""

import json
import numpy as np
import pytest

from grid_protection_stress import noise_study_runner as runner
from grid_protection_stress.noise_pilot import LABEL_SHA, LEDGER_SHA, digest, write_json


def test_condition_pairing_and_stream_separation():
    white10 = runner.condition_spec("white", 10, fold=1, realization=0, stream="test")
    white30 = runner.condition_spec("white", 30, fold=1, realization=0, stream="test")
    assert white10["seed"] == white30["seed"]
    assert white10["seed"] != runner.condition_spec("white", 10, fold=1, realization=0, stream="train")["seed"]
    assert white10["seed"] != runner.condition_spec("white", 10, fold=1, realization=1, stream="test")["seed"]
    assert runner.condition_spec("narrowband", 20, fold=1, realization=0, stream="test")["frequency_hz"] == 250
    with pytest.raises(ValueError):
        runner.condition_spec("white", 15, fold=1, realization=0, stream="test")


def test_fit_uses_requested_seed_and_refuses_changed_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "study_identity", lambda _: {"wheel_sha256": "test"})
    rng = np.random.default_rng(42)
    x = rng.normal(size=(24, 2, 2)).astype("float32")
    np.save(tmp_path / "white.npy", x)
    np.savez(tmp_path / "labels.npz", ids=np.arange(24), fc=np.tile([0, 1], 12),
             fl=np.linspace(0, 1, 24), fault=np.ones(24, dtype=bool),
             split=np.array(["train"] * 16 + ["validation"] * 4 + ["test"] * 4))
    write_json(tmp_path / "manifest.json", {"kind": "noise-study-fold-v2", "noise_policy": "exclude_off_b_line_currents_v1", "fold": 1,
        "ledger_sha256": LEDGER_SHA, "labels_sha256": LABEL_SHA,
        "software": {"wheel_sha256": "test"}, "files": {
            name: digest(tmp_path / name) for name in ("labels.npz", "white.npy")}})
    seen = []
    def fake_fit(*args, **kwargs):
        seen.append(kwargs["seed"])
        return None, None, {"best_epoch": 1}
    monkeypatch.setattr(runner, "fit_grouped", fake_fit)
    runner.fit(tmp_path, task="fc", condition="white", model_seed=43, wheel="x.whl")
    receipt = json.loads((tmp_path / "fits/fc-white-43/receipt.json").read_text())
    assert seen == [43] and receipt["fold"] == 1 and receipt["model_seed"] == 43
    with (tmp_path / "white.npy").open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="input changed"):
        runner.fit(tmp_path, task="fc", condition="white", model_seed=44, wheel="x.whl")
    assert not (tmp_path / "fits/fc-white-44").exists()


class IdentityScaler:
    def transform(self, x):
        return x


class ZeroClassifier:
    def predict(self, x):
        return np.zeros(len(x), dtype=int)


def test_evaluation_publishes_only_if_source_is_unchanged(tmp_path, monkeypatch):
    import zipfile
    import joblib
    import pandas as pd

    data, run = tmp_path / "data", tmp_path / "run"
    data.mkdir()
    run.mkdir()
    label_path = data / "hv_double_line_90kv_labels.csv"
    pd.DataFrame({"sample_id": [1], "value": [1]}).to_csv(label_path, index=False)
    label_sha = digest(label_path)
    monkeypatch.setattr(runner, "LABEL_SHA", label_sha)
    monkeypatch.setattr(runner, "study_identity", lambda _: {"wheel_sha256": "test"})
    monkeypatch.setattr(runner, "trusted_ledger", lambda _: [{"episode_id": "1", "fold": "1", "waveform_sha256": "unused"}])
    monkeypatch.setattr(runner, "load_episode", lambda *args: None)
    archive_path = data / "hv_double_line_90kv_preprocessed_data.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("dummy", "source")
    np.savez(run / "labels.npz", ids=np.array([1]))
    write_json(run / "manifest.json", {"kind": "noise-study-fold-v2", "noise_policy": "exclude_off_b_line_currents_v1", "fold": 1,
        "ledger_sha256": LEDGER_SHA, "labels_sha256": label_sha, "software": {"wheel_sha256": "test"},
        "files": {"labels.npz": digest(run / "labels.npz")}})
    fit_dir = run / "fits/fc-clean-42"
    fit_dir.mkdir(parents=True)
    joblib.dump((IdentityScaler(), ZeroClassifier()), fit_dir / "model.joblib")
    write_json(fit_dir / "receipt.json", {"kind": "noise-study-fit-v1", "fold": 1,
        "task": "fc", "condition": "clean", "model_seed": 42,
        "max_epochs": 2000, "patience": 20, "hidden_layers": None,
        "manifest_sha256": digest(run / "manifest.json"), "model_sha256": digest(fit_dir / "model.joblib")})
    def windows(*args, **kwargs):
        return (np.zeros((23, 2, 2)), np.zeros(23, dtype=int), np.zeros(23),
                np.ones(23, dtype=bool), {})
    monkeypatch.setattr(runner, "windows_for_episode", windows)
    kw = dict(task="fc", train_condition="clean", model_seed=42, condition="white",
              level=20, realization=0, wheel="x.whl")
    assert runner.evaluate(run, data, tmp_path / "ledger", **kw) == 1.0
    receipt = json.loads((run / "evaluations/fc-clean-42-white-20db-r0/receipt.json").read_text())
    assert receipt["predictions_sha256"] == digest(run / "evaluations/fc-clean-42-white-20db-r0/predictions.npz")
    def mutate(*args, **kwargs):
        result = windows(*args, **kwargs)
        with archive_path.open("ab") as stream:
            stream.write(b"changed")
        return result
    monkeypatch.setattr(runner, "windows_for_episode", mutate)
    kw["realization"] = 1
    with pytest.raises(ValueError, match="changed during evaluation"):
        runner.evaluate(run, data, tmp_path / "ledger", **kw)
    assert not (run / "evaluations/fc-clean-42-white-20db-r1").exists()
