import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("validation_white_diagnostic", Path(__file__).with_name("validation_white_diagnostic.py"))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_scaled_noise_uses_same_realization_and_preserves_input():
    clean = np.array([[1., 3.]], dtype=np.float32)
    white = np.array([[1.1, 2.8]], dtype=np.float32)
    original = clean.copy()
    np.testing.assert_array_equal(module.scale_white(clean, white, 20), white)
    for db in (15, 10):
        result = module.scale_white(clean, white, db)
        np.testing.assert_allclose(result - clean, (white - clean) * 10 ** ((20-db)/20), rtol=2e-6)
    np.testing.assert_array_equal(clean, original)
    with pytest.raises(ValueError):
        module.scale_white(clean, white, 5)


def test_main_uses_only_validation_rows(tmp_path, monkeypatch):
    import json
    import sys
    import hashlib

    run = tmp_path / "run"
    run.mkdir()
    clean = np.ones((4, 320, 48), dtype=np.float32)
    white = clean + np.float32(.1)
    np.save(run / "clean.npy", clean)
    np.save(run / "white.npy", white)
    np.savez(run / "labels.npz", ids=np.array([1, 2, 99, 3]),
             split=np.array(["validation", "validation", "test", "train"]),
             fault=np.array([True, False, True, True]), fc=np.array([1, 0, 1, 0]),
             fl=np.array([25., 35., 45., 55.]))
    (run / "manifest.json").write_text("{}")
    def digest(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    manifest = {"files": {name: digest(run / name) for name in ("clean.npy", "white.npy", "labels.npz")}}
    monkeypatch.setattr(module, "verify", lambda *a, **k: manifest)
    class Scaler:
        def transform(self, x):
            return x
    class Model:
        def __init__(self, value):
            self.value = value
        def predict(self, x):
            return np.full(len(x), self.value)
    for task in ("fc", "fl"):
        folder = run / "fits" / f"{task}-clean"
        folder.mkdir(parents=True)
        (folder / "model.joblib").write_bytes(task.encode())
        (folder / "receipt.json").write_text(json.dumps({"manifest_sha256": digest(run / "manifest.json"),
            "model_sha256": digest(folder / "model.joblib")}))
    monkeypatch.setattr(module.joblib, "load", lambda path: (Scaler(), Model(0 if "fc-clean" in str(path) else 20.)))
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["diagnostic", "--run", str(run), "--out", str(out)])
    module.main()
    payload = json.loads((out / "diagnostic.json").read_text())
    assert payload["test_rows_used"] == 0
    assert payload["validation_episodes"] == 2
    assert payload["classification_windows"] == 2
    assert payload["localization_windows"] == 1
    with np.load(out / "predictions.npz") as data:
        np.testing.assert_array_equal(data["ids"], [1, 2])
    assert payload["results"]["clean"]["localization_mae_percent_line"] == 5
    assert payload["results"]["20"]["onset_snr_db"]["current"]["median"] == pytest.approx(20, abs=1e-4)
