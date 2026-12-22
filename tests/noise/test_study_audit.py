"""The rehearsal audit must reject incomplete or tampered comparisons."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from grid_protection_stress.noise_pilot import digest, write_json
from grid_protection_stress.noise_study_design import evaluations, bounded_topology_evaluations


@pytest.mark.parametrize("script,case_factory,count", [
    ("audit_study_evaluations.py", evaluations, 116),
    ("audit_topology_rehearsal.py", bounded_topology_evaluations, 152),
])
def test_audit_recomputes_complete_rehearsal_and_rejects_tampering(tmp_path, monkeypatch, script, case_factory, count):
    path = Path(__file__).resolve().parents[2] / "tools/noise-pilot" / script
    spec = importlib.util.spec_from_file_location("study_audit", path)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    monkeypatch.setattr(audit, "verify", lambda *args, **kwargs: {"fold": 1})
    write_json(tmp_path / "manifest.json", {})
    np.savez(tmp_path / "labels.npz", ids=np.array([1, 1]), split=np.array(["test", "test"]),
             fc=np.array([0, 0]), fl=np.array([0., 0.]), fault=np.array([True, True]))
    cases = [case for case in case_factory() if case.fit.fold == 1 and case.fit.model_seed == 42]
    for case in cases:
        fit = case.fit
        folder = tmp_path / "fits" / f"{fit.task}-{fit.train_condition}-42"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "model.joblib").write_bytes(b"model")
        suffix = "clean" if case.condition == "clean" else f"{case.condition}-{case.snr_db}db-r{case.realization}"
        result = tmp_path / "evaluations" / f"{fit.task}-{fit.train_condition}-42-{suffix}"
        result.mkdir(parents=True)
        np.savez(result / "predictions.npz", episode_id=[1, 1], window=[0, 1],
                 target=[0, 0], prediction=[0, 0])
        write_json(result / "receipt.json", {"kind": "noise-study-evaluation-v1", "fold": 1,
            "task": fit.task, "train_condition": fit.train_condition, "model_seed": 42,
            "condition": case.condition, "snr_db": case.snr_db, "realization": case.realization,
            "manifest_sha256": digest(tmp_path / "manifest.json"), "model_sha256": digest(folder / "model.joblib"),
            "archive_sha256": "a", "predictions_sha256": digest(result / "predictions.npz"),
            "metric": 1.0 if fit.task == "fc" else 0.0})
    assert audit.audit(tmp_path, "unused", 1, 42)["evaluations"] == count
    victim = tmp_path / "evaluations/fc-clean-42-white-20db-r0/predictions.npz"
    with victim.open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="receipt mismatch"):
        audit.audit(tmp_path, "unused", 1, 42)
