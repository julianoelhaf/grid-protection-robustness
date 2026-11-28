import csv
import hashlib
import json
import zipfile

import pytest

from grid_protection_robustness import dpsp, dpsp_audit


def test_packaged_protocol_covers_both_tasks_and_all_conditions():
    tasks = dpsp.protocol("TASKS")
    assert len(tasks) == 290
    assert {t["id"] for t in tasks} == set(range(290))
    assert {(t["condition_id"], t["task"], t["fold"]) for t in tasks} == {
        (c, task, f) for c in range(29) for task in ("fc", "fl") for f in range(1, 6)
    }
    with (dpsp.PROTOCOL / "episode_folds.csv").open() as stream:
        folds = list(csv.DictReader(stream))
    assert len({int(r["episode_id"]) for r in folds}) == 9022
    assert {r["fold"] for r in folds} == set("12345")


def test_stage_rejects_changed_waveform(tmp_path, monkeypatch):
    labels = tmp_path / dpsp.LABELS
    labels.write_bytes(b"labels")
    import grid_protection_robustness.dpsp as module
    monkeypatch.setattr(module, "PROTOCOL", tmp_path)
    (tmp_path / "provenance.json").write_text(json.dumps({
        "input": {"labels_sha256": hashlib.sha256(b"labels").hexdigest()},
    }))
    (tmp_path / "episode_folds.csv").write_text(
        "episode_id,waveform_sha256\n7," + hashlib.sha256(b"expected").hexdigest() + "\n",
    )
    name = f"7_sample_hv_double_line_90kv.pkl"
    with zipfile.ZipFile(tmp_path / f"{dpsp.WAVEFORMS}.zip", "w") as archive:
        archive.writestr(name, b"changed")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="Waveform checksum mismatch"):
        dpsp.stage_data(tmp_path, out, False)
    assert not (out / dpsp.WAVEFORMS / name).exists()
    with zipfile.ZipFile(tmp_path / f"{dpsp.WAVEFORMS}.zip", "w") as archive:
        archive.writestr(f"nested/{name}", b"expected")
    clean = tmp_path / "clean"
    dpsp.stage_data(tmp_path, clean, False)
    assert (clean / dpsp.WAVEFORMS / name).read_bytes() == b"expected"


def test_installed_evidence_verifier_rejects_unpinned_fold_map(tmp_path):
    (tmp_path / "episode_folds.csv").write_text("episode_id,fold\n42,1\n")
    with pytest.raises(ValueError, match="pinned episode_folds.csv"):
        dpsp_audit.verify(tmp_path)


def test_remaining_lists_only_usable_cache_and_skips_active(tmp_path, monkeypatch):
    import grid_protection_robustness.dpsp as module
    conditions = [{"tag": "baseline"}, {"tag": "missing"}]
    tasks = [{"id": i, "condition_id": int(i == 2)} for i in range(3)]
    monkeypatch.setattr(module, "protocol", {"CONDITIONS": conditions, "TASKS": tasks}.__getitem__)
    monkeypatch.setattr(module, "result", lambda *_: None)
    cache = dpsp.windows(tmp_path, conditions[0])
    cache.mkdir(parents=True)
    for name in ("ready.json", f"X_{dpsp.SUFFIX}", f"y_{dpsp.SUFFIX}"):
        (cache / name).touch()
    assert dpsp.remaining(tmp_path, {1}) == [0]
    (cache / f"X_{dpsp.SUFFIX}").unlink()
    assert dpsp.remaining(tmp_path, set()) == []

def test_prepare_restores_pruned_cache_without_changing_receipt(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    condition = {"id": 0, "tag": "baseline", "overrides": []}
    (run / "dpsp-run.json").write_text("{}")
    run_hash = dpsp.digest(run / "dpsp-run.json")
    monkeypatch.setattr(dpsp, "bind", lambda *_: run_hash)
    monkeypatch.setattr(dpsp, "stage_data", lambda *_: None)

    def launch(_, work, args):
        folder = work / "baseline"
        folder.mkdir()
        for axis in ("X", "y"):
            (folder / f"{axis}_{dpsp.SUFFIX}").write_text(axis)

    monkeypatch.setattr(dpsp, "launch", launch)
    dpsp.prepare(run, tmp_path, condition, smoke=True)
    cache = dpsp.windows(run, condition)
    archived = (cache / "ready.json").read_bytes()
    array = cache / f"X_{dpsp.SUFFIX}"
    array.unlink()
    dpsp.prepare(run, tmp_path, condition, smoke=True)
    assert array.read_text() == "X"
    assert (cache / "ready.json").read_bytes() == archived
