"""End to end on small synthetic caches: init, fit, summarize, verify, resume and refusals."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from grid_protection_robustness.jobs import claim
from grid_protection_robustness.unified import protocol, run
from grid_protection_robustness.unified.cli import main as cli
from _unified_data import episode_labels

REPO = Path(__file__).resolve().parents[2]
KEY = "w20-complete-fd-rf-s42-f2"


def test_init_binds_caches_and_writes_stage_lists(bound_run, caches):
    binding = json.loads((bound_run / "unified-run.json").read_text())
    assert set(binding["caches"]) == {"10", "20"} and binding["smoke"] is True
    assert binding["caches"]["20"]["rows"] == 240
    lines = (bound_run / "plan" / "stage-smoke.txt").read_text().splitlines()
    assert len(lines) == 200 and lines[0].split("\t")[1] in ("rf", "mlp")
    stage_one = protocol.fits("1")
    assert (bound_run / "plan" / "stage-1.txt").read_text().count("\n") == \
        int(stage_one.window_ms.isin((10, 20)).sum())
    # Binding again with the same inputs is a no-op; different caches are refused.
    run.init(bound_run, caches, windows=(10, 20), smoke=True)
    with pytest.raises(ValueError):
        run.init(bound_run, caches, windows=(20,), smoke=True)


def test_init_rejects_a_damaged_cache(tmp_path, caches):
    frame = pd.read_csv(caches / "20" / "windows.csv")
    frame.loc[0, "fold"] = 3 if frame.loc[0, "fold"] != 3 else 4
    frame.to_csv(caches / "20" / "windows.csv", index=False)
    with pytest.raises(ValueError, match="folds"):
        run.init(tmp_path / "run", caches, windows=(20,), smoke=True)


def test_full_runs_require_the_pinned_population(tmp_path, caches):
    with pytest.raises(ValueError, match="pinned episode folds"):
        run.init(tmp_path / "run", caches, windows=(20,))


def test_one_fit_publishes_predictions_and_a_receipt(bound_run, caches):
    assert run.fit(bound_run, KEY) == "fitted"
    folder = bound_run / "results" / KEY
    receipt = json.loads((folder / "receipt.json").read_text())
    frame = pd.read_csv(caches / "20" / "windows.csv")
    with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
        rows = saved["row"]
        assert saved["proba"].shape == (len(rows), 2)
        assert saved["classes"].tolist() == [0, 1]
    assert (frame.fold.to_numpy()[rows] == 2).all() and len(rows) == receipt["n_test"] == 48
    assert receipt["n_train"] == 192 and receipt["n_features"] == 128 * 48
    assert receipt["scores"][0]["stratum"] == "all"
    assert run.fit(bound_run, KEY) == "done"
    assert not list((bound_run / "results").glob(".*"))


def test_onset_tasks_and_restrictions(bound_run):
    run.fit(bound_run, "w20-decimation-4-fl-mlp-s42-f1")
    receipt = json.loads((bound_run / "results" / "w20-decimation-4-fl-mlp-s42-f1" /
                          "receipt.json").read_text())
    assert receipt["n_features"] == 32 * 48 and receipt["n_test"] == 24
    assert set(receipt["scores"][0]) >= {"mae", "rmse", "median_ae", "p95_ae", "r2"}


def test_a_held_fit_is_left_to_its_owner(bound_run):
    with claim(bound_run, f"fit-{KEY}") as acquired:
        assert acquired
        assert run.fit(bound_run, KEY) == "busy"
    assert not (bound_run / "results" / KEY).exists()


def test_changed_code_or_unbound_window_is_refused(bound_run, monkeypatch):
    with pytest.raises(ValueError, match="not bound"):
        run.fit(bound_run, "w50-complete-fd-rf-s42-f1")
    monkeypatch.setattr(run, "code_digests", lambda: {"masks.py": "changed"})
    with pytest.raises(ValueError, match="code changed"):
        run.fit(bound_run, KEY)


def test_queue_shards_and_stop_after(bound_run, tmp_path):
    queue = tmp_path / "queue.txt"
    keys = protocol.fits("smoke").key.tolist()[:5]
    queue.write_text("\n".join(keys) + "\n")
    assert run.fit_queue(bound_run, queue, 1, 2) == {keys[2]: "fitted", keys[3]: "fitted"}
    assert run.fit_queue(bound_run, queue, 0, 5, stop_after_min=-1) == {}
    assert run.fit_queue(bound_run, queue, 0, 5) == {
        keys[0]: "fitted", keys[1]: "fitted", keys[2]: "done", keys[3]: "done", keys[4]: "fitted"}


def test_smoke_stage_end_to_end(bound_run, caches, labels_csv, tmp_path):
    with pytest.raises(ValueError, match="missing"):
        run.write_summary(bound_run, "smoke")
    assert cli(["fit", "--run", str(bound_run), "--key", KEY]) == 0
    for fit_key in protocol.fits("smoke").key:
        run.fit(bound_run, fit_key)
    out = run.write_summary(bound_run, "smoke")
    summary = pd.read_csv(out / "summary.csv", dtype={"value": str}).fillna({"value": ""})
    assert set(summary.task) == set(protocol.TASKS) and set(summary.model) == {"rf", "mlp"}
    complete = summary[(summary.condition == "complete") & (summary.stratum == "all")]
    assert (complete.n_folds == 5).all() and complete.change_pct.dropna().eq(0).all()
    cross = pd.read_csv(out / "cross_task_50ms.csv")
    assert cross.empty  # the smoke stage has only 20 ms windows
    report = run.verify(bound_run, "smoke")
    assert report == {"stage": "smoke", "fits": 200, "problems": []}

    # Diagnostics read the same predictions.
    sys.path.insert(0, str(REPO / "tools"))
    import framework_diagnostics

    diagnostics = tmp_path / "diagnostics"
    framework_diagnostics.main(["--studies", "unified", "--unified-run", str(bound_run),
                                "--labels", str(labels_csv), "--windows", "20",
                                "--out", str(diagnostics)])
    strata = pd.read_csv(diagnostics / "strata.csv")
    assert set(strata.study) == {"unified-rf", "unified-mlp"}
    assert set(strata.task) == {"detection", "line_id", "classification", "localization"}
    checks = json.loads((diagnostics / "checks.json").read_text())
    # Published 20 ms folds exist, but these synthetic predictions must not match them.
    assert checks["unified-rf_vs_eusipco"]["compared"] > 0
    assert checks["unified-mlp_vs_dpsp"]["compared"] == 0  # DPSP has 50 ms only
    both = strata[(strata.stratum == "all") & (strata.condition == "complete")]
    fd = both[(both.study == "unified-rf") & (both.task == "detection")]
    assert fd["macro_f1"].iloc[0] == pytest.approx(summary[
        (summary.condition == "complete") & (summary.task == "fd") & (summary.model == "rf")
        & (summary.stratum == "all") & (summary.metric == "macro_f1")]["mean"].iloc[0])

    # Tampering is caught.
    folder = bound_run / "results" / KEY
    with np.load(folder / "predictions.npz") as saved:
        arrays = dict(saved)
    arrays["y_pred"] = 1 - arrays["y_pred"]
    np.savez_compressed(folder / "predictions.npz", **arrays)
    with pytest.raises(ValueError, match="problems"):
        run.verify(bound_run, "smoke")


def test_rf_detection_equals_the_eusipco_fit(tmp_path, caches, bound_run, monkeypatch):
    """The unified random forest reproduces run_matrix.fit_case fold by fold."""
    pytest.importorskip("mlflow")
    from sklearn.ensemble import RandomForestClassifier

    from grid_protection_robustness.run_matrix import fit_case
    from grid_protection_robustness.unified import models

    # fit_case always builds the published forest; a smoke run would use fewer trees.
    monkeypatch.setattr(models, "SMOKE_TREES", RandomForestClassifier().n_estimators)

    matrix = pd.read_csv(REPO / "src/grid_protection_robustness/protocol/matrix.csv",
                         dtype={"value": str})
    case = matrix[(matrix.window_ms == 20) & (matrix.task == "fault")
                  & (matrix.condition == "phase_loss") & (matrix.value == "B")].case.iloc[0]
    out = tmp_path / "legacy"
    out.mkdir()
    fit_case(int(case), caches / "20", out, jobs=1, smoke=True)
    for fold in range(1, 6):
        key = f"w20-phase-B-fd-rf-s42-f{fold}"
        run.fit(bound_run, key)
        with np.load(out / f"fold-{fold}.npz") as legacy, \
                np.load(bound_run / "results" / key / "predictions.npz") as ours:
            assert np.array_equal(legacy["row"], ours["row"])
            assert np.array_equal(legacy["prediction"], ours["y_pred"].astype(str))


def test_cli_plan_and_dispatch(capsys, tmp_path, monkeypatch):
    assert cli(["plan", "--out", str(tmp_path / "fits.csv")]) == 0
    printed = capsys.readouterr().out
    assert "stage 1: 5600 fits" in printed and "grid: 140" in printed
    assert len(pd.read_csv(tmp_path / "fits.csv")) == len(protocol.all_fits())
    from grid_protection_robustness import cli as top

    monkeypatch.setattr(sys, "argv", ["grid-protection-robustness", "unified", "plan"])
    assert top.main() == 0
    with pytest.raises(SystemExit):
        cli(["fit", "--run", str(tmp_path), "--key", KEY, "--jobs", "0"])
    with pytest.raises(SystemExit):
        cli(["summarize", "--run", str(tmp_path), "--stage", "9"])


def submit(*args):
    return subprocess.run(["bash", str(REPO / "slurm" / "submit-unified.sh"), *args],
                          capture_output=True, text=True)


def test_submit_script_dry_run(tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "plan").mkdir(parents=True)
    keys = [f"k{i}" for i in range(7)]
    (run_dir / "plan" / "stage-1.txt").write_text(
        "".join(f"{k}\t{'rf' if i % 2 == 0 else 'mlp'}\n" for i, k in enumerate(keys)))
    (run_dir / "results" / "k0").mkdir(parents=True)
    (run_dir / "results" / "k0" / "receipt.json").write_text("{}")
    result = submit("--dry-run", "--summarize", "/venv/python", str(run_dir), "1", "rf", "2")
    assert result.returncode == 0, result.stderr
    assert "Stage 1, rf: 3 pending fits in 2 array tasks of 2" in result.stdout
    assert "--array=0-1%50" in result.stdout and "--time=00:30:00" in result.stdout
    assert "unified-step.sbatch /venv/python summarize" in result.stdout
    assert not (run_dir / "queues").exists()
    mlp = submit("--dry-run", "/venv/python", str(run_dir), "1", "mlp")
    assert "3 pending fits in 3 array tasks of 1" in mlp.stdout and "--time=03:30:00" in mlp.stdout
    assert submit("--dry-run", "/venv/python", str(run_dir), "1", "svm").returncode == 2
    assert submit("--dry-run", "/venv/python", str(run_dir), "2", "rf").returncode == 1
    assert submit("/venv/python").returncode == 2


def test_diagnostic_strata_allow_gaps_in_sample_ids(tmp_path):
    """PROTECT-90 sample_ids are not contiguous (9,022 episodes in 0..9149)."""
    sys.path.insert(0, str(REPO / "tools"))
    import framework_diagnostics

    labels = episode_labels().drop(columns="fold")
    labels = labels[labels.sample_id != 3]
    labels["sample_id"] = labels["sample_id"].where(labels.sample_id < 10, labels.sample_id + 5)
    path = tmp_path / "labels.csv"
    labels.to_csv(path, index=False)
    strata, inception = framework_diagnostics.episode_table(path)
    assert len(strata) == len(inception) == labels.sample_id.max() + 1
    row = labels.set_index("sample_id").loc[17]
    assert strata.loc[17, "faulted_line"] == row["fault_target"]
    assert inception[17] == row["t_evnt_start"]
    assert strata.loc[[3, 12], "all"].isna().all()


def test_smoke_plans_skip_folds_the_small_cache_lacks():
    """The real smoke caches hold 8 episodes in folds 2-4 only."""
    config = {"smoke": True, "caches": {"20": {"folds": [2, 3, 4]}}}
    table = run.planned("smoke", config)
    assert set(table.fold) == {2, 3, 4}
    assert len(table) == len(protocol.fits("smoke")) * 3 // 5
    config["caches"]["20"]["folds"] = [3]  # no training fold left
    assert run.planned("smoke", config).empty
    full = {"smoke": False, "caches": {"20": {"folds": [2, 3, 4]}}}
    assert set(run.planned("1", full).fold) == {1, 2, 3, 4, 5}
