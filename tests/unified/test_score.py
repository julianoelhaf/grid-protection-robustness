import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from grid_protection_robustness.audit import macro_f1 as eusipco_macro_f1
from grid_protection_robustness.dpsp_audit import scores as dpsp_scores
from grid_protection_robustness.unified.score import (
    cross_task, fold_scores, long_scores, macro_f1, metrics, summarize,
)


@pytest.mark.parametrize("seed", range(5))
def test_macro_f1_equals_both_published_verifiers(seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 11, 400)
    p = np.where(rng.random(400) < 0.7, y, rng.integers(0, 11, 400))
    assert macro_f1(y, p) == pytest.approx(dpsp_scores("fc", y, p)["f1_score"], abs=1e-15)
    # With every class present in truth, the union equals the EUSIPCO (truth-label) convention.
    assert set(y) >= set(p)
    labels = np.unique(y)
    assert macro_f1(y, p) == pytest.approx(eusipco_macro_f1(y, p, labels), abs=1e-15)
    assert macro_f1(y, p) == pytest.approx(f1_score(y, p, average="macro", labels=labels), abs=1e-12)


def test_macro_f1_counts_spurious_predicted_classes():
    y, p = np.array([0, 0, 1, 1]), np.array([0, 2, 1, 1])
    assert macro_f1(y, p) == pytest.approx(np.mean([2 / 3, 1.0, 0.0]))


def test_regression_metrics_equal_the_dpsp_verifier():
    rng = np.random.default_rng(3)
    y = rng.uniform(0, 100, 500)
    p = y + rng.normal(0, 5, 500)
    ours, reference = metrics("fl", y, p), dpsp_scores("fl", y, p)
    for name in ("mae", "rmse", "r2"):
        assert ours[name] == pytest.approx(reference[name], rel=1e-12)
    assert ours["median_ae"] == pytest.approx(np.median(np.abs(p - y)))
    assert np.isnan(metrics("fl", np.ones(3), np.ones(3))["r2"])
    with pytest.raises(ValueError):
        metrics("fd", np.array([]), np.array([]))


def test_fold_scores_split_by_family():
    y = np.array([1, 0, 1, 1, 0, 1])
    p = np.array([1, 0, 0, 1, 1, 1])
    family = np.array([0, 0, 2, 2, 3, 3])
    rows = fold_scores("fd", y, p, family)
    assert [r["stratum"] for r in rows] == ["all", "LLL", "SLG", "LLG"]
    assert [r["windows"] for r in rows] == [6, 2, 2, 2]
    assert rows[0]["accuracy"] == pytest.approx(4 / 6)


def table(values, seeds=(42,)):
    """Fold scores of two cells (complete, current loss) for one task and model."""
    records = []
    for seed in seeds:
        for condition, scale in (("complete", 1.0), ("current_loss", 0.5)):
            for fold, value in enumerate(values, 1):
                fit = {"window_ms": 50, "condition": condition, "value": "", "task": "fd",
                       "model": "rf", "seed": seed, "fold": fold}
                records.append((fit, [{"stratum": "all", "windows": 10,
                                       "macro_f1": value * scale + (seed - 42) / 100,
                                       "accuracy": 1.0}]))
    return long_scores(records)


def test_summary_spreads_and_changes():
    values = [0.90, 0.92, 0.94, 0.96, 0.98]
    per_seed, summary = summarize(table(values, seeds=(42, 43)))
    row = summary[(summary.condition == "complete") & (summary.metric == "macro_f1")].iloc[0]
    assert row["mean"] == pytest.approx(np.mean(values) + 0.005)
    assert row["sd_folds"] == pytest.approx(np.std(values))  # population SD across folds
    assert row["sd_seeds"] == pytest.approx(0.005)  # population SD of the two seed means
    assert row["n_seeds"] == 2 and row["n_folds"] == 10 and row["change_pct"] == 0
    lost = per_seed[(per_seed.condition == "current_loss") & (per_seed.metric == "macro_f1")
                    & (per_seed.seed == 42)].iloc[0]
    assert lost["change_pct"] == pytest.approx(-50)
    single = summarize(table(values))[1]
    assert single.sd_seeds.isna().all()


def test_cross_task_tables():
    _, summary = summarize(table([0.9] * 5))
    at_50, averaged = cross_task(summary)
    assert list(at_50.columns) == ["condition", "value", "fd_rf_change_pct", "fd_rf_mean"]
    assert at_50.set_index("condition").loc["current_loss", "fd_rf_change_pct"] == pytest.approx(-50)
    assert averaged.empty  # only one window length present
    assert isinstance(averaged, pd.DataFrame)


def test_restriction_value_survives_scoring():
    """The restriction value (phase B) and the metric score are separate columns."""
    fit = {"window_ms": 20, "condition": "phase", "value": "B", "task": "fd", "model": "rf",
           "seed": 42, "fold": 1}
    scores = long_scores([(fit, [{"stratum": "all", "windows": 4, "macro_f1": 0.75}])])
    assert scores.loc[0, "value"] == "B" and scores.loc[0, "score"] == 0.75
    summary = summarize(scores)[1]
    assert summary.loc[0, "value"] == "B" and summary.loc[0, "mean"] == 0.75
