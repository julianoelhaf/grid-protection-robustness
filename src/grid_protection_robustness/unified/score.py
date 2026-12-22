"""One scoring convention for all tasks and models.

Macro F1 averages over the union of true and predicted classes (DPSP verifier). When all
classes are present in a fold this equals the EUSIPCO convention (true classes only).
Spreads are population SDs: across the five folds within a seed, and across seed means.
Relative changes compare a cell with complete inputs at the same window, task, model,
stratum and seeds.
"""

import numpy as np
import pandas as pd

FAMILIES = {0: "LLL", 1: "LL", 2: "SLG", 3: "LLG"}
PRIMARY = {"fd": "macro_f1", "fli": "macro_f1", "fc": "macro_f1", "fl": "mae"}
CELL = ["window_ms", "condition", "value", "task", "model"]


def macro_f1(y, p):
    classes = np.union1d(y, p)
    tp = np.array([np.sum((y == c) & (p == c)) for c in classes])
    actual = np.array([np.sum(y == c) for c in classes])
    predicted = np.array([np.sum(p == c) for c in classes])
    return float(np.mean(2 * tp / (actual + predicted)))


def metrics(task, y, p):
    y, p = np.asarray(y), np.asarray(p)
    if len(y) != len(p) or not len(y):
        raise ValueError("Truth and prediction must be non-empty and of equal length")
    if PRIMARY[task] == "macro_f1":
        return {"macro_f1": macro_f1(y, p), "accuracy": float(np.mean(y == p))}
    error = p.astype(float) - y.astype(float)
    absolute = np.abs(error)
    variance = np.sum((y - y.mean()) ** 2)
    return {
        "mae": float(absolute.mean()), "rmse": float(np.sqrt(np.mean(error ** 2))),
        "median_ae": float(np.median(absolute)), "p95_ae": float(np.quantile(absolute, 0.95)),
        "r2": float(1 - np.sum(error ** 2) / variance) if variance > 0 else float("nan"),
    }


def fold_scores(task, y, p, family):
    """Metrics for all held-out windows and for each fault family present."""
    family = np.asarray(family)
    out = [{"stratum": "all", "windows": int(len(y)), **metrics(task, y, p)}]
    for code, name in FAMILIES.items():
        part = family == code
        if part.any():
            out.append({"stratum": name, "windows": int(part.sum()),
                        **metrics(task, np.asarray(y)[part], np.asarray(p)[part])})
    return out


def long_scores(records):
    """Flatten receipts' scores into one row per fit, stratum and metric."""
    rows = []
    for fit, scores in records:
        for stratum in scores:
            for metric, value in stratum.items():
                if metric not in ("stratum", "windows"):
                    rows.append({**{k: fit[k] for k in CELL + ["seed", "fold"]},
                                 "stratum": stratum["stratum"], "metric": metric,
                                 "score": value})
    return pd.DataFrame(rows)


def summarize(scores):
    """Fold means per seed, then across seeds; both spreads; change against complete."""
    group = CELL + ["stratum", "metric"]
    folds = scores.groupby(group + ["seed"], dropna=False)["score"]
    per_seed = pd.DataFrame({"mean": folds.mean(), "sd_folds": folds.std(ddof=0),
                             "n_folds": folds.count()}).reset_index()
    complete = per_seed[per_seed.condition.eq("complete")][
        ["window_ms", "task", "model", "stratum", "metric", "seed", "mean"]
    ].rename(columns={"mean": "complete"})
    per_seed = per_seed.merge(complete, how="left",
                              on=["window_ms", "task", "model", "stratum", "metric", "seed"])
    per_seed["change_pct"] = 100 * (per_seed["mean"] - per_seed["complete"]) / per_seed["complete"]
    seeds = per_seed.groupby(group, dropna=False)
    summary = pd.DataFrame({
        "mean": seeds["mean"].mean(), "sd_folds": seeds["sd_folds"].mean(),
        "sd_seeds": seeds["mean"].std(ddof=0), "n_seeds": seeds["seed"].nunique(),
        "n_folds": seeds["n_folds"].sum(), "complete": seeds["complete"].mean(),
        "change_pct": seeds["change_pct"].mean(),
    }).reset_index()
    summary.loc[summary.n_seeds < 2, "sd_seeds"] = np.nan
    return per_seed, summary


def cross_task(summary):
    """Primary metric, all windows, one column per task and model: at 50 ms and averaged
    over the window lengths where the restriction exists at all five."""
    primary = summary[summary.stratum.eq("all")
                      & summary.metric.eq(summary.task.map(PRIMARY))].copy()
    primary["column"] = primary.task + "_" + primary.model
    at_50 = wide(primary[primary.window_ms.eq(50)])
    counts = primary.groupby(["condition", "value", "column"]).window_ms.nunique()
    full = counts[counts.eq(5)].reset_index()[["condition", "value", "column"]]
    averaged = wide(primary.merge(full, on=["condition", "value", "column"]))
    return at_50, averaged


def wide(rows):
    """One row per restriction; columns <task>_<model>_mean and _change_pct."""
    if rows.empty:
        return pd.DataFrame(columns=["condition", "value"])
    table = rows.pivot_table(index=["condition", "value"], columns="column",
                             values=["mean", "change_pct"], aggfunc="mean", sort=False)
    table.columns = [f"{column}_{value}" for value, column in table.columns]
    table = table[sorted(table.columns)]
    return table.reset_index()
