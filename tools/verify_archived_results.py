"""Verify EUSIPCO and DPSP reference tables using the committed fold records."""
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/grid_protection_robustness"
FOLDS = set(range(1, 6))


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def index(rows, columns):
    out = {}
    for row in rows:
        key = tuple(row[column] for column in columns)
        if key in out:
            raise ValueError(f"Duplicate row {key}")
        out[key] = row
    return out


def close(actual, expected, context):
    if not math.isclose(actual, float(expected), rel_tol=0, abs_tol=1e-10):
        raise ValueError(f"{context}: calculated {actual!r}, archived {expected!r}")


def verify_eusipco(directory, protocol):
    columns = ("case", "window_ms", "task", "condition", "value")
    keys = columns + ("fault_type",)
    matrix = index(read_csv(protocol / "matrix.csv"), columns)
    summaries = index(read_csv(directory / "matrix_summary.csv"), keys)
    rows = read_csv(directory / "all_fold_scores.csv")
    if len(matrix) != 260 or len(rows) != 6500:
        raise ValueError("Unexpected EUSIPCO case or fold-score count")
    kinds = ("all", "LL", "LLG", "LLL", "SLG")
    wanted = {case + (kind,) for case in matrix for kind in kinds}
    grouped = defaultdict(dict)
    for r in rows:
        key = tuple(r[k] for k in keys)
        fold = int(r["fold"])
        score = float(r["macro_f1"])
        if fold not in FOLDS or fold in grouped[key] or not 0 <= score <= 1 or int(r["windows"]) <= 0:
            raise ValueError(f"Invalid EUSIPCO fold or score {key}/{fold}")
        grouped[key][fold] = score
    if set(grouped) != wanted or summaries.keys() != wanted:
        raise ValueError("EUSIPCO fold and summary keys must match the full matrix")
    baseline = {}
    for key, values in grouped.items():
        _, width, task, condition, _, kind = key
        if condition == "complete_input":
            lookup = (width, task, kind)
            if lookup in baseline:
                raise ValueError(f"Duplicate EUSIPCO baseline {lookup}")
            baseline[lookup] = statistics.mean(values.values())
    for key, values in grouped.items():
        if set(values) != FOLDS:
            raise ValueError(f"Expected all five folds for {key}")
        row = summaries[key]
        _, width, task, _, _, kind = key
        mean = statistics.mean(values.values())
        reference = baseline[width, task, kind]
        close(mean, row["mean_f1"], (key, "mean"))
        close(statistics.stdev(values.values()), row["sd_across_folds"], (key, "sample SD"))
        close(reference, row["reference_f1"], (key, "baseline"))
        close(100 * (mean / reference - 1), row["change_pct"], (key, "relative change"))
    return len(rows), len(summaries)


def verify_dpsp(folder):
    task_fields = ("condition_id", "task", "fold")
    plan = index(json.loads((folder / "TASKS.json").read_text(encoding="utf-8")), task_fields)
    receipts = index(json.loads((folder / "fit_receipts.json").read_text(encoding="utf-8")), task_fields)
    conditions = {r["id"]: r["name"] for r in json.loads((folder / "CONDITIONS.json").read_text(encoding="utf-8"))}
    rows = index(read_csv(folder / "reference_scores.csv"), ("condition_id", "task"))
    expected = {(condition, task, fold) for condition in conditions for task in ("fc", "fl") for fold in FOLDS}
    if len(conditions) != 29 or set(plan) != expected or set(receipts) != expected:
        raise ValueError("DPSP plan and receipts must contain all 290 fits")
    if {(int(c), t) for c, t in rows} != {(c, t) for c, t, _ in expected}:
        raise ValueError("Missing or unexpected DPSP summary rows")
    primary = {"fc": "f1_score", "fl": "mae"}
    baseline = {
        task: statistics.mean(receipts[0, task, fold]["metrics"][metric] for fold in sorted(FOLDS))
        for task, metric in primary.items()
    }
    for (condition, task), row in rows.items():
        c = int(condition)
        metric = primary[task]
        if (row["condition"], row["metric"]) != (conditions[c], metric):
            raise ValueError(f"Unexpected DPSP summary metadata {(c, task)}")
        scores = []
        for fold in sorted(FOLDS):
            key = (c, task, fold)
            receipt = receipts[key]
            if receipt["id"] != plan[key]["id"]:
                raise ValueError(f"DPSP receipt and plan ID differ at {key}")
            score = receipt["metrics"][metric]
            if not math.isfinite(score) or score < 0 or (task == "fc" and score > 1):
                raise ValueError(f"Invalid DPSP score at {key}")
            close(score, row[f"fold_{fold}"], key)
            scores.append(score)
        mean = statistics.mean(scores)
        close(mean, row["mean"], (c, task, "mean"))
        close(statistics.pstdev(scores), row["population_sd"], (c, task, "population SD"))
        close(100 * (mean - baseline[task]) / baseline[task], row["relative_change_percent"], (c, task, "relative change"))
    return len(receipts), len(rows)


if __name__ == "__main__":
    eusipco = verify_eusipco(ROOT / "benchmarks/eusipco", PACKAGE / "protocol")
    dpsp = verify_dpsp(PACKAGE / "dpsp_protocol")
    print(f"EUSIPCO: {eusipco[0]} fold scores, {eusipco[1]} summaries.")
    print(f"DPSP: {dpsp[0]} fit receipts, {dpsp[1]} summaries.")
