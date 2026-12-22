"""Post-hoc diagnostics for both PROTECT-90 robustness studies, from saved predictions only.

The script refits nothing. It joins the archived held-out predictions of the EUSIPCO v2.0.0
matrix (random forest; detection and faulted-line identification) and the DPSP rerun
(MLP; fault classification and localization) to the PROTECT-90 episode metadata and writes:

  cross_task.csv          one row per restriction, all four tasks side by side (analysis 1)
  confusion.csv           pooled held-out confusion counts per restriction (analysis 2)
  strata.csv              fold-level metrics by episode and window strata (analysis 3)
  relay_map.csv           relay index -> bus, line and terminal, from the channel names
  relay_by_line.csv       relay and bus loss by faulted line, local versus remote (analysis 4)
  checks.json             recomputed "all" scores against the published summaries
  manifest.json           inputs, checksums and settings

Conventions
- Fold metrics are averaged over the five episode folds; spreads are population SDs.
- Macro F1 averages over the union of true and predicted classes in the scored subset,
  as the DPSP verifier does. With all classes present this equals the EUSIPCO convention.
  Within strata that hold one true class (for example one faulted line), read accuracy.
- Relative changes compare a stratum with the same stratum under complete inputs.
- Strata are post-hoc subsets of an in-distribution test. They are descriptive and are
  not out-of-distribution tests.
"""

import argparse
import csv
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
EUSIPCO_MATRIX = REPO / "src/grid_protection_robustness/protocol/matrix.csv"
EUSIPCO_SUMMARY = REPO / "benchmarks/eusipco/matrix_summary.csv"
EUSIPCO_FOLDS = REPO / "benchmarks/eusipco/all_fold_scores.csv"
DPSP_DIR = REPO / "src/grid_protection_robustness/dpsp_protocol"

FAMILY = {0: "LLL", 1: "LL", 2: "SLG", 3: "LLG"}
# DPSP class codes from fcl_robustness/constants.py (FAULT_CLASSES); 0 is the non-onset class.
FC_NAMES = {0: "none", 1: "ABC", 2: "AB", 3: "BC", 4: "CA", 5: "AG", 6: "BG", 7: "CG",
            8: "ABG", 9: "BCG", 10: "CAG"}
# DPSP BUS_TO_RELAY_MAPPING (zero-based relay positions, six channels each, file column order).
DPSP_BUS_RELAYS = {1: [0, 1], 2: [2, 3, 4, 5], 3: [6, 7]}
WINDOWS = (10, 20, 30, 40, 50)


def canon_eusipco(condition, value):
    value = str(value)
    return {
        "complete_input": "complete", "missing_current": "current_loss",
        "missing_voltage": "voltage_loss",
    }.get(condition) or {
        "phase_loss": f"phase_{value}", "relay_loss": f"relay_{value}",
        "bus_loss": f"bus_{value}", "decimation": f"decim_{value}", "gap_ms": f"gap_{value}",
    }[condition]


def canon_dpsp(name):
    fixed = {"baseline": "complete", "current_loss_all": "current_loss",
             "voltage_loss_all": "voltage_loss"}
    if name in fixed:
        return fixed[name]
    for prefix, key in (("downsampling_", "decim_"), ("relay_failure_", "relay_"),
                        ("bus_failure_", "bus_"), ("phase_failure_", "phase_")):
        if name.startswith(prefix):
            return key + name[len(prefix):]
    if name.startswith("temporal_loss_"):
        return f"gap_{round(float(name[len('temporal_loss_'):]) * 1000)}"
    raise ValueError(f"Unknown DPSP condition {name}")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ----------------------------------------------------------------------------- metrics

def macro_f1(y, p):
    classes = np.union1d(y, p)
    tp = np.array([np.sum((y == c) & (p == c)) for c in classes])
    support = np.array([np.sum(y == c) for c in classes])
    predicted = np.array([np.sum(p == c) for c in classes])
    return float(np.mean(2 * tp / (support + predicted)))


def line_section(name):
    match = re.fullmatch(r"Line_(\d)_(\d)_([ab])", str(name))
    if not match:
        raise ValueError(f"Unexpected line name {name}")
    return match.group(1) + match.group(2), match.group(3)


def metrics(kind, y, p):
    """Metrics for one fold and one subset. kind: det, line, cls or reg."""
    out = {"n_windows": int(len(y))}
    if kind == "reg":
        error = np.abs(np.asarray(p, float) - np.asarray(y, float))
        out.update(mae=float(error.mean()), median_ae=float(np.median(error)),
                   p95_ae=float(np.quantile(error, 0.95)))
        return out
    out.update(accuracy=float(np.mean(y == p)), macro_f1=macro_f1(y, p))
    negative = {"det": "0", "cls": 0}.get(kind)
    if negative is not None:
        out["predicted_fault_rate"] = float(np.mean(p != negative))
        positives = y != negative
        if positives.any():
            out["fault_recall"] = float(np.mean(p[positives] != negative))
    if kind == "line":
        wrong = y != p
        sections = np.array([line_section(v)[0] for v in y])
        predicted_sections = np.array([line_section(v)[0] for v in p])
        out["parallel_swap_rate"] = float(np.mean(wrong & (sections == predicted_sections)))
        out["section_error_rate"] = float(np.mean(sections != predicted_sections))
    return out


PRIMARY = {"det": "macro_f1", "line": "macro_f1", "cls": "macro_f1", "reg": "mae"}


# ----------------------------------------------------------------------------- strata

def episode_table(labels_path):
    """Per-episode strata and inception times, indexable by sample_id.

    PROTECT-90 sample_ids have gaps (9,022 episodes in 0..9149), so both outputs span
    0..max(sample_id); rows for absent ids are empty and never indexed.
    """
    labels = pd.read_csv(labels_path).set_index("sample_id").sort_index()
    if labels.index.has_duplicates or labels.index.min() < 0:
        raise ValueError("Expected unique, non-negative sample_id values")
    out = pd.DataFrame(index=labels.index)
    out["family"] = labels["sc_type"].map(FAMILY)
    out["faulted_line"] = labels["fault_target"]

    def parallel_on(row):
        section, circuit = line_section(row["fault_target"])
        if circuit == "b":
            return True  # the faulted B circuit is in service, so its A partner is as well
        return bool(row[f"line_{section[0]}_{section[1]}_b_on"])

    out["parallel_in_service"] = labels.apply(parallel_on, axis=1).map(str)
    out["infeed_bus3"] = labels["ext_grid_3_on"].map(str)

    def quintiles(series, unit):
        edges = np.quantile(series, [0, .2, .4, .6, .8, 1])
        codes = np.clip(np.searchsorted(edges, series, side="right") - 1, 0, 4)
        names = [f"Q{i + 1} [{edges[i]:.3g}, {edges[i + 1]:.3g}] {unit}" for i in range(5)]
        return pd.Series([names[c] for c in codes], index=series.index)

    out["fault_resistance"] = quintiles(labels["fault_resistance"], "ohm")
    out["source_scc_bus1"] = quintiles(labels["ext_grid_1_short_circuit_power"], "MVA")
    position = np.clip((labels["sc_location"] // 10).astype(int), 0, 9)
    out["position_pct"] = [f"{10 * k:02d}-{10 * k + 10:02d}" for k in position]
    out["all"] = "all"
    ids = pd.RangeIndex(int(labels.index.max()) + 1)
    return out.reindex(ids), labels["t_evnt_start"].reindex(ids).to_numpy()


EPISODE_VARS = ("all", "family", "faulted_line", "parallel_in_service", "infeed_bus3",
                "fault_resistance", "source_scc_bus1", "position_pct")


def score_fold(records, *, study, task, kind, key, window_ms, fold, y, p, episodes, starts,
               episode_strata, inception, window_phase):
    """Append one record per stratum value for one fold."""
    columns = {var: episode_strata[var].to_numpy()[episodes] for var in EPISODE_VARS}
    if window_phase:
        negative = {"det": "0", "cls": 0}[kind]
        # Non-onset windows split by start time; "starts_before_onset" includes windows whose
        # inception falls inside the edge margin.
        phase = np.where(y != negative, "onset",
                         np.where(starts < inception[episodes], "starts_before_onset",
                                  "starts_after_onset"))
        columns["window_phase"] = phase
    for var, values in columns.items():
        for value in np.unique(values):
            mask = values == value
            row = metrics(kind, y[mask], p[mask])
            row.update(study=study, task=task, condition=key, window_ms=window_ms, fold=fold,
                       stratum=var, value=str(value), n_episodes=int(np.unique(episodes[mask]).size))
            records.append(row)


def confusion(rows, *, study, task, key, window_ms, y, p):
    pairs, counts = np.unique(np.stack([y.astype(str), p.astype(str)]), axis=1,
                              return_counts=True)
    for (truth, predicted), count in zip(pairs.T, counts):
        rows.append(dict(study=study, task=task, condition=key, window_ms=window_ms,
                         truth=truth, prediction=predicted, count=int(count)))


# ----------------------------------------------------------------------------- loaders

def eusipco(run, episode_strata, inception, keep, windows, records, confusions):
    matrix = pd.read_csv(EUSIPCO_MATRIX, dtype={"value": str})
    caches = {w: pd.read_csv(run / "cache" / str(w) / "windows.csv") for w in windows}
    for row in matrix.itertuples():
        key = canon_eusipco(row.condition, row.value)
        if row.window_ms not in windows or (keep and key not in keep):
            continue
        task, kind = ("detection", "det") if row.task == "fault" else ("line_id", "line")
        table = caches[row.window_ms]
        pooled_y, pooled_p = [], []
        for fold in range(1, 6):
            with np.load(run / "results" / f"{row.case:03d}" / f"fold-{fold}.npz",
                         allow_pickle=False) as a:
                index, y, p = a["row"], a["truth"], a["prediction"]
            episodes = table["sample_id"].to_numpy()[index]
            if not (table["fold"].to_numpy()[index] == fold).all():
                raise ValueError(f"Fold mismatch in case {row.case}, fold {fold}")
            score_fold(records, study="eusipco", task=task, kind=kind, key=key,
                       window_ms=row.window_ms, fold=fold, y=y, p=p, episodes=episodes,
                       starts=table["start_time"].to_numpy()[index],
                       episode_strata=episode_strata, inception=inception,
                       window_phase=kind == "det")
            pooled_y.append(y)
            pooled_p.append(p)
        confusion(confusions, study="eusipco", task=task, key=key, window_ms=row.window_ms,
                  y=np.concatenate(pooled_y), p=np.concatenate(pooled_p))
        print(f"eusipco case {row.case:03d} {task} {key} {row.window_ms} ms", flush=True)


def dpsp(supplement, episode_strata, inception, keep, records, confusions):
    conditions = {c["id"]: c["name"] for c in json.loads((DPSP_DIR / "CONDITIONS.json").read_text())}
    tasks = json.loads((DPSP_DIR / "TASKS.json").read_text())
    pooled = {}
    for t in tasks:
        key = canon_dpsp(conditions[t["condition_id"]])
        if keep and key not in keep:
            continue
        kind, task = ("cls", "classification") if t["task"] == "fc" else ("reg", "localization")
        with np.load(supplement / "predictions" / f"{t['id']:03d}.npz", allow_pickle=False) as a:
            test, y, p = a["test_idx"], a["y_true"], a["y_pred"]
            episodes, starts = a["sample_ids"][test], a["start_time"][test]
        if kind == "cls":
            y, p = y.astype(int), np.rint(p).astype(int)
        score_fold(records, study="dpsp", task=task, kind=kind, key=key, window_ms=50,
                   fold=t["fold"], y=y, p=p, episodes=episodes, starts=starts,
                   episode_strata=episode_strata, inception=inception,
                   window_phase=kind == "cls")
        if kind == "cls":
            pooled.setdefault(key, ([], []))
            pooled[key][0].append(y)
            pooled[key][1].append(p)
        print(f"dpsp fit {t['id']:03d} {task} {key} fold {t['fold']}", flush=True)
    for key, (ys, ps) in pooled.items():
        y = np.vectorize(FC_NAMES.get)(np.concatenate(ys))
        p = np.vectorize(FC_NAMES.get)(np.concatenate(ps))
        confusion(confusions, study="dpsp", task="classification", key=key, window_ms=50, y=y, p=p)


UNIFIED_TASKS = {"fd": ("detection", "det"), "fli": ("line_id", "line"),
                 "fc": ("classification", "cls"), "fl": ("localization", "reg")}


def canon_unified(condition, value):
    if condition in ("complete", "current_loss", "voltage_loss"):
        return condition
    prefix = {"phase": "phase", "relay": "relay", "bus": "bus", "decimation": "decim",
              "gap_ms": "gap"}[condition]
    return f"{prefix}_{value}"


def unified_study(model, seed):
    """Study label: unified-rf, unified-mlp; extra seeds get their own label."""
    return f"unified-{model}" + ("" if int(seed) == 42 else f"-s{seed}")


def unified(run, episode_strata, inception, keep, windows, records, confusions):
    binding = json.loads((run / "unified-run.json").read_text())
    caches = {int(w): pd.read_csv(Path(entry["path"]) / "windows.csv")
              for w, entry in binding["caches"].items() if int(w) in windows}
    pooled = {}
    for path in sorted((run / "results").glob("*/receipt.json")):
        fit = json.loads(path.read_text())["fit"]
        window_ms, key = int(fit["window_ms"]), canon_unified(fit["condition"], fit["value"])
        if window_ms not in caches or (keep and key not in keep):
            continue
        task, kind = UNIFIED_TASKS[fit["task"]]
        study = unified_study(fit["model"], fit["seed"])
        with np.load(path.parent / "predictions.npz", allow_pickle=False) as a:
            index, y, p = a["row"], a["y_true"], a["y_pred"]
        table = caches[window_ms]
        if not (table["fold"].to_numpy()[index] == fit["fold"]).all():
            raise ValueError(f"Fold mismatch in {fit['key']}")
        if kind == "det":
            y, p = y.astype(str), p.astype(str)
        score_fold(records, study=study, task=task, kind=kind, key=key, window_ms=window_ms,
                   fold=fit["fold"], y=y, p=p, episodes=table["sample_id"].to_numpy()[index],
                   starts=table["start_time"].to_numpy()[index], episode_strata=episode_strata,
                   inception=inception, window_phase=kind in ("det", "cls"))
        if kind != "reg":
            pooled.setdefault((study, task, key, window_ms), ([], []))
            pooled[(study, task, key, window_ms)][0].append(y)
            pooled[(study, task, key, window_ms)][1].append(p)
    for (study, task, key, window_ms), (ys, ps) in pooled.items():
        y, p = np.concatenate(ys), np.concatenate(ps)
        if task == "classification":
            y, p = np.vectorize(FC_NAMES.get)(y), np.vectorize(FC_NAMES.get)(p)
        confusion(confusions, study=study, task=task, key=key, window_ms=window_ms, y=y, p=p)
        print(f"unified {study} {task} {key} {window_ms} ms", flush=True)


def cache_meta(args):
    """meta.json of any bound window cache, for the relay map."""
    if args.eusipco_run is not None:
        return next((args.eusipco_run / "cache").glob("*/meta.json"))
    if args.unified_run is not None:
        binding = json.loads((args.unified_run / "unified-run.json").read_text())
        return Path(next(iter(binding["caches"].values()))["path"]) / "meta.json"
    raise ValueError("The relay map needs --eusipco-run or --unified-run")


# ----------------------------------------------------------------------------- outputs

def summarize(folds):
    value_cols = [c for c in folds.columns if c not in
                  ("study", "task", "condition", "window_ms", "fold", "stratum", "value",
                   "n_windows", "n_episodes")]
    group = ["study", "task", "condition", "window_ms", "stratum", "value"]
    grouped = folds.groupby(group, sort=False)
    out = grouped[value_cols].mean()
    spread = grouped[value_cols].std(ddof=0).add_suffix("_sd")
    sizes = grouped.agg(n_folds=("fold", "nunique"), n_windows=("n_windows", "sum"),
                        n_episodes=("n_episodes", "sum"))
    out = pd.concat([out, spread, sizes], axis=1).reset_index()
    kind = {"detection": "det", "line_id": "line", "classification": "cls", "localization": "reg"}
    out["primary_metric"] = out["task"].map(lambda t: PRIMARY[kind[t]])
    out["primary"] = [row[row["primary_metric"]] for _, row in out.iterrows()]
    reference = out[out["condition"] == "complete"].set_index(
        ["study", "task", "window_ms", "stratum", "value"])["primary"]
    keys = list(zip(out["study"], out["task"], out["window_ms"], out["stratum"], out["value"]))
    base = np.array([reference.get(k, np.nan) for k in keys])
    out["primary_complete"] = base
    out["primary_rel_change_pct"] = 100 * (out["primary"] - base) / base
    return out


def checks(folds):
    """Recompute unstratified fold scores and compare with the published tables."""
    report = {}
    all_rows = folds[folds["stratum"] == "all"]
    published = pd.read_csv(EUSIPCO_FOLDS, dtype={"value": str})
    if {"fold", "fault_type", "macro_f1", "window_ms", "task", "condition", "value"} <= set(published.columns):
        published = published[published["fault_type"] == "all"].copy()
        published["key"] = [canon_eusipco(c, v) for c, v in zip(published["condition"], published["value"])]
        published["task"] = published["task"].map({"fault": "detection", "fault_target": "line_id"})
        published = published[["task", "key", "window_ms", "fold", "macro_f1"]]
        # The unified random forest on detection and line ID should reproduce these exactly.
        for study in ("eusipco", "unified-rf"):
            mine = all_rows[all_rows["study"] == study].merge(
                published, left_on=["task", "condition", "window_ms", "fold"],
                right_on=["task", "key", "window_ms", "fold"], suffixes=("", "_published"))
            diff = (mine["macro_f1"] - mine["macro_f1_published"]).abs()
            report[study if study == "eusipco" else f"{study}_vs_eusipco"] = {
                "compared": int(len(mine)), "max_abs_diff": float(diff.max()) if len(mine) else None}
    else:
        report["eusipco"] = {"skipped": f"unexpected columns {list(published.columns)}"}
    reference = pd.read_csv(DPSP_DIR / "reference_scores.csv")
    reference["key"] = reference["condition"].map(canon_dpsp)
    reference["task"] = reference["task"].map({"fc": "classification", "fl": "localization"})
    long = reference.melt(id_vars=["key", "task"], value_vars=[f"fold_{k}" for k in range(1, 6)],
                          var_name="fold", value_name="published")
    long["fold"] = long["fold"].str[-1].astype(int)
    # The unified MLP differs in row order, float32 inputs and package versions, so it
    # matches the DPSP scores only approximately; the difference is reported as is.
    for study in ("dpsp", "unified-mlp"):
        mine = all_rows[(all_rows["study"] == study) & (all_rows["window_ms"] == 50)].copy()
        if mine.empty:
            report[study if study == "dpsp" else f"{study}_vs_dpsp"] = {"compared": 0, "max_abs_diff": None}
            continue
        mine["ours"] = np.where(mine["task"] == "classification", mine["macro_f1"], mine["mae"])
        mine = mine.merge(long, left_on=["condition", "task", "fold"], right_on=["key", "task", "fold"])
        report[study if study == "dpsp" else f"{study}_vs_dpsp"] = {
            "compared": int(len(mine)),
            "max_abs_diff": float((mine["ours"] - mine["published"]).abs().max()) if len(mine) else None}
    return report


def cross_task():
    summary = pd.read_csv(EUSIPCO_SUMMARY, dtype={"value": str})
    summary = summary[summary["fault_type"] == "all"].copy()
    summary["key"] = [canon_eusipco(c, v) for c, v in zip(summary["condition"], summary["value"])]
    rows = {}
    for (key, task), group in summary.groupby(["key", "task"]):
        name = "detection" if task == "fault" else "line_id"
        at50 = group[group["window_ms"] == 50]
        rows.setdefault(key, {}).update({
            f"{name}_f1_windows": group["mean_f1"].mean(),
            f"{name}_rel_pct_windows": group["change_pct"].mean(),
            f"{name}_n_windows": len(group),
            f"{name}_f1_50ms": at50["mean_f1"].mean() if len(at50) else np.nan,
            f"{name}_rel_pct_50ms": at50["change_pct"].mean() if len(at50) else np.nan,
        })
    reference = pd.read_csv(DPSP_DIR / "reference_scores.csv")
    for r in reference.itertuples():
        name = "classification_f1" if r.task == "fc" else "localization_mae"
        rows.setdefault(canon_dpsp(r.condition), {}).update({
            name: r.mean, f"{name}_sd": r.population_sd,
            f"{name.split('_')[0]}_rel_pct": r.relative_change_percent})
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "condition"
    return out.reset_index()


def relay_outputs(meta_path, summary):
    meta = json.loads(meta_path.read_text())
    names = meta["names"][::6]
    relays = []
    for k, name in enumerate(names, 1):
        match = re.fullmatch(r"Bus_(\d)_Line_0?(\d)_0?(\d)([AB])_cur_L1_A", name)
        if not match:
            raise ValueError(f"Unexpected first channel name {name}")
        bus, a, b, circuit = match.groups()
        relays.append(dict(relay=k, bus=int(bus), line=f"Line_{a}_{b}_{circuit.lower()}",
                           first_channel=name))
    relay_map = pd.DataFrame(relays)
    eusipco_groups = {int(b): sorted(v) for b, v in meta["relay_buses"].items()}
    consistent = eusipco_groups == DPSP_BUS_RELAYS

    rows = summary[(summary["stratum"] == "faulted_line")
                   & summary["condition"].str.match(r"(relay|bus)_\d")].copy()
    lines_of = {}
    for r in relays:
        lines_of.setdefault(("relay", r["relay"]), set()).add(r["line"])
    for bus, members in DPSP_BUS_RELAYS.items():
        lines_of[("bus", bus)] = {relays[m]["line"] for m in members}
    rows["lost_terminal_on_faulted_line"] = [
        value in lines_of[(c.split("_")[0], int(c.split("_")[1]))]
        for c, value in zip(rows["condition"], rows["value"])]
    keep = ["study", "task", "condition", "window_ms", "value", "lost_terminal_on_faulted_line",
            "primary_metric", "primary", "primary_complete", "primary_rel_change_pct",
            "accuracy", "mae", "n_windows", "n_episodes"]
    rows = rows[[c for c in keep if c in rows.columns]]
    return relay_map, rows.rename(columns={"value": "faulted_line"}), {
        "eusipco_relay_buses": eusipco_groups, "dpsp_bus_relays": DPSP_BUS_RELAYS,
        "same_grouping": consistent,
        "note": ("DPSP masks relays by position (six channels each) in the waveform column order; "
                 "the grouping is physical if that order matches the EUSIPCO channel names.")}


class KeepFilter:
    """Condition filter by exact key or prefix; complete inputs are always kept."""

    def __init__(self, prefixes):
        self.prefixes = prefixes

    def __bool__(self):
        return bool(self.prefixes)

    def __contains__(self, key):
        return key == "complete" or any(key == p or (p.endswith("_") and key.startswith(p))
                                        for p in self.prefixes)


def git(*command):
    try:
        return subprocess.run(["git", "-C", str(REPO), *command], check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_commit():
    return git("rev-parse", "HEAD")


def code_identity(unified):
    """Whether the checkout equals its commit, and the bytes of the code that ran.

    The commit alone does not identify this script while it or the unified package is
    untracked or modified, so the manifest also records their checksums.
    """
    script = Path(__file__).resolve()
    status = git("status", "--porcelain")
    files = [script]
    if unified:
        package = REPO / "src" / "grid_protection_robustness" / "unified"
        files += sorted(package.glob("*.py")) + [package / "MODELS.json"]
    return {
        "repository_clean": None if status is None else status == "",
        "script_tracked": git("ls-files", "--error-unmatch", str(script)) is not None,
        "code_sha256": {str(p.relative_to(REPO)): sha256(p) for p in files},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eusipco-run", type=Path,
                        help="EUSIPCO v2 run directory with results/, cache/ and labels.csv")
    parser.add_argument("--dpsp-supplement", type=Path,
                        help="Extracted DPSP supplement with predictions/")
    parser.add_argument("--unified-run", type=Path,
                        help="Unified study run directory with unified-run.json and results/")
    parser.add_argument("--labels", type=Path, help="PROTECT-90 labels CSV (default: <eusipco-run>/labels.csv)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--conditions", nargs="*", default=[],
                        help="Restrict to these keys or prefixes, e.g. complete current_loss relay_ gap_")
    parser.add_argument("--windows", nargs="*", type=int, default=list(WINDOWS),
                        help="EUSIPCO window lengths in ms")
    parser.add_argument("--studies", nargs="*", default=["eusipco", "dpsp"],
                        choices=["eusipco", "dpsp", "unified"])
    parser.add_argument("--shard", action="store_true",
                        help="Write only fold records and confusions, for a later --merge")
    parser.add_argument("--merge", type=Path, nargs="*",
                        help="Combine shard directories instead of scoring predictions")
    args = parser.parse_args(argv)
    needed = {"eusipco": "eusipco_run", "dpsp": "dpsp_supplement", "unified": "unified_run"}
    for study in ([] if args.merge else args.studies):
        if getattr(args, needed[study]) is None:
            parser.error(f"--studies {study} needs --{needed[study].replace('_', '-')}")
    # A merge combines scored shards; it needs neither labels nor predictions.
    if not args.merge and args.labels is None and args.eusipco_run is None:
        parser.error("--labels is required without --eusipco-run")
    labels = args.labels or (args.eusipco_run / "labels.csv" if args.eusipco_run else None)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.merge:
        folds = pd.concat([pd.read_csv(d / "strata_folds.csv.gz", dtype={"value": str})
                           for d in args.merge], ignore_index=True)
        folds = folds.drop_duplicates(["study", "task", "condition", "window_ms", "fold",
                                       "stratum", "value"])
        confusions = pd.concat([pd.read_csv(d / "confusion.csv", dtype=str) for d in args.merge],
                               ignore_index=True).drop_duplicates(
            ["study", "task", "condition", "window_ms", "truth", "prediction"])
        confusions["window_ms"] = confusions["window_ms"].astype(int)
        keep = "merged:" + ",".join(str(d) for d in args.merge)
    else:
        prefixes = tuple(args.conditions)
        keep = KeepFilter(prefixes)
        episode_strata, inception = episode_table(labels)
        records, confusion_rows = [], []
        if "eusipco" in args.studies:
            eusipco(args.eusipco_run, episode_strata, inception, keep, args.windows, records,
                    confusion_rows)
        if "dpsp" in args.studies:
            dpsp(args.dpsp_supplement, episode_strata, inception, keep, records, confusion_rows)
        if "unified" in args.studies:
            unified(args.unified_run, episode_strata, inception, keep, args.windows, records,
                    confusion_rows)
        folds, confusions = pd.DataFrame(records), pd.DataFrame(confusion_rows)
        if args.shard:
            folds.to_csv(args.out / "strata_folds.csv.gz", index=False)
            confusions.to_csv(args.out / "confusion.csv", index=False)
            print(f"Shard written: {len(folds)} fold records, {len(confusions)} confusion cells")
            return
        keep = sorted(prefixes) or "all"

    summary = summarize(folds)
    summary.to_csv(args.out / "strata.csv", index=False)
    folds.to_csv(args.out / "strata_folds.csv.gz", index=False)
    confusions.to_csv(args.out / "confusion.csv", index=False)
    cross_task().to_csv(args.out / "cross_task.csv", index=False)
    if args.eusipco_run is None and args.unified_run is None:
        # Without a run directory there are no channel names to build the relay map from.
        grouping = {"skipped": "the relay map needs --eusipco-run or --unified-run"}
    else:
        relay_map, relay_by_line, grouping = relay_outputs(cache_meta(args), summary)
        relay_map.to_csv(args.out / "relay_map.csv", index=False)
        relay_by_line.to_csv(args.out / "relay_by_line.csv", index=False)

    report = checks(folds)
    report["relay_grouping"] = grouping
    (args.out / "checks.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    inputs = [*([labels] if labels is not None else []), EUSIPCO_MATRIX, EUSIPCO_SUMMARY, EUSIPCO_FOLDS,
              DPSP_DIR / "reference_scores.csv", DPSP_DIR / "TASKS.json", DPSP_DIR / "CONDITIONS.json"]
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "repository_commit": git_commit(),
        **code_identity(args.unified_run is not None),
        "eusipco_run": str(args.eusipco_run), "dpsp_supplement": str(args.dpsp_supplement),
        "unified_run": str(args.unified_run),
        "conditions": keep, "eusipco_windows_ms": args.windows,
        "inputs_sha256": {str(p): sha256(p) for p in inputs},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
