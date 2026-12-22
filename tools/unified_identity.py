"""Check that a unified run reproduces a reference run and the published fold scores.

Usage:
  unified_identity.py --run NEW --reference OLD --same KEY [KEY ...]
                      [--anchors] [--out report.json]

--same      fits whose saved predictions must equal the reference run's array by array
            (np.array_equal on row, y_true, y_pred, proba, classes). File bytes differ by the
            zip timestamps, so they are not compared.
--anchors   50 ms fold-1 restricted cells must equal the published fold scores exactly:
            EUSIPCO v2 all_fold_scores.csv (RF detection) and DPSP reference_scores.csv
            (MLP fault type). Missing fits are reported as missing.
Exit status 1 if any comparison fails or a requested fit is missing.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "grid_protection_robustness"
EUSIPCO_FOLDS = PACKAGE.parents[1] / "benchmarks" / "eusipco" / "all_fold_scores.csv"
DPSP_REFERENCE = PACKAGE / "dpsp_protocol" / "reference_scores.csv"
# unified key -> (source, published condition, published value or DPSP name, metric)
ANCHORS = {
    "w50-decimation-16-fd-rf-s42-f1": ("eusipco", "decimation", "16"),
    "w50-gap_ms-20-fd-rf-s42-f1": ("eusipco", "gap_ms", "20"),
    "w50-current_loss-fc-mlp-s42-f1": ("dpsp", "current_loss_all", "fc"),
    "w50-decimation-64-fc-mlp-s42-f1": ("dpsp", "downsampling_64", "fc"),
    "w50-relay-1-fc-mlp-s42-f1": ("dpsp", "relay_failure_1", "fc"),
    "w50-gap_ms-20-fc-mlp-s42-f1": ("dpsp", "temporal_loss_0.02", "fc"),
}


def receipt(run, key):
    path = Path(run) / "results" / key / "receipt.json"
    return json.loads(path.read_text()) if path.is_file() else None


def overall(scores, metric):
    return next(s[metric] for s in scores if s["stratum"] == "all")


def same_predictions(new, old, key):
    paths = [Path(r) / "results" / key / "predictions.npz" for r in (new, old)]
    if not all(p.is_file() for p in paths):
        return {"key": key, "status": "missing", "present": [p.is_file() for p in paths]}
    with np.load(paths[0], allow_pickle=False) as a, np.load(paths[1], allow_pickle=False) as b:
        names = sorted(set(a.files) | set(b.files))
        differ = [n for n in names if n not in a.files or n not in b.files
                  or not np.array_equal(a[n], b[n])]
    timing = {name: receipt(run, key)["seconds"] for name, run in (("new", new), ("old", old))}
    return {"key": key, "status": "identical" if not differ else "different",
            "different_arrays": differ, "seconds": timing}


def published(source, condition, value):
    if source == "eusipco":
        table = pd.read_csv(EUSIPCO_FOLDS, dtype={"value": str})
        row = table[(table.fold == 1) & (table.fault_type == "all") & (table.window_ms == 50)
                    & (table.task == "fault") & (table.condition == condition)
                    & (table.value == value)]
        return "macro_f1", float(row.macro_f1.iloc[0])
    table = pd.read_csv(DPSP_REFERENCE)
    row = table[(table.condition == condition) & (table.task == value)].iloc[0]
    return "macro_f1", float(row.fold_1)


def anchors(new):
    out = []
    for key, (source, condition, value) in ANCHORS.items():
        found = receipt(new, key)
        metric, expected = published(source, condition, value)
        if found is None:
            out.append({"key": key, "status": "missing", "published": expected})
            continue
        got = overall(found["scores"], metric)
        out.append({"key": key, "source": source, "published": expected, "unified": got,
                    "status": "identical" if got == expected else "different",
                    "seconds": found["seconds"], "max_rss_mb": found["max_rss_mb"]})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--same", nargs="*", default=[])
    parser.add_argument("--anchors", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.same and args.reference is None:
        parser.error("--same needs --reference")
    report = {"same": [same_predictions(args.run, args.reference, k) for k in args.same],
              "anchors": anchors(args.run) if args.anchors else []}
    failed = [r for r in report["same"] + report["anchors"] if r["status"] != "identical"]
    report["ok"] = not failed
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
