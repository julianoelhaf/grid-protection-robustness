"""Run binding, single fits, receipts, summaries and verification for the unified study.

A run directory holds:
  unified-run.json        bound caches, plan digest, code and environment (immutable)
  plan/stage-<s>.txt      fit keys per stage, read by the Slurm submit script
  results/<key>/          predictions.npz and receipt.json, published by one rename
  summary/                fold scores, summaries, cross-task tables
The caches are the EUSIPCO v2 window caches (cache/<ms>/{x.npy,windows.csv,meta.json}),
read only. A fit never writes into them.
"""

import importlib.metadata
import json
import mmap
import platform
import resource
import shutil
import time
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ..jobs import claim, publish_json, read_json
from ..waveforms import digest
from . import protocol
from .masks import layout, restrict
from .models import make
from .score import fold_scores, long_scores, summarize, cross_task
from .targets import REGRESSION, target

VERSION = "0.1.0"
BINDING = "unified-run.json"
PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy")
REPO_PROTOCOL = Path(__file__).resolve().parents[1] / "protocol"
EPISODES = 9022


def code_digests():
    package = Path(__file__).resolve().parent
    files = sorted(package.glob("*.py")) + [package.parent / "jobs.py", package / "MODELS.json"]
    return {path.name: digest(path) for path in files}


def environment():
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "machine": platform.machine(), **versions}


def describe_cache(cache, window_ms, smoke):
    """Check one window cache and return what the run binds."""
    meta = read_json(cache / "meta.json")
    frame = pd.read_csv(cache / "windows.csv")
    array = np.load(cache / "x.npy", mmap_mode="r", allow_pickle=False)
    names = meta["names"]
    layout(tuple(names))
    if meta["window_ms"] != window_ms or meta["rows"] != len(frame):
        raise ValueError(f"Cache metadata does not match its rows: {cache}")
    if (array.dtype != np.float32 or array.shape[1:] != (protocol.samples(window_ms), len(names))
            or array.shape[0] < len(frame)):
        raise ValueError(f"Cache array has the wrong type or shape: {cache}")
    if not frame.fold.between(1, 5).all() or frame.groupby("sample_id").fold.nunique().max() != 1:
        raise ValueError(f"Cache folds are not one per episode: {cache}")
    if not smoke:
        expected = pd.read_csv(REPO_PROTOCOL / "episode_folds.csv").set_index("episode_id").fold
        folds = frame.groupby("sample_id").fold.first()
        if len(folds) != EPISODES or not folds.equals(expected.reindex(folds.index)):
            raise ValueError(f"Cache folds differ from the pinned episode folds: {cache}")
    sha = {name: digest(cache / name) for name in ("windows.csv", "meta.json")}
    if not smoke:
        pinned = read_json(REPO_PROTOCOL / "manifest.json")["executed_window_sha256"]
        for name in ("windows.csv", "meta.json"):
            if sha[name] != pinned[f"cache/{window_ms}/{name}"]:
                raise ValueError(f"Cache {name} differs from the pinned {window_ms} ms cache: {cache}")
    return {"path": str(cache.resolve()), "rows": len(frame), "sha256": sha,
            "folds": sorted(map(int, frame.fold.unique())),
            "x.npy": {"shape": list(array.shape), "dtype": str(array.dtype),
                      "bytes": (cache / "x.npy").stat().st_size}}


def planned(stage, config):
    """Fits of a stage that a bound run can make: its windows and, in a smoke run, only
    folds whose test and training episodes are both present in the small cache."""
    table = protocol.fits(stage)
    table = table[table.window_ms.astype(str).isin(config["caches"])]
    if config["smoke"]:
        usable = {(int(w), f) for w, entry in config["caches"].items()
                  for f in entry["folds"] if len(entry["folds"]) > 1}
        table = table.loc[np.array([(w, f) in usable for w, f in zip(table.window_ms, table.fold)], dtype=bool)]
    return table


def binding(caches, windows, smoke):
    return {
        "study": "unified", "version": VERSION, "smoke": smoke,
        "caches": {str(w): describe_cache(Path(caches) / str(w), w, smoke) for w in windows},
        "plan_sha256": protocol.digest(protocol.all_fits()),
        "code": code_digests(), "environment": environment(),
    }


def init(run, caches, windows=protocol.WINDOWS, smoke=False):
    """Bind a run to caches, code and environment; write the stage key lists."""
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    with claim(run, "init", wait=True):
        config = binding(caches, windows, smoke)
        publish_json(run / BINDING, config)
        plan = run / "plan"
        plan.mkdir(exist_ok=True)
        for stage in protocol.STAGES:
            table = planned(stage, config)
            text = "".join(f"{k}\t{m}\n" for k, m in zip(table.key, table.model))
            path = plan / f"stage-{stage}.txt"
            if path.exists() and path.read_text() != text:
                raise ValueError(f"Plan changed for an existing run: {path}")
            path.write_text(text)
    return read_json(run / BINDING)


def bound(run):
    """The run's binding, after checking that code and environment are unchanged."""
    path = Path(run) / BINDING
    if not path.is_file():
        raise ValueError(f"Run is not initialized: {run}")
    stored = read_json(path)
    if stored["code"] != code_digests():
        raise ValueError("Unified code changed since this run was bound; use a new run")
    if stored["environment"] != environment():
        raise ValueError("Python packages changed since this run was bound; use a new run")
    if stored["plan_sha256"] != protocol.digest(protocol.all_fits()):
        raise ValueError("The fit plan changed since this run was bound")
    return stored


def load_cache(entry):
    cache = Path(entry["path"])
    for name, expected in entry["sha256"].items():
        if digest(cache / name) != expected:
            raise ValueError(f"Cache file changed: {cache / name}")
    meta = read_json(cache / "meta.json")
    array = np.load(cache / "x.npy", mmap_mode="r", allow_pickle=False)
    if list(array.shape) != entry["x.npy"]["shape"]:
        raise ValueError(f"Cache array changed: {cache}")
    return array[: entry["rows"]], pd.read_csv(cache / "windows.csv"), meta["names"]


def result_dir(run, fit_key):
    return Path(run) / "results" / fit_key


def done(run, fit_key):
    return (result_dir(run, fit_key) / "receipt.json").is_file()


CHUNK_ROWS = 2048
SCALER_BLOCK = 1024


def release(array):
    """Drop the cache pages this process has mapped. They stay in the page cache, so a
    later read is cheap, but they no longer count toward this process's memory."""
    handle = getattr(array, "_mmap", None)
    if isinstance(handle, mmap.mmap) and hasattr(handle, "madvise"):
        handle.madvise(mmap.MADV_DONTNEED)


def features(array, rows, fit, names):
    """Restricted, flattened windows of the given cache rows.

    Rows are read and restricted in chunks, so a fit never holds an unrestricted copy (a
    x64 decimation reads 1/64 of the memory). The values equal
    ``restrict(np.asarray(array[rows]), ...)`` exactly; tests/unified checks this.
    """
    condition, value = fit["condition"], fit["value"]
    probe = restrict(np.asarray(array[rows[:1]]), condition, value, names, copy=False)
    out = np.empty((len(rows),) + probe.shape[1:], dtype=probe.dtype)
    for start in range(0, len(rows), CHUNK_ROWS):
        part = rows[start:start + CHUNK_ROWS]
        out[start:start + len(part)] = restrict(np.asarray(array[part]), condition, value,
                                                names, copy=False)
        release(array)
    return out.reshape(len(rows), -1)


class BlockScaler:
    """StandardScaler fitted and applied per block of columns, in place.

    Column statistics are independent, so each block gives the same per-column mean,
    variance and scaled values as one StandardScaler on the whole matrix (tests/unified
    checks this bit for bit). It avoids sklearn's full-size temporaries: a NaN mask, a
    float32 copy of it and a float64 copy of the data, about 3x the matrix.
    """

    def __init__(self, block=SCALER_BLOCK):
        self.block = block
        self.scalers = []

    def _blocks(self, x):
        # numpy sums a very narrow block (a few columns) in another order than a wide matrix,
        # which changes the last bits of the variance. So no block is narrower than
        # ``block``: the remainder joins the last block, and a matrix narrower than two
        # blocks is scaled whole.
        width = x.shape[1]
        starts = (list(range(0, width - width % self.block, self.block))
                  if width >= 2 * self.block else [0])
        ends = starts[1:] + [width]
        return [slice(a, b) for a, b in zip(starts, ends)]

    def fit_transform(self, x):
        self.scalers = []
        for cols in self._blocks(x):
            part = np.ascontiguousarray(x[:, cols])
            scaler = StandardScaler(copy=False).fit(part)
            x[:, cols] = scaler.transform(part)
            self.scalers.append(scaler)
        return x

    def transform(self, x):
        for cols, scaler in zip(self._blocks(x), self.scalers, strict=True):
            x[:, cols] = scaler.transform(np.ascontiguousarray(x[:, cols]))
        return x

    @property
    def mean_(self):
        return np.concatenate([s.mean_ for s in self.scalers])

    @property
    def var_(self):
        return np.concatenate([s.var_ for s in self.scalers])

    @property
    def scale_(self):
        return np.concatenate([s.scale_ for s in self.scalers])


def fit(run, fit_key, jobs=1):
    """Run one fit and publish it; returns "done", "busy" or "fitted"."""
    run = Path(run)
    config = bound(run)
    spec = protocol.lookup(fit_key)
    window = str(spec["window_ms"])
    if window not in config["caches"]:
        raise ValueError(f"Window {window} ms is not bound to this run")
    if done(run, fit_key):
        return "done"
    results = run / "results"
    results.mkdir(exist_ok=True)
    with claim(run, f"fit-{fit_key}") as acquired:
        if not acquired:
            return "busy"
        if done(run, fit_key):
            return "done"
        for stale in results.glob(f".{fit_key}-*"):
            shutil.rmtree(stale)
        array, frame, names = load_cache(config["caches"][window])
        index, y = target(frame, spec["task"])
        folds = frame.fold.to_numpy()[index]
        test = folds == spec["fold"]
        train_rows, test_rows = index[~test], index[test]
        if not len(train_rows) or not len(test_rows):
            raise ValueError(f"Empty training or test set for {fit_key}")
        episodes = frame.sample_id.to_numpy()
        if np.intersect1d(episodes[train_rows], episodes[test_rows]).size:
            raise ValueError(f"Episode leakage in {fit_key}")

        start = time.perf_counter()
        scaler = BlockScaler()
        x_train = scaler.fit_transform(features(array, train_rows, spec, names))
        loaded = time.perf_counter()
        model = make(spec["model"], spec["task"], spec["seed"], jobs, config["smoke"])
        model.fit(x_train, y[~test])
        fitted = time.perf_counter()
        del x_train
        x_test = scaler.transform(features(array, test_rows, spec, names))
        prediction = model.predict(x_test)
        arrays = {"row": test_rows, "y_true": y[test], "y_pred": prediction}
        if spec["task"] not in REGRESSION:
            arrays["proba"] = model.predict_proba(x_test).astype(np.float32)
            arrays["classes"] = model.classes_
        finished = time.perf_counter()

        scores = fold_scores(spec["task"], y[test], prediction, frame.sc_type.to_numpy()[test_rows])
        with TemporaryDirectory(prefix=f".{fit_key}-", dir=results) as temp:
            staging = Path(temp) / "fit"
            staging.mkdir()
            np.savez_compressed(staging / "predictions.npz", **arrays)
            publish_json(staging / "receipt.json", {
                "fit": {k: (int(v) if isinstance(v, np.integer) else v) for k, v in spec.items()},
                "run_sha256": digest(run / BINDING),
                "cache_sha256": config["caches"][window]["sha256"],
                "n_train": int(len(train_rows)), "n_test": int(len(test_rows)),
                "n_features": int(model.n_features_in_),
                "seconds": {"fit": round(fitted - start, 3), "load_scale": round(loaded - start, 3),
                            "predict": round(finished - fitted, 3)},
                "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
                "jobs": jobs,
                "predictions_sha256": digest(staging / "predictions.npz"),
                "scores": scores,
            })
            staging.rename(result_dir(run, fit_key))
    print(f"{fit_key}: fit {fitted - start:.1f} s, {len(test_rows)} held-out windows", flush=True)
    return "fitted"


def fit_queue(run, queue, index, shard_size, jobs=1, stop_after_min=None):
    """Fit lines [index * shard_size, (index + 1) * shard_size) of a queue file.

    Stops starting new fits after ``stop_after_min`` minutes; the next submission
    picks up whatever is left.

    Several workers may share one queue (``index=0`` and a shard as long as the queue):
    each fit is claimed with a non-blocking lock, so a worker skips fits that another one
    holds or has finished. A fit that raises is reported and left for the next job.
    """
    keys = [line.split("\t")[0] for line in Path(queue).read_text().splitlines() if line]
    chosen = keys[index * shard_size:(index + 1) * shard_size]
    start = time.monotonic()
    outcome = {}
    for fit_key in chosen:
        if done(run, fit_key):
            outcome[fit_key] = "done"
            continue
        if stop_after_min is not None and (time.monotonic() - start) / 60 > stop_after_min:
            print(f"Stopping after {stop_after_min} min; {fit_key} and later left", flush=True)
            break
        try:
            outcome[fit_key] = fit(run, fit_key, jobs)
        except Exception:  # noqa: BLE001 - one failed fit must not stop the worker
            print(f"{fit_key}: failed\n{traceback.format_exc()}", flush=True)
            outcome[fit_key] = "failed"
    return outcome


def receipts(run, stage):
    table = planned(stage, read_json(Path(run) / BINDING))
    missing = [k for k in table.key if not done(run, k)]
    return table, missing


def timings(run):
    rows = []
    for path in sorted((Path(run) / "results").glob("*/receipt.json")):
        receipt = read_json(path)
        rows.append({**receipt["fit"], "fit_s": receipt["seconds"]["fit"],
                     "predict_s": receipt["seconds"]["predict"], "n_train": receipt["n_train"],
                     "max_rss_mb": receipt["max_rss_mb"], "jobs": receipt["jobs"]})
    return pd.DataFrame(rows)


def write_summary(run, stage):
    run = Path(run)
    bound(run)
    table, missing = receipts(run, stage)
    if missing:
        raise ValueError(f"{len(missing)} fits of stage {stage} are missing, e.g. {missing[0]}")
    records = []
    for fit_key in table.key:
        receipt = read_json(result_dir(run, fit_key) / "receipt.json")
        records.append((receipt["fit"], receipt["scores"]))
    scores = long_scores(records)
    per_seed, summary = summarize(scores)
    at_50, averaged = cross_task(summary)
    out = run / "summary" / f"stage-{stage}"
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "fold_scores.csv", index=False)
    per_seed.to_csv(out / "seed_summary.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    at_50.to_csv(out / "cross_task_50ms.csv", index=False)
    averaged.to_csv(out / "cross_task_window_mean.csv", index=False)
    timings(run).to_csv(out / "timings.csv", index=False)
    return out


def verify(run, stage):
    """Recompute every receipt from its predictions and check the fold partition."""
    run = Path(run)
    config = bound(run)
    table, missing = receipts(run, stage)
    if missing:
        raise ValueError(f"{len(missing)} fits of stage {stage} are missing, e.g. {missing[0]}")
    frames, problems = {}, []
    covered = {}
    for spec in table.to_dict("records"):
        window = str(spec["window_ms"])
        if window not in frames:
            entry = config["caches"][window]
            frames[window] = pd.read_csv(Path(entry["path"]) / "windows.csv")
        frame = frames[window]
        folder = result_dir(run, spec["key"])
        receipt = read_json(folder / "receipt.json")
        if digest(folder / "predictions.npz") != receipt["predictions_sha256"]:
            problems.append(f"{spec['key']}: prediction file changed")
            continue
        with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
            row, y_true, y_pred = saved["row"], saved["y_true"], saved["y_pred"]
        index, y = target(frame, spec["task"])
        expected_rows = index[frame.fold.to_numpy()[index] == spec["fold"]]
        if not np.array_equal(row, expected_rows):
            problems.append(f"{spec['key']}: held-out rows differ from fold {spec['fold']}")
            continue
        if not np.array_equal(y_true, y[frame.fold.to_numpy()[index] == spec["fold"]]):
            problems.append(f"{spec['key']}: stored truth differs from the cache labels")
        scores = fold_scores(spec["task"], y_true, y_pred, frame.sc_type.to_numpy()[row])
        if json.dumps(scores, sort_keys=True) != json.dumps(receipt["scores"], sort_keys=True):
            problems.append(f"{spec['key']}: scores do not match the predictions")
        group = tuple(spec[k] for k in ("window_ms", "condition", "value", "task", "model", "seed"))
        covered.setdefault(group, []).append(row)
    for group, parts in covered.items():
        if len(parts) == len(protocol.FOLDS):
            joined = np.sort(np.concatenate(parts))
            index, _ = target(frames[str(group[0])], group[3])
            if not np.array_equal(joined, index):
                problems.append(f"{group}: folds do not partition the task rows")
    report = {"stage": stage, "fits": len(table), "problems": problems}
    (run / "summary").mkdir(exist_ok=True)
    (run / "summary" / f"verify-stage-{stage}.json").write_text(json.dumps(report, indent=2) + "\n")
    if problems:
        raise ValueError(f"{len(problems)} problems, e.g. {problems[0]}")
    return report
