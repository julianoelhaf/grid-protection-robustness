"""Installed driver for the frozen DPSP PROTECT-90 rerun."""
import argparse
import csv
import hashlib
import importlib.metadata
import os
import platform
import shutil
import statistics
import subprocess
import sys
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from .jobs import claim, publish_json, read_json
from .waveforms import digest
from .window_backend import add_backend_option, backend_binding, resolve_backend

PROTOCOL = Path(__file__).with_name("dpsp_protocol")
SUFFIX = "hv_double_line_90kv_0.05_0.005_9022.npz"
LABELS = "hv_double_line_90kv_labels.csv"
TOPOLOGY = "hv_double_line_90kv"
WAVEFORMS = f"{TOPOLOGY}_preprocessed_data"
COUNTS = {"fc": 207506, "fl": 81198}


def protocol(name):
    return read_json(PROTOCOL / (name + ".json"))


def bind(run, smoke, window_backend=None):
    from fcl_robustness import __file__ as source

    package = Path(source).parent
    versions = {}
    for line in (PROTOCOL / "ENVIRONMENT.expected.txt").read_text().splitlines():
        name, expected = line.split("==")
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = None
        versions[name] = actual
        if not smoke and actual != expected:
            raise ValueError(f"DPSP requires {name}=={expected}; found {actual}. Use the DPSP lockfile.")
    code = {p.relative_to(package).as_posix(): digest(p) for p in sorted(package.rglob("*"))
            if p.suffix in {".py", ".yaml"}}
    for path in (Path(__file__), Path(__file__).with_name("dpsp_audit.py"),
                 Path(__file__).with_name("jobs.py"), Path(__file__).with_name("waveforms.py")):
        code[f"driver/{path.name}"] = digest(path)
    manifest = {"study": "dpsp", "smoke": smoke, "environment": versions, "code": code,
                "python": sys.version, "platform": platform.machine(),
                "protocol": {p.name: digest(p) for p in sorted(PROTOCOL.iterdir())}}
    path = run / "dpsp-run.json"
    backend = backend_binding(path, window_backend)
    if backend:
        code["driver/window_backend.py"] = digest(Path(__file__).with_name("window_backend.py"))
    publish_json(path, {**manifest, **backend})
    return digest(run / "dpsp-run.json")


def stage_data(data, out, smoke):
    if digest(data / LABELS) != protocol("provenance")["input"]["labels_sha256"]:
        raise ValueError("PROTECT-90 labels do not match the pinned deposit")
    with (PROTOCOL / "episode_folds.csv").open(newline="") as f:
        episodes = list(csv.DictReader(f))
    if smoke:
        episodes = episodes[:20]
    expected = {f"{r['episode_id']}_sample_{TOPOLOGY}.pkl": r["waveform_sha256"] for r in episodes}
    target = out / WAVEFORMS
    target.mkdir(parents=True)
    shutil.copyfile(data / LABELS, out / LABELS)
    with zipfile.ZipFile(data / f"{WAVEFORMS}.zip") as archive:
        seen = set()
        for entry in archive.infolist():
            name = Path(entry.filename).name
            if name not in expected:
                continue
            if name in seen:
                raise ValueError(f"Duplicate waveform member {name}")
            payload = archive.read(entry)
            if hashlib.sha256(payload).hexdigest() != expected[name]:
                raise ValueError(f"Waveform checksum mismatch for {name}")
            (target / name).write_bytes(payload)
            seen.add(name)
    if seen != expected.keys():
        raise ValueError("PROTECT-90 waveform archive is missing pinned episodes")


def launch(module, work, args, **extra_env):
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "4", "OMP_NUM_THREADS": "4",
           "MKL_NUM_THREADS": "4", "MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING": "false",
           **extra_env}
    subprocess.run([sys.executable, "-m", module, *args], cwd=work, env=env, check=True)


def windows(run, condition):
    return run / "windows" / condition["tag"]


def reclaim_staging(parent, prefix):
    for path in parent.glob(prefix + "*"):
        if path.is_dir() and not path.is_symlink() and path.resolve().parent == parent.resolve():
            shutil.rmtree(path)


def prepare(run, data, condition, smoke=False, window_backend=None):
    tag = condition["tag"]
    window_backend = resolve_backend(run / "dpsp-run.json", window_backend)
    run_sha = bind(run, smoke, window_backend)
    destination = windows(run, condition)
    with claim(run, f"prepare-{tag}", wait=True):
        destination.parent.mkdir(exist_ok=True)
        reclaim_staging(destination.parent, f".{tag}-")
        files = [f"{axis}_{SUFFIX}" for axis in ("X", "y")]
        if all((destination / name).is_file() for name in files):
            check_cache(run, condition)
            return
        with TemporaryDirectory(prefix=f".{tag}-", dir=destination.parent) as temp,                 TemporaryDirectory(prefix="dpsp-input-") as inputs:
            work = Path(temp)
            stage_data(data, Path(inputs), smoke)
            launch("fcl_robustness.data.create_windows", work, [
                f"dataset.dataset_directory={inputs}", f"window_extraction.windows_local_dir={work}",
                f"hydra.run.dir={work / 'hydra'}", *condition["overrides"], f"+window_backend={window_backend}",
            ])
            built = work / tag
            hashes = {axis: digest(built / f"{axis}_{SUFFIX}") for axis in ("X", "y")}
            if not smoke:
                expected = protocol("cache_hashes")[condition["id"]]
                for axis in hashes:
                    if hashes[axis] != expected[f"{axis.lower()}_sha256"]:
                        raise ValueError(f"{tag} {axis} cache differs from the archived SHA-256")
            ready = {"sha256": hashes, "condition": condition, "run": run_sha}
            if destination.exists():
                if read_json(destination / "ready.json") != ready:
                    raise ValueError(f"Rebuilt cache differs from its original receipt: {destination}")
                for name in files:
                    existing = destination / name
                    if existing.exists() and digest(existing) != digest(built / name):
                        raise ValueError(f"Retained cache file changed: {existing}")
                for name in files:
                    if not (destination / name).exists():
                        (built / name).replace(destination / name)
            else:
                publish_json(built / "ready.json", ready)
                built.rename(destination)


def check_cache(run, condition):
    cache = windows(run, condition)
    info = read_json(cache / "ready.json")
    if info["condition"] != condition or info["run"] != digest(run / "dpsp-run.json"):
        raise ValueError(f"Cache belongs to a different run: {cache}")
    for axis in ("X", "y"):
        if digest(cache / f"{axis}_{SUFFIX}") != info["sha256"][axis]:
            raise ValueError(f"Cache changed: {cache}")
    return digest(cache / "ready.json")


def result(run, task):
    folder = run / "results" / f"{task['id']:03d}"
    if not folder.exists():
        return None
    receipt = read_json(folder / "receipt.json")
    condition = protocol("CONDITIONS")[task["condition_id"]]
    if (receipt["task"] != task or receipt["run"] != digest(run / "dpsp-run.json")
            or receipt["cache"] != digest(windows(run, condition) / "ready.json")
            or receipt["prediction_sha256"] != digest(folder / "evidence" / "fold_evidence.npz")):
        raise ValueError(f"Result receipt mismatch: {folder}")
    return receipt


def fit(run, task, smoke=False):
    import numpy as np

    from .dpsp_audit import scores

    run_sha = bind(run, smoke)
    condition = protocol("CONDITIONS")[task["condition_id"]]
    id_ = task["id"]
    with claim(run, f"case-{id_}") as acquired:
        if not acquired:
            return
        results = run / "results"
        results.mkdir(exist_ok=True)
        reclaim_staging(results, f".{id_:03d}-")
        if result(run, task) is not None:
            return
        cache_sha = check_cache(run, condition)
        with TemporaryDirectory(prefix=f".{id_:03d}-", dir=results) as temp:
            work = Path(temp) / "fit"
            work.mkdir()
            launch("fcl_robustness.models.run_model", work, [
                f"task={task['task']}", f"training.folds=[{task['fold']}]",
                f"dataset.dataset_directory={run}", f"window_extraction.windows_local_dir={run / 'windows'}",
                f"mlflow.tracking_uri=sqlite:///{work / 'mlflow.db'}", f"model.models_out_path={work / 'models'}",
                f"hydra.run.dir={work / 'hydra'}", *condition["overrides"],
                *(["model.max_iter=2", "model.hidden_layer_sizes=[16]"] if smoke else []),
            ], EVIDENCE_DIR=str(work / "evidence"), SOURCE_TREE_SHA256=protocol("provenance")["source_tree_sha256"])
            path = work / "evidence" / "fold_evidence.npz"
            with np.load(path, allow_pickle=False) as a:
                train, test, ids = (a[k] for k in ("train_idx", "test_idx", "sample_ids"))
                if np.intersect1d(ids[train], ids[test]).size:
                    raise ValueError(f"Episode leakage in fit {id_}")
                measured = scores(task["task"], a["y_true"], a["y_pred"])
                split = hashlib.sha256(test.tobytes() + ids.tobytes()).hexdigest()
                held_out = len(test)
                if not smoke:
                    expected = protocol("fit_receipts")[id_]
                    if (len(ids) != COUNTS[task["task"]] or split != expected["split_sha256"]
                            or held_out != expected["n_test"]):
                        raise ValueError(f"Archived split mismatch in fit {id_}")
            prediction_sha = digest(path)
            matches = None if smoke else prediction_sha == expected["prediction_sha256"]
            publish_json(work / "receipt.json", {
                "task": task, "run": run_sha, "cache": cache_sha, "prediction_sha256": prediction_sha,
                "metrics": measured, "archived_prediction_file_exact": matches, "held_out": held_out,
                "split_sha256": split,
            })
            work.rename(results / f"{id_:03d}")
            print(f"DPSP fit {id_} complete: {held_out} held-out rows; archive file match: {matches}")


def remaining(run, active):
    tasks = protocol("TASKS")
    conditions = protocol("CONDITIONS")
    pending = []
    for task in tasks:
        id_ = task["id"]
        cache = windows(run, conditions[task["condition_id"]])
        if id_ in active or not all((cache / name).is_file() for name in (
            "ready.json", f"X_{SUFFIX}", f"y_{SUFFIX}",
        )):
            continue
        with claim(run, f"case-{id_}") as acquired:
            if acquired and result(run, task) is None:
                pending.append(id_)
    return pending


def summarize(run):
    groups = {}
    conditions = protocol("CONDITIONS")
    for task in protocol("TASKS"):
        receipt = result(run, task)
        if receipt is None:
            raise ValueError(f"Missing DPSP fit {task['id']}")
        kind = task["task"]
        key = task["condition_id"], kind
        groups.setdefault(key, []).append(receipt["metrics"]["f1_score" if kind == "fc" else "mae"])
    with (run / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("condition", "task", "mean", "population_sd", "relative_change_percent"))
        for (c, task), values in sorted(groups.items()):
            mean = statistics.mean(values)
            baseline = statistics.mean(groups[0, task])
            writer.writerow((conditions[c]["name"], task, mean, statistics.pstdev(values),
                             100 * (mean - baseline) / baseline))


def main(argv):
    from .dpsp_audit import verify

    parser = argparse.ArgumentParser(prog="grid-protection-robustness dpsp")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("smoke", "prepare", "case", "remaining", "summarize"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--run", type=Path, required=True)
        if name in ("smoke", "prepare"):
            cmd.add_argument("--data", type=Path, required=True)
            add_backend_option(cmd)
        if name == "prepare":
            cmd.add_argument("condition", type=int, choices=range(29), metavar="0-28")
        if name == "case":
            cmd.add_argument("id", type=int, choices=range(290), metavar="0-289")
        if name == "remaining":
            cmd.add_argument("--active", default="", help="Comma-separated case IDs already queued")
            cmd.add_argument("--array", action="store_true")
    sub.add_parser("verify").add_argument("--supplement", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            verify(args.supplement)
            return
        run = args.run.resolve()
        if args.command == "smoke":
            prepare(run, args.data, protocol("CONDITIONS")[0], smoke=True, window_backend=args.window_backend)
            for id_ in (0, 5):
                fit(run, protocol("TASKS")[id_], smoke=True)
        elif args.command == "prepare":
            prepare(run, args.data, protocol("CONDITIONS")[args.condition], window_backend=args.window_backend)
        elif args.command == "case":
            fit(run, protocol("TASKS")[args.id])
        elif args.command == "remaining":
            pending = remaining(run, {int(x) for x in args.active.split(",") if x})
            if pending:
                print(("," if args.array else "\n").join(map(str, pending)))
        else:
            summarize(run)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")
