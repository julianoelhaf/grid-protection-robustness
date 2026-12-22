"""Runtime changes must leave every result unchanged: scaler, loading, workers, submission."""

import json
import multiprocessing
import subprocess
from pathlib import Path

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from grid_protection_robustness.unified import protocol, run
from grid_protection_robustness.unified.masks import restrict

REPO = Path(__file__).resolve().parents[2]


def matrix(rows=3001, cols=2500, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, cols)).astype(np.float32)
    x *= rng.uniform(1e-3, 1e3, size=cols).astype(np.float32)
    x += rng.uniform(-1e4, 1e4, size=cols).astype(np.float32)
    x[:, 7] = 0  # a lost channel
    x[:, cols // 2:cols // 2 + 10] = 3.25  # constant columns
    return x


def grid_widths():
    """Every feature count of the grid: samples / decimation x 48 channels."""
    return sorted({protocol.samples(w) // k * 48 for w in protocol.WINDOWS
                   for k in (1,) + protocol.DECIMATION if protocol.samples(w) % k == 0})


@pytest.mark.parametrize("cols", grid_widths())
def test_block_scaler_equals_standard_scaler_bit_for_bit(cols):
    x = matrix(rows=2001, cols=cols)
    reference = StandardScaler().fit(x)
    expected = reference.transform(x)
    scaler = run.BlockScaler()  # the production block size
    assert all(b.stop - b.start >= min(cols, run.SCALER_BLOCK) for b in scaler._blocks(x))
    scaled = scaler.fit_transform(x.copy())
    assert scaled.dtype == np.float32 and np.array_equal(scaled, expected)
    for name in ("mean_", "var_", "scale_"):
        assert np.array_equal(getattr(scaler, name), getattr(reference, name)), name
    test = matrix(rows=257, cols=cols, seed=1)
    assert np.array_equal(scaler.transform(test.copy()), reference.transform(test))


def conditions():
    return [("complete", ""), ("current_loss", ""), ("voltage_loss", ""), ("phase", "B"),
            ("relay", "3"), ("bus", "2"), ("decimation", "2"), ("decimation", "64"),
            ("gap_ms", "5")]


@pytest.mark.parametrize("condition,value", conditions())
def test_chunked_loading_equals_restricting_all_rows(caches, monkeypatch, condition, value):
    cache = caches / "10"
    array = np.load(cache / "x.npy", mmap_mode="r")
    names = json.loads((cache / "meta.json").read_text())["names"]
    rows = np.array([5, 3, 100, 101, 7, 0, 42, 43, 44, 200, 2, 9])
    monkeypatch.setattr(run, "CHUNK_ROWS", 5)  # several chunks and a short last one
    spec = {"condition": condition, "value": value}
    got = run.features(array, rows, spec, names)
    expected = restrict(np.asarray(array[rows]), condition, value, names)
    assert got.dtype == np.float32
    assert np.array_equal(got, expected.reshape(len(rows), -1))


def worker(path, queue, out):
    out.put(run.fit_queue(path, queue, 0, 10_000))


def test_two_workers_share_one_queue_without_repeating_a_fit(bound_run, tmp_path):
    keys = list(protocol.fits("smoke").key[:12])
    queue = tmp_path / "queue.txt"
    queue.write_text("".join(f"{k}\n" for k in keys))
    context = multiprocessing.get_context("fork")
    out = context.Queue()
    workers = [context.Process(target=worker, args=(bound_run, queue, out)) for _ in range(2)]
    for process in workers:
        process.start()
    outcomes = [out.get(timeout=600) for _ in workers]
    for process in workers:
        process.join(timeout=60)
        assert process.exitcode == 0
    fitted = [k for outcome in outcomes for k, v in outcome.items() if v == "fitted"]
    assert sorted(fitted) == sorted(keys)  # each fit once, by one of the two workers
    assert all(run.done(bound_run, k) for k in keys)


def test_a_failing_fit_does_not_stop_the_worker(bound_run, tmp_path, monkeypatch):
    keys = list(protocol.fits("smoke").key[:3])
    queue = tmp_path / "queue.txt"
    queue.write_text("".join(f"{k}\n" for k in keys))
    real = run.fit

    def flaky(path, fit_key, jobs=1):
        if fit_key == keys[1]:
            raise MemoryError("simulated")
        return real(path, fit_key, jobs)

    monkeypatch.setattr(run, "fit", flaky)
    outcome = run.fit_queue(bound_run, queue, 0, 10)
    assert outcome == {keys[0]: "fitted", keys[1]: "failed", keys[2]: "fitted"}
    monkeypatch.setattr(run, "fit", real)
    assert run.fit_queue(bound_run, queue, 0, 10)[keys[1]] == "fitted"


def submit(*args):
    return subprocess.run(["bash", str(REPO / "slurm" / "submit-unified.sh"), *args],
                          capture_output=True, text=True)


def test_submit_matches_orders_and_chains(tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "plan").mkdir(parents=True)
    keys = ["w10-complete-fl-mlp-s42-f1", "w40-complete-fl-mlp-s42-f1",
            "w40-decimation-64-fc-mlp-s42-f1", "w50-complete-fc-mlp-s42-f1",
            "w20-relay-1-fc-mlp-s42-f2", "w20-decimation-32-fd-rf-s42-f1"]
    (run_dir / "plan" / "stage-1.txt").write_text(
        "".join(f"{k}\t{k.split('-')[-3]}\n" for k in keys))
    result = submit("--dry-run", "--match", "^w(10|20|40)-", "--lanes", "2", "--chain", "3",
                    "--workers", "8", "--threads", "4", "--mem", "240G", "--time", "08:00:00",
                    "--stop-after", "390", "--after", "99", "/venv/python", str(run_dir), "1",
                    "mlp")
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "4 pending fits in 2 lane(s) of 3 chained jobs, 8 workers x 4 threads" in out
    # largest expected cost first: 40 ms localization, then 10 ms localization
    assert "first: w40-complete-fl-mlp-s42-f1, last: w40-decimation-64-fc-mlp-s42-f1" in out
    lines = [line for line in out.splitlines() if line.startswith("lane")]
    assert len(lines) == 6 and sum("afterany:99" in line for line in lines) == 2
    assert all("--cpus-per-task=32" in line and "WORKERS=8,THREADS=4" in line for line in lines)
    assert all(line.endswith(" 4 390") for line in lines)  # whole queue per job, stop after
    assert "--array" not in out
    assert submit("--dry-run", "--lanes", "0", "/venv/python", str(run_dir), "1",
                  "mlp").returncode == 2
    anyone = submit("--dry-run", "/venv/python", str(run_dir), "1", "any")
    assert "6 pending fits" in anyone.stdout


def test_chains_default_to_16_core_jobs_and_arrays_keep_their_defaults(tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "plan").mkdir(parents=True)
    keys = ["w40-complete-fl-mlp-s42-f1", "w20-decimation-32-fd-rf-s42-f1"]
    (run_dir / "plan" / "stage-1.txt").write_text(
        "".join(f"{k}\t{k.split('-')[-3]}\n" for k in keys))
    expected = {"mlp": ("4 workers x 4 threads", "WORKERS=4,THREADS=4", "--time=08:00:00", " 270"),
                "rf": ("2 workers x 8 threads", "WORKERS=2,THREADS=8", "--time=02:00:00", " 75")}
    for model, (summary, env, wall, stop) in expected.items():
        out = submit("--dry-run", "--lanes", "2", "--chain", "2", "/venv/python", str(run_dir),
                     "1", model).stdout
        assert summary in out
        lines = [line for line in out.splitlines() if line.startswith("lane")]
        assert len(lines) == 4 and all("--cpus-per-task=16" in line and "--mem=120G" in line
                                       and env in line and wall in line
                                       and line.endswith(stop) for line in lines)
    array = submit("--dry-run", "/venv/python", str(run_dir), "1", "mlp").stdout
    assert "--cpus-per-task=4 " in array and "--mem=64G" in array
    assert "--time=03:30:00" in array and "WORKERS=1,THREADS=4" in array
