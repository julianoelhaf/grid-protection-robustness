"""
End-to-end smoke test of the command-line pipeline on a tiny synthetic dataset laid
out like PROTECT-90: window extraction (incl. an experiment sweep) and grouped-CV
training for both tasks, logged to a temporary MLflow store.
"""

import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from fcl_robustness.constants import BUS_TO_RELAY_MAPPING
from fcl_robustness.data.create_windows import LABEL_COLUMNS

TOPOLOGY = "hv_double_line_90kv"
FS = 6400
N_EPISODES = 10
RELAYS = [
    "Bus_1_Line_01_02A",
    "Bus_1_Line_01_02B",
    "Bus_2_Line_01_02A",
    "Bus_2_Line_01_02B",
    "Bus_2_Line_02_03A",
    "Bus_2_Line_02_03B",
    "Bus_3_Line_02_03A",
    "Bus_3_Line_02_03B",
]
CHANNELS = [
    f"{r}_{q}_L{p}_{u}" for r in RELAYS for q, u in (("cur", "A"), ("vol", "V")) for p in (1, 2, 3)
]


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("protect90")
    episodes = root / f"{TOPOLOGY}_preprocessed_data"
    episodes.mkdir()
    rng = np.random.default_rng(0)
    t = np.arange(int(0.3 * FS)) / FS
    rows = []
    for sid in range(N_EPISODES):
        t_fault = 0.15
        sc_type, phase_select = sid % 4, sid % 3
        signal = np.sin(2 * np.pi * 50 * t)[:, None] * rng.uniform(0.5, 1.5, len(CHANNELS))
        signal[t >= t_fault] *= 1 + sc_type
        df = pd.DataFrame(signal, columns=CHANNELS)
        df.insert(0, "time_s", t)
        df.to_pickle(episodes / f"{sid}_sample_{TOPOLOGY}.pkl")
        rows.append(
            dict(
                sample_id=sid,
                t_evnt_start=t_fault,
                t_evnt_end=t_fault + 0.1,
                sc_type=sc_type,
                sc_location=float(rng.uniform(0, 100)),
                phase_select=phase_select,
                fault_target="Line_1_2_a",
            )
        )
    pd.DataFrame(rows).to_csv(root / f"{TOPOLOGY}_labels.csv", index=False)
    return root


def _run(module, dataset, *overrides, multirun=False):
    cmd = [
        sys.executable,
        "-m",
        module,
        *(["--multirun"] if multirun else []),
        f"dataset.dataset_directory={dataset.as_posix()}",
        f"mlflow.tracking_uri=sqlite:///{(dataset / 'mlflow.db').as_posix()}",
        f"model.models_out_path={(dataset / 'models').as_posix()}",
        f"hydra.run.dir={(dataset / 'outputs').as_posix()}",
        f"hydra.sweep.dir={(dataset / 'multirun').as_posix()}",
        "batch_size=4",
        *overrides,
    ]
    # Run inside the dataset folder so MLflow's default artifact root (./mlruns) stays there too.
    result = subprocess.run(cmd, cwd=dataset, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def test_create_windows_baseline(dataset):
    _run("fcl_robustness.data.create_windows", dataset)
    files = sorted(p.name for p in (dataset / "windows" / "baseline").iterdir())
    assert files == [
        f"X_{TOPOLOGY}_0.05_0.005_9022.npz",
        f"y_{TOPOLOGY}_0.05_0.005_9022.npz",
    ]
    X = np.load(dataset / "windows" / "baseline" / files[0])["X"]
    y = np.load(dataset / "windows" / "baseline" / files[1], allow_pickle=True)["y"]
    # +-80 ms around inception -> 1024 rows; 320-sample windows every 32 samples
    assert X.shape == (N_EPISODES * 23, 320 * 48)
    assert y.shape == (N_EPISODES * 23, len(LABEL_COLUMNS))


def test_create_windows_experiment_sweep(dataset):
    _run("fcl_robustness.data.create_windows", dataset, "+experiment=bus_failure", multirun=True)
    for bus, relays in BUS_TO_RELAY_MAPPING.items():
        X_file = dataset / "windows" / f"bus{bus}" / f"X_{TOPOLOGY}_0.05_0.005_9022.npz"
        X = np.load(X_file)["X"].reshape(-1, 320, 48)
        zeroed = np.where(np.all(X == 0, axis=(0, 1)))[0].tolist()
        assert zeroed == [r * 6 + c for r in relays for c in range(6)]


@pytest.mark.parametrize(
    "experiment, tag, quantity",
    [("voltage_loss", "vloss-m2", "vol"), ("current_loss", "closs-m2", "cur")],
)
def test_create_windows_drops_the_named_quantity(dataset, experiment, tag, quantity):
    _run("fcl_robustness.data.create_windows", dataset, f"+experiment={experiment}")
    X = np.load(dataset / "windows" / tag / f"X_{TOPOLOGY}_0.05_0.005_9022.npz")["X"]
    zeroed = np.where(np.all(X.reshape(-1, 320, 48) == 0, axis=(0, 1)))[0].tolist()
    assert zeroed == [i for i, name in enumerate(CHANNELS) if f"_{quantity}_" in name]


@pytest.mark.parametrize("task", ["fc", "fl"])
def test_run_model(dataset, task):
    _run("fcl_robustness.data.create_windows", dataset)
    result = _run(
        "fcl_robustness.models.run_model",
        dataset,
        f"task={task}",
        "model.hidden_layer_sizes=[16]",
        "model.max_iter=20",
    )
    assert "Best fold" in result.stdout + result.stderr
    assert list((dataset / "models").rglob("model.joblib"))
    assert (dataset / "mlflow.db").exists()


def test_single_fold_run_matches_full_cv(dataset):
    """``training.folds`` runs a subset of folds with the same per-fold results."""
    import mlflow

    _run("fcl_robustness.data.create_windows", dataset)
    common = ("task=fl", "model.hidden_layer_sizes=[16]", "model.max_iter=20")
    _run("fcl_robustness.models.run_model", dataset, *common, "mlflow.experiment_name=all_folds")
    _run(
        "fcl_robustness.models.run_model",
        dataset,
        *common,
        "training.folds=[2]",
        "mlflow.experiment_name=fold2",
    )

    mlflow.set_tracking_uri(f"sqlite:///{(dataset / 'mlflow.db').as_posix()}")
    full = mlflow.search_runs(experiment_names=["all_folds"]).iloc[0]
    single = mlflow.search_runs(experiment_names=["fold2"]).iloc[0]
    assert single["params.folds"] == "2"
    assert "metrics.fold1_mae" not in single.index
    assert single["metrics.fold2_mae"] == pytest.approx(full["metrics.fold2_mae"], rel=1e-9)
    suffix = "_fold2"
    if job_id := os.environ.get("SLURM_JOB_ID"):
        suffix += f"_{job_id}"
    assert single["tags.mlflow.runName"].endswith(suffix)
