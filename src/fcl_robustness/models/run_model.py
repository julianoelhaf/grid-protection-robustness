"""
Training and evaluation entry point.

Loads the windows of the configured sparsity scenario, runs a five-fold
cross-validation grouped by episode (no window of an episode appears in both train
and test), standardizes features per fold, and logs mean/std metrics to MLflow:
macro precision/recall/F1 for fault classification, MAE/RMSE/R2/MAPE for fault
localization. The best fold's scaler + model is saved as a scikit-learn Pipeline.

Run from the repository root:
    python -m fcl_robustness.models.run_model task=fc|fl [+experiment=<name>] [overrides]
"""

import copy
import logging
import os
import re
import time
from datetime import datetime
from typing import List, Optional, Tuple

import hydra
import mlflow
import numpy as np
import pandas as pd
from joblib import dump
from omegaconf import OmegaConf
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tabulate import tabulate
from fcl_robustness.evidence_recorder import save_fold_evidence

from fcl_robustness.config import MainConfig
from fcl_robustness.constants import FAULT_CLASSES, FAULT_TARGET_TASK_TYPE
from fcl_robustness.data.create_windows import load_windows_and_labels
from fcl_robustness.data_sparsity import sparsity_tag
from fcl_robustness.models.model_utils import create_model_from_name

logger = logging.getLogger(__name__)

CLASSIFICATION_METRICS = ["precision", "recall", "f1_score"]
REGRESSION_METRICS = ["mae", "rmse", "r2", "mape"]


# ==========================================
# Helper Functions
# ==========================================


def print_fold_metrics_table(
    fold_metrics: List[dict], task_type: str, fold_numbers: Optional[List[int]] = None
) -> None:
    """Print the per-fold metrics as a table."""
    if not fold_metrics:
        logger.warning("No fold metrics to display.")
        return

    metric_names = CLASSIFICATION_METRICS if task_type == "classification" else REGRESSION_METRICS
    fold_numbers = fold_numbers or list(range(1, len(fold_metrics) + 1))
    rows = [
        [n] + [round(m[k], 4) for k in metric_names] for n, m in zip(fold_numbers, fold_metrics)
    ]
    print(tabulate(rows, headers=["Fold"] + metric_names, tablefmt="grid"))


def save_model(model, config: MainConfig) -> None:
    """Save the model with joblib and log it to the active MLflow run."""
    output_dir = config.model.models_out_path
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = (
        f"{config.model.model_name}_{config.dataset.topology}_{sparsity_tag(config)}"
        f"__{config.training.fault_target}_{config.window_extraction.window_length}_{timestamp}"
    )
    model_dir = os.path.join(output_dir, re.sub(r'[/:.%"\']', "_", filename))
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "model.joblib")

    dump(model, model_path)
    logger.info(f"Model saved to {model_path}")
    mlflow.log_artifact(model_path)


def mean_absolute_percentage_error(
    y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8, ignore_zeros: bool = True
) -> float:
    """MAPE in percent; samples with |y_true| <= eps are excluded if ``ignore_zeros``."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if ignore_zeros:
        mask = np.abs(y_true) > eps
        if not np.any(mask):
            return float("nan")
        y_true = y_true[mask]
        y_pred = y_pred[mask]

    denom = np.clip(np.abs(y_true), eps, None)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray) -> Tuple[float, float, float]:
    """Macro precision, recall and F1 of a classifier."""
    y_pred = model.predict(X_test)
    precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    logger.info(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1-score: {f1:.4f}")
    return precision, recall, f1


def evaluate_regression_model(
    model, X_test: np.ndarray, y_test: np.ndarray
) -> Tuple[float, float, float, float]:
    """MAE, RMSE, R2 and MAPE (%) of a regressor."""
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    mape = mean_absolute_percentage_error(y_test, y_pred, eps=1e-8, ignore_zeros=True)
    logger.info(f"MAE: {mae:.4f}, RMSE: {rmse:.4f}. R2 Score: {r2:.4f}. MAPE: {mape:.4f}%")
    return mae, rmse, r2, mape


def create_fault_classes(labels: pd.DataFrame) -> List[int]:
    """Map (sc_type, phase_select) of faulted windows to a fault class; 0 = no fault."""
    required_cols = ["sc_type", "phase_select", "fault"]
    if not all(col in labels.columns for col in required_cols):
        raise ValueError(
            f"Missing columns required for 'fault_class': {required_cols}. "
            f"Found columns: {labels.columns.tolist()}"
        )
    fault_classes = []
    for sc_sel, phase_sel, fault_flag in zip(
        labels["sc_type"], labels["phase_select"], labels["fault"]
    ):
        if fault_flag == 0:
            fault_classes.append(0)
        else:
            key = (sc_sel, phase_sel)
            if key not in FAULT_CLASSES:
                raise ValueError(
                    f"Invalid fault combination: sc_type={sc_sel}, phase_select={phase_sel}"
                )
            fault_classes.append(FAULT_CLASSES[key])
    return fault_classes


def get_sample_ids_and_fault_targets(
    labels: pd.DataFrame, config: MainConfig
) -> Tuple[np.ndarray, np.ndarray]:
    """Episode ids (CV groups) and the prediction target."""
    if "sample_id" not in labels.columns:
        raise ValueError("Missing required column: 'sample_id' in labels DataFrame.")
    sample_ids = labels["sample_id"].to_numpy(dtype=int)

    fault_target = config.training.fault_target
    fault_target_types = {"fault_location": float, "fault_class": int}
    if fault_target not in fault_target_types:
        raise ValueError(
            f"Invalid fault_target '{fault_target}'. Expected one of: {list(fault_target_types)}."
        )

    if fault_target == "fault_class":
        labels["fault_class"] = create_fault_classes(labels)

    y = labels[fault_target].astype(fault_target_types[fault_target]).to_numpy()
    return sample_ids, y


def get_selected_folds(config: MainConfig) -> List[int]:
    """1-indexed folds to run (``training.folds``; all ``n_splits`` folds if unset)."""
    n_splits = config.training.n_splits
    folds = config.training.get("folds")
    if folds is None:
        return list(range(1, n_splits + 1))
    folds = sorted({int(f) for f in folds})
    if not folds or folds[0] < 1 or folds[-1] > n_splits:
        raise ValueError(f"training.folds must be within 1..{n_splits}, got {folds}.")
    return folds


def log_run_params(n_samples: int, X: np.ndarray, config: MainConfig) -> None:
    """Log dataset, model and sparsity parameters to the active MLflow run."""
    mlflow.log_params(
        {
            "n_samples": n_samples,
            "n_windows": X.shape[0],
            "n_features": X.shape[1],
            "model": config.model.model_name,
            "dataset": config.dataset.topology,
            "window_length": config.window_extraction.window_length,
            "fault_target": config.training.fault_target,
            "task_type": FAULT_TARGET_TASK_TYPE[config.training.fault_target],
            "sparsity_scenario": sparsity_tag(config),
            "folds": ",".join(map(str, get_selected_folds(config))),
        }
    )
    sparsity = OmegaConf.to_container(config.data_sparsity)
    mlflow.log_params({f"data_sparsity.{k}": v for k, v in sparsity.items()})


# ==========================================
# Entry Point
# ==========================================


@hydra.main(version_base=None, config_path="pkg://fcl_robustness.hydra_config", config_name="main-config")
def main(config: MainConfig) -> None:
    """Grouped K-fold training/evaluation with MLflow logging."""
    start_time = time.time()

    tracking_uri = str(config.mlflow.tracking_uri)
    if "://" not in tracking_uri:
        os.makedirs(tracking_uri, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config.mlflow.experiment_name)

    task_type = FAULT_TARGET_TASK_TYPE.get(config.training.fault_target)
    if task_type is None:
        raise ValueError(f"Unknown fault_target '{config.training.fault_target}'.")

    run_name = f"{config.model.model_name}_{sparsity_tag(config)}"
    selected_folds = get_selected_folds(config)
    if len(selected_folds) < config.training.n_splits:
        run_name += "_fold" + "-".join(map(str, selected_folds))
    if os.environ.get("SLURM_JOB_ID"):
        run_name += f"_{os.environ['SLURM_JOB_ID']}"

    with mlflow.start_run(run_name=run_name):
        try:
            X, labels, _ = load_windows_and_labels(config)
            sample_ids, y = get_sample_ids_and_fault_targets(labels, config)

            # The MLPs take flattened windows (window files are already 2D).
            if X.ndim == 3:
                X = X.reshape(X.shape[0], -1)

            log_run_params(n_samples=len(np.unique(sample_ids)), X=X, config=config)

            model = create_model_from_name(config)
            logger.info(f"Using model: {model}")

            # Grouping by episode keeps windows of one simulation on one side of the split.
            grouped_k_fold = GroupKFold(n_splits=config.training.n_splits)
            metric_names = (
                CLASSIFICATION_METRICS if task_type == "classification" else REGRESSION_METRICS
            )
            fold_metrics: List[dict] = []
            fold_pipelines = []

            for i, (train_idx, test_idx) in enumerate(
                grouped_k_fold.split(X, y, groups=sample_ids)
            ):
                if i + 1 not in selected_folds:
                    continue
                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]

                # Fit the scaler on the training fold only
                scaler = StandardScaler()
                X_train = scaler.fit_transform(X_train)
                X_test = scaler.transform(X_test)

                fold_start = time.time()
                model_fold = copy.deepcopy(model)
                model_fold.fit(X_train, y_train)
                logger.info(f"Fold {i + 1} training time: {time.time() - fold_start:.2f} s")

                if task_type == "classification":
                    metrics = evaluate_model(model_fold, X_test, y_test)
                else:
                    metrics = evaluate_regression_model(model_fold, X_test, y_test)

                fold_metrics.append(dict(zip(metric_names, metrics)))
                if os.environ.get("EVIDENCE_DIR"):
                    save_fold_evidence(i + 1, model_fold, X_test, y_test, sample_ids,
                                       train_idx, test_idx, labels, fold_metrics[-1], config)
                for metric, value in fold_metrics[-1].items():
                    mlflow.log_metric(f"fold{i + 1}_{metric}", float(value))
                fold_pipelines.append(Pipeline([("scaler", scaler), ("model", model_fold)]))

            for metric in metric_names:
                values = [m[metric] for m in fold_metrics]
                mlflow.log_metric(f"mean_{metric}", float(np.mean(values)))
                mlflow.log_metric(f"std_{metric}", float(np.std(values)))
                logger.info(f"{metric}: {np.mean(values):.4f} ± {np.std(values):.4f}")

            print_fold_metrics_table(fold_metrics, task_type, selected_folds)

            if task_type == "classification":
                best_fold = int(np.argmax([m["f1_score"] for m in fold_metrics]))
            else:
                best_fold = int(np.argmin([m["mae"] for m in fold_metrics]))
            logger.info(f"Best fold: {selected_folds[best_fold]}")
            save_model(fold_pipelines[best_fold], config=config)

            mlflow.set_tag("completed", "true")
        except Exception:
            mlflow.set_tag("completed", "false")
            raise
        finally:
            logger.info(f"Execution time: {time.time() - start_time:.2f} s")


if __name__ == "__main__":
    main()
