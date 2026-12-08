"""
Sliding-window extraction and labelling.

Cuts each preprocessed PROTECT-90 episode into overlapping windows around fault
inception, labels every window (faulted / not faulted plus the episode's fault type
and location), applies the configured data sparsity scenario and stores the result as
compressed .npz files under ``<dataset_directory>/<windows_local_dir>/<sparsity tag>/``.

Run from the repository root:
    python -m fcl_robustness.data.create_windows [+experiment=<name>] [overrides]
"""

import logging
import math
import os
import re
from time import time
from typing import Generator, List, Tuple

import hydra
import natsort
import numpy as np
import pandas as pd
from tqdm import tqdm

from fcl_robustness import constants
from grid_protection_robustness.window_backend import gridwaveforms_slicer, require_gridwaveforms
from fcl_robustness.config import MainConfig
from fcl_robustness.data_sparsity import (
    ChannelLayoutError,
    apply_sparsity_transform,
    sparsity_tag,
)

logger = logging.getLogger(__name__)

LABEL_COLUMNS = [
    "fault",
    "fault_line",
    "fault_location",
    "sc_type",
    "phase_select",
    "sample_id",
    "start_time",
]


# ==========================================
# Paths
# ==========================================


def get_windows_directory(config: MainConfig) -> str:
    """Folder holding the window files of the active sparsity scenario."""
    return os.path.join(
        config.dataset.dataset_directory,
        config.window_extraction.windows_local_dir,
        sparsity_tag(config),
    )


def generate_paths(config: MainConfig) -> Tuple[str, str]:
    """Paths of the combined X/y .npz files (creates the folder if needed)."""
    output_dir = get_windows_directory(config)
    os.makedirs(output_dir, exist_ok=True)
    suffix = (
        f"{config.dataset.topology}_{config.window_extraction.window_length}"
        f"_{config.window_extraction.step_length_seconds}_{config.n_samples}.npz"
    )
    return os.path.join(output_dir, f"X_{suffix}"), os.path.join(output_dir, f"y_{suffix}")


def get_window_file_paths(config: MainConfig, batch_id: int = 0) -> Tuple[str, str, str]:
    """Folder and file names of one intermediate batch."""
    output_dir = get_windows_directory(config)
    suffix = (
        f"{config.dataset.topology}_batch{batch_id}_{config.window_extraction.window_length}"
        f"_{config.window_extraction.step_length_seconds}.npy"
    )
    return output_dir, f"X_{suffix}", f"y_{suffix}"


# ==========================================
# Core Windowing Logic
# ==========================================


def create_sliding_windows(
    dataframe: pd.DataFrame,
    labels_series: pd.Series,
    config: MainConfig,
) -> List[pd.DataFrame]:
    """
    Slice the episode into overlapping windows within +- ``period_of_interest``
    around fault inception.
    """
    window_length_seconds = config.window_extraction.window_length
    step_length_seconds = config.window_extraction.step_length_seconds
    time_diff = float(1 / config.dataset.sampling_frequency)
    period_of_interest = config.window_extraction.period_of_interest

    if time_diff <= 0:
        raise ValueError("time_diff must be greater than zero.")
    if window_length_seconds <= 0:
        raise ValueError("window_length_seconds must be greater than zero.")
    if step_length_seconds <= 0:
        raise ValueError("step_size must be greater than zero.")
    if period_of_interest <= 0:
        raise ValueError("period_of_interest must be greater than zero.")

    t_evnt_start = float(labels_series["t_evnt_start"])
    start_time = t_evnt_start - period_of_interest
    end_time = t_evnt_start + period_of_interest

    dataframe["timestamp"] = dataframe["timestamp"].astype(np.float64)
    dataframe_filtered = dataframe[
        (dataframe["timestamp"] >= start_time) & (dataframe["timestamp"] <= end_time)
    ].reset_index(drop=True)

    # Convert seconds to row counts
    window_size = math.ceil(window_length_seconds / time_diff)
    step_length = math.ceil(step_length_seconds / time_diff)
    if window_size <= step_length:
        step_length = window_size // 2

    windows = []
    current_index = 0
    num_rows = len(dataframe_filtered)

    while current_index + window_size <= num_rows:
        window = dataframe_filtered.iloc[current_index : current_index + window_size]
        if not window.empty:
            windows.append(window.reset_index(drop=True))
        current_index += step_length

    return windows


def assign_window_labels(
    window: pd.DataFrame,
    event_start: float,
    event_end: float,
    delta: float = constants.MIN_DELTA,
) -> int:
    """1 if fault inception lies inside the window (by at least ``delta``), else 0."""
    if window.empty:
        return constants.LABEL_NO_FAULT_CLASS

    start_window_timestamp = window["timestamp"].iloc[0]
    end_window_timestamp = window["timestamp"].iloc[-1]

    if start_window_timestamp < event_start - delta and end_window_timestamp > event_start + delta:
        return constants.LABEL_FAULT_CLASS
    return constants.LABEL_NO_FAULT_CLASS


def extract_windows_from_dataframe(
    dataframe: pd.DataFrame,
    labels_series: pd.Series,
    sample_id: int,
    config: MainConfig,
    *,
    slice_episode=create_sliding_windows,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Window and label a single episode."""
    t_evnt_start = float(labels_series["t_evnt_start"])
    t_evnt_end = float(labels_series["t_evnt_end"])
    fault_target = str(labels_series["fault_target"])
    fault_location = float(labels_series["sc_location"])
    phase_select = int(labels_series["phase_select"])
    sc_type = int(labels_series["sc_type"])

    windows = slice_episode(
        dataframe=dataframe,
        labels_series=labels_series,
        config=config,
    )

    # Feature array without the time column
    window_data = np.array([window.drop(columns=["timestamp"]).values for window in windows])

    labels = [assign_window_labels(window, t_evnt_start, t_evnt_end) for window in windows]
    window_start_times = [np.float64(window["timestamp"][0]) for window in windows]

    window_label_dataframe = pd.DataFrame(
        {
            "fault": np.array(labels, dtype=int),
            "fault_line": fault_target,
            "fault_location": fault_location,
            "sc_type": sc_type,
            "phase_select": phase_select,
            "sample_id": sample_id,
            "start_time": window_start_times,
        }
    )
    window_label_dataframe = window_label_dataframe.astype(
        {"fault_line": "str", "fault_location": "float"}
    )
    window_label_dataframe.reset_index(drop=True, inplace=True)

    return window_data, window_label_dataframe


def extract_and_label_windows(
    list_of_dfs: List[pd.DataFrame],
    batch_sample_ids: List[int],
    labels_df: pd.DataFrame,
    config: MainConfig,
    *,
    slice_episode=create_sliding_windows,
    window_backend="legacy",
) -> Tuple[np.ndarray, np.ndarray]:
    """Window a batch of episodes and apply the data sparsity scenario."""
    list_of_window_data, list_of_window_labels = [], []
    # Channel names in window order; the voltage/current/phase masks select by name.
    feature_names = None

    for sample_id, df in zip(batch_sample_ids, list_of_dfs):
        names = [column for column in df.columns if column != "timestamp"]
        if feature_names is None:
            feature_names = names
        elif names != feature_names:
            raise ChannelLayoutError(
                f"Episode {sample_id} has a different channel order than the rest of its batch."
            )
        try:
            labels_row = labels_df.loc[sample_id]
            if isinstance(labels_row, pd.DataFrame):
                labels_row = labels_row.iloc[0]
            window_data, window_labels = extract_windows_from_dataframe(
                dataframe=df,
                labels_series=labels_row,
                sample_id=sample_id,
                config=config,
                slice_episode=slice_episode,
            )
            list_of_window_data.append(window_data)
            list_of_window_labels.append(window_labels)
        except KeyError as e:
            logger.error(f"KeyError while processing sample {sample_id}: {e}")
            continue

    if not list_of_window_data or not list_of_window_labels:
        logger.error(
            "No valid windows or labels extracted. Ensure the input DataFrames and labels are correct."
        )
        return np.array([]), np.array([])

    window_data = np.concatenate(list_of_window_data, dtype=np.float32)
    window_data, _ = apply_sparsity_transform(
        window_data, config, feature_names, window_backend=window_backend
    )
    window_labels = np.concatenate(list_of_window_labels)

    logger.debug(f"Shape of batch X: {window_data.shape}, Shape of batch y: {window_labels.shape}")

    return window_data, window_labels


# ==========================================
# Batching and Compilation
# ==========================================


def save_windows_and_labels(
    window_data: np.ndarray,
    window_labels: np.ndarray,
    config: MainConfig,
    batch_id: int = 0,
) -> None:
    """Write one batch as intermediate .npy files (keeps memory bounded)."""
    if window_data.size == 0 or window_labels.size == 0:
        logger.error("No data to save. Exiting save function.")
        return

    output_dir, window_data_filename, window_labels_filename = get_window_file_paths(
        config, batch_id
    )
    os.makedirs(output_dir, exist_ok=True)

    np.save(os.path.join(output_dir, window_data_filename), window_data)
    np.save(os.path.join(output_dir, window_labels_filename), window_labels)


def combine_windows_and_labels(config: MainConfig) -> None:
    """Merge all intermediate batches into the final compressed X/y .npz files."""
    output_dir = get_windows_directory(config)
    if not os.path.exists(output_dir):
        logger.error(f"Output directory does not exist: {output_dir}")
        return

    window_length = config.window_extraction.window_length
    step_length_seconds = config.window_extraction.step_length_seconds
    pattern = re.compile(
        rf"^X_{config.dataset.topology}_batch\d+_{window_length}_{step_length_seconds}(?:\.\d+)?\.npy$"
    )
    # Natural sort keeps the window order identical to the episode order.
    selected_window_files = natsort.natsorted(
        file for file in os.listdir(output_dir) if pattern.match(file)
    )

    if not selected_window_files:
        logger.warning("No matching window files found. Skipping combination.")
        return

    logger.info(f"Combining {len(selected_window_files)} batches in {output_dir}")

    X_list = []
    y_list = []

    for file in selected_window_files:
        X_filepath = os.path.join(output_dir, file)
        y_filepath = os.path.join(output_dir, "y" + file[1:])

        if not os.path.exists(y_filepath):
            logger.error(f"Missing label file for {file}. Skipping this batch.")
            continue

        X_list.append(np.load(X_filepath, allow_pickle=True))
        y_list.append(np.load(y_filepath, allow_pickle=True))

        os.remove(X_filepath)
        os.remove(y_filepath)

    if not X_list:
        logger.error("No valid batches were processed. Exiting function.")
        return

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)

    X_path, y_path = generate_paths(config)
    np.savez_compressed(X_path, X=X)
    np.savez_compressed(y_path, y=y)
    logger.info(f"Saved X {X.shape} to {X_path} and y {y.shape} to {y_path}")


# ==========================================
# Data Loading
# ==========================================


def load_windows_and_labels(config: MainConfig) -> Tuple[np.ndarray, pd.DataFrame, bool]:
    """
    Load the windows of the active scenario. For fault localization only faulted
    windows are kept.
    """
    load_time = time()
    X_path, y_path = generate_paths(config)
    logger.info(f"Loading windows from {X_path}")

    X = np.load(X_path, allow_pickle=True)["X"]
    y = np.load(y_path, allow_pickle=True)["y"]

    X = np.asarray(X, dtype=np.float32)

    y = pd.DataFrame(y, columns=LABEL_COLUMNS)
    y["fault_line"] = y["fault_line"].astype("string")
    y["fault_location"] = y["fault_location"].astype(np.float32)
    y["sc_type"] = y["sc_type"].astype(np.int8)
    y["phase_select"] = y["phase_select"].astype(np.int8)
    y["fault"] = y["fault"].astype(np.int8)
    y.reset_index(drop=True, inplace=True)

    if config.training.fault_target == "fault_location":
        y = y[y["fault"] == 1]
        X = X[y.index]

    if len(X) != len(y):
        raise ValueError(f"Number of samples in X ({len(X)}) and y ({len(y)}) do not match.")
    if len(X) == 0:
        raise ValueError("No samples left after filtering.")

    logger.info(f"Loaded X: {X.shape}, y: {y.shape} in {time() - load_time:.2f} s.")

    return X, y, config.full_dataset


def get_labels(config: MainConfig) -> pd.DataFrame:
    """Read the per-episode labels CSV, indexed by sample_id."""
    labels_path = os.path.join(
        config.dataset.dataset_directory,
        f"{config.dataset.topology}_labels.csv",
    )
    labels = pd.read_csv(labels_path).set_index("sample_id")
    logger.info(f"Loaded labels from {labels_path}")
    return labels


def get_preprocessed_data(
    config: MainConfig, batch_size: int = 500
) -> Generator[Tuple[List[pd.DataFrame], List[int]], None, None]:
    """Yield batches of episode DataFrames (and their sample ids)."""
    preprocessed_data_directory = config.dataset.preprocessed_data_directory
    list_of_files = natsort.natsorted(
        f for f in os.listdir(preprocessed_data_directory) if f.endswith(".pkl")
    )
    logger.info(f"Found {len(list_of_files)} episodes in {preprocessed_data_directory}")
    list_of_sample_ids = [int(file.split("_")[0]) for file in list_of_files]

    for i in range(0, len(list_of_files), batch_size):
        if not config.full_dataset and i >= config.n_samples:
            break

        batch_files = list_of_files[i : i + batch_size]
        batch_sample_ids = list_of_sample_ids[i : i + batch_size]

        if not config.full_dataset:
            remaining_samples = config.n_samples - i
            batch_files = batch_files[:remaining_samples]
            batch_sample_ids = batch_sample_ids[:remaining_samples]

        batch_dfs = []
        for file in batch_files:
            df = pd.read_pickle(os.path.join(preprocessed_data_directory, file))

            # PROTECT-90 on Zenodo names the time column "time_s"
            if "timestamp" not in df.columns and "time_s" in df.columns:
                df = df.rename(columns={"time_s": "timestamp"})
            elif "timestamp" not in df.columns:
                raise KeyError(
                    f"Neither 'timestamp' nor 'time_s' found in file {file}. Columns: {df.columns.tolist()}"
                )

            batch_dfs.append(df)

        yield batch_dfs, batch_sample_ids


# ==========================================
# Entry Point
# ==========================================


@hydra.main(version_base=None, config_path="pkg://fcl_robustness.hydra_config", config_name="main-config")
def create_windows(config: MainConfig) -> None:
    """Build (or reuse) the window files for the configured scenario."""
    backend = config.get("window_backend", "legacy")
    if backend == "gridwaveforms":
        require_gridwaveforms()
        slice_episode = gridwaveforms_slicer(config)
    elif backend == "legacy":
        slice_episode = create_sliding_windows
    else:
        raise ValueError(f"Unknown window backend: {backend}")

    start_time = time()

    dataset_dir = config.dataset.dataset_directory
    if not os.path.exists(dataset_dir):
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    logger.info(
        f"Creating windows for {config.dataset.topology}, scenario '{sparsity_tag(config)}', "
        f"window length {config.window_extraction.window_length} s, "
        f"step {config.window_extraction.step_length_seconds} s"
    )

    X_path, y_path = generate_paths(config)
    if os.path.exists(X_path) and os.path.exists(y_path):
        logger.info(f"Windows already exist at {X_path}; nothing to do.")
        return

    labels = get_labels(config)
    total_files = len(labels) if config.full_dataset else min(len(labels), config.n_samples)

    with tqdm(total=total_files, desc="Processing episodes", unit="episode") as pbar:
        for batch_id, (batch_dfs, batch_ids) in enumerate(
            get_preprocessed_data(config, config.batch_size)
        ):
            valid = [i for i, sid in enumerate(batch_ids) if sid in labels.index]
            if not valid:
                continue

            batch_dfs = [batch_dfs[i] for i in valid]
            batch_ids = [batch_ids[i] for i in valid]

            # Resume support: skip batches written by an earlier, interrupted run
            output_dir, X_filename, y_filename = get_window_file_paths(config, batch_id)
            if os.path.exists(os.path.join(output_dir, X_filename)) and os.path.exists(
                os.path.join(output_dir, y_filename)
            ):
                logger.info(f"Batch {batch_id} already processed. Skipping.")
                pbar.update(len(batch_dfs))
                continue

            window_data, window_labels = extract_and_label_windows(
                batch_dfs, batch_ids, labels, config,
                slice_episode=slice_episode, window_backend=backend,
            )
            save_windows_and_labels(window_data, window_labels, config, batch_id=batch_id)
            pbar.update(len(batch_dfs))

    combine_windows_and_labels(config)

    logger.info(f"Window extraction completed in {time() - start_time:.2f} s.")


if __name__ == "__main__":
    create_windows()
