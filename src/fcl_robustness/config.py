"""
Typed view of the Hydra configuration in ``config/``.

These dataclasses document the fields the code reads; Hydra passes a DictConfig with
the same structure at runtime.
"""

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class DatasetConfig:
    dataset_directory: str  # Folder holding the labels CSV and the preprocessed episodes
    preprocessed_data_directory: str  # Folder with one pickled DataFrame per episode
    topology: str  # Grid identifier used in file names (hv_double_line_90kv)
    sampling_frequency: int  # Hz


@dataclass
class WindowExtractionConfig:
    window_length: float  # Window duration (s)
    step_length_seconds: float  # Stride between windows (s)
    period_of_interest: float  # Crop +- this many seconds around fault inception
    windows_local_dir: str  # Sub-folder of dataset_directory for the window files


@dataclass
class DataSparsityConfig:
    bus_failure_id: int  # 0 = none, otherwise bus id (1-3)
    current_loss: bool  # Zero current channels
    downsampling_factor: int  # Keep every n-th sample
    phase_failure_id: str  # "None", "A", "B" or "C"
    relay_failure_ids: List[int]  # [0] = none, otherwise 1-indexed relay ids
    voltage_loss: bool  # Zero voltage channels
    zeroing_duration_s: float  # Length of a zeroed block across all channels (s)


@dataclass
class ModelConfig:
    model_name: str  # mlp_classifier or mlp_regressor
    models_out_path: str  # Where the best-fold model is saved
    hidden_layer_sizes: List[int]
    activation: str
    solver: str
    learning_rate_init: float
    max_iter: int
    early_stopping: bool
    n_iter_no_change: int
    validation_fraction: float
    verbose: bool  # Print the loss per epoch (no effect on training)
    random_state: int


@dataclass
class TrainingConfig:
    n_splits: int  # Folds of the grouped cross-validation
    random_state: int
    fault_target: str  # fault_class or fault_location
    folds: Optional[List[int]]  # 1-indexed folds to run; None = all


@dataclass
class MlflowConfig:
    tracking_uri: str
    experiment_name: str


@dataclass
class MainConfig:
    batch_size: int  # Episodes per batch during window extraction
    full_dataset: bool  # Use all episodes, or only the first n_samples
    n_samples: int
    dataset: DatasetConfig
    window_extraction: WindowExtractionConfig
    data_sparsity: DataSparsityConfig
    model: ModelConfig
    training: TrainingConfig
    mlflow: MlflowConfig
