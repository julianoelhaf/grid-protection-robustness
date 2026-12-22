# Unified study protocol

Code: `src/grid_protection_robustness/unified/`. Tests: `tests/unified/`.

## Data

- **Episodes and folds:** PROTECT-90 v1.0.0, all 9,022 episodes. The five folds are pinned in `protocol/episode_folds.csv`. They are identical in both published studies.
- **Window caches:** the verified EUSIPCO v2 caches.
  - Windows of 10, 20, 30, 40 and 50 ms, at a 5 ms stride, within ±80 ms of inception.
  - 6.4 kHz, 48 channels (8 relays x I/V x 3 phases), stored as float32.
  - Each cache's row map must equal the pinned `executed_window_sha256`.
- **Labels:** fixed before any restriction. A window counts as an onset window when inception lies more than 1 ms inside it on both sides. The DPSP rerun uses the same rule.

## Tasks

| Key | Task | Windows | Target |
| --- | --- | --- | --- |
| `fd` | Fault detection | all | onset (0/1) |
| `fli` | Faulted-line identification | onset | `fault_target`, 4 lines |
| `fc` | Fault classification | all | 10 fault types from (`sc_type`, `phase_select`), 0 = no onset |
| `fl` | Fault localization | onset | `sc_location`, % of line length (float32 rounding as in DPSP) |

## Models

All models use the published settings with `random_state = seed`. Inputs are the restricted windows, flattened. A `StandardScaler` is fitted on the training fold only.

| Key | Classification (`fd`, `fli`, `fc`) | Localization (`fl`) |
| --- | --- | --- |
| `rf` | `RandomForestClassifier()` defaults (EUSIPCO) | `RandomForestRegressor(max_features="sqrt")`, otherwise defaults |
| `mlp` | DPSP classifier: 100 units, Adam, 200 iterations, no early stopping | DPSP regressor: 511 + 309 units, lr 1.38e-4, up to 2,000 iterations, early stopping |

The random-forest regressor is new. The `max_features="sqrt"` choice matches the classifier's feature sampling. The regressor default would try all 15,360 features at every split.

## Restrictions

The grid is the union of both studies' restrictions: 140 window x restriction cells.

| Restriction | Values | Applied as |
| --- | --- | --- |
| `complete` | — | unchanged |
| `current_loss` / `voltage_loss` | — | zero all current / voltage channels |
| `phase` | A, B, C | zero the current and the voltage of that phase at every relay |
| `relay` | 1–8 | zero the relay's six channels; relays numbered in file order |
| `bus` | 1, 2, 3 | zero every relay at that bus: {R1,R2}, {R3–R6}, {R7,R8} |
| `decimation` | 2, 4, 8, 16, 32, 64 | keep every k-th sample (3.2 kHz down to 100 Hz), no anti-alias filter |
| `gap_ms` | 5–45 in 5 ms steps, shorter than the window | zero all channels on `int(g/1000 * 6400)` samples from sample `int(0.1 n)` |

Channels are selected by their recorded names (`Bus_<b>_Line_<xx>_<yy><C>_<cur|vol>_L<p>_<A|V>`). `tests/unified/test_masks.py` shows that every restriction equals both published implementations:

- **EUSIPCO `sparse_fault_detect`:** all 130 published window x restriction pairs.
- **DPSP `fcl_robustness`:** all 29 conditions, with the configs composed from `CONDITIONS.json`.

## Scoring

- **Classification:** macro F1 over the union of true and predicted classes, plus accuracy. With all classes present this equals the EUSIPCO convention.
- **Localization:** MAE, RMSE, median and 95th-percentile absolute error, and R².
- **Strata:** every fold is scored on all held-out windows and per fault family.
- **Spreads:** population SDs, both across the five folds within a seed (`sd_folds`) and across seed means (`sd_seeds`).
- **Change:** each cell is compared with complete inputs at the same window, task, model, stratum and seed. For MAE, a positive change is worse.

## Evidence per fit

`results/<key>/` contains two files.

**`predictions.npz`:**
- cache rows, truth and prediction;
- class probabilities and class order, for classifiers.

**`receipt.json`:**
- the fit;
- the run and cache digests;
- the train and test sizes;
- the fit and prediction times and peak memory;
- the prediction digest;
- the scores.

Each result directory is published by one rename. A lock per fit prevents duplicate work.

The run binding (`unified-run.json`) fixes the caches, the plan digest, the code digests and the package versions. A run refuses fits after any of these change.
