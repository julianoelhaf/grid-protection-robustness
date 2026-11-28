# Reproduce the EUSIPCO 2025 study and the PROTECT-90 extension

[Corrected paper (arXiv v2)](https://arxiv.org/abs/2505.15560v2) ·
[Conference paper](https://doi.org/10.23919/EUSIPCO63237.2025.11226584) ·
[Paper BibTeX](../../README.md#citation-and-licenses) ·
[Protocol and full results](protocol.md)

The corrected paper reports the original three-phase study. The v2.0.0
release evaluates all four fault families with 9,022 episodes. Use
eusipco-arxiv-v2 at commit 1f6eedb83ced6cf713a41d863e3f8080afe9ef1e in the
[legacy repository](https://github.com/julianoelhaf/eusipco2025-sparse-fault-detect)
to identify the paper-era source. The v2.0.0 results below are the extension.

| Result | Select in matrix_summary.csv | Output |
| --- | --- | --- |
| Complete inputs | complete_input | Detection and line macro F1 by window and fault family |
| Reduced sampling rate | decimation | Four reduced sampling rates |
| Measurement loss | missing_current, missing_voltage, phase_loss | Sensor and phase ablations |
| Communication loss | relay_loss, bus_loss, gap_ms | Relay, bus, and fixed-duration gap ablations |

Use [matrix_summary.csv](matrix_summary.csv) for the means and sample SDs
and [all_fold_scores.csv](all_fold_scores.csv) for the five fold values.
The [case matrix](../../src/grid_protection_robustness/protocol/matrix.csv)
and [fixed folds](../../src/grid_protection_robustness/protocol/episode_folds.csv)
identify exactly which fits generated them.

## Verify first

Download the [v2.0.0 release](https://github.com/julianoelhaf/grid-protection-robustness/releases/tag/v2.0.0)
and verify the supplement SHA-256 before extracting it. Install the
wheel with the EUSIPCO lockfile using the [full setup guide](../../docs/reproduce.md).

    grid-protection-robustness eusipco verify --supplement /path/to/extracted/supplement

The verifier checks the 1,300 held-out prediction files and 6,500 scores
and reproduces both CSVs byte for byte.

## Run the models

Stage the official [PROTECT-90 v1.0.0](https://doi.org/10.5281/zenodo.21109169)
labels and ZIP. Run the smoke test with a separate directory, then use
the [Slurm setup and recovery instructions](../../docs/reproduce.md).

    grid-protection-robustness eusipco smoke --data "$DATA" --run "$SCRATCH/eusipco-smoke"
    grid-protection-robustness eusipco prepare 50 --data "$DATA" --run "$SCRATCH/eusipco"
    grid-protection-robustness eusipco case 230 --run "$SCRATCH/eusipco"
    # After preparing all five windows and completing all 260 cases:
    grid-protection-robustness eusipco summarize --run "$SCRATCH/eusipco"

Case 230 is 50 ms complete-input line identification. Its held-out
predictions were replayed exactly on Woody. The complete run writes
all_fold_scores.csv and matrix_summary.csv to the run directory.
