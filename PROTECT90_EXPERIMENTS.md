# Tracing the EUSIPCO and DPSP results

| Study | Versioned evidence | Run records (author's storage, not public) |
|---|---|---|
| EUSIPCO, detection and line identification | [Protocol](benchmarks/eusipco/protocol.md), [fold scores](benchmarks/eusipco/all_fold_scores.csv), [summary](benchmarks/eusipco/matrix_summary.csv) | `eusipco_protect90_v2_matrix_20261125/results/<case>/` |
| DPSP, classification and localization | [Rerun and reference values](benchmarks/dpsp/README.md) | Supplement named by `dpsp_supplement` in the diagnostics manifest |

The source packages are [sparse_fault_detect](src/sparse_fault_detect/) and [fcl_robustness](src/fcl_robustness/). Follow the [reproduction guide](docs/reproduce.md) for running the benchmarks.

## Audit trail

The author's `framework_diagnostics_20261220/manifest.json` records the inputs and the repository revision at the time. That revision predates the commit of `tools/framework_diagnostics.py`; later manifests also record the checksum of the script. Its sibling `checks.json` reports 1,300 EUSIPCO and 290 DPSP comparisons with zero maximum absolute difference against their respective reference artifacts. The manifest dated 20 December 2026 contains no unified run. A zero comparison count for that experiment provides no validation.

For EUSIPCO, join by case, fold and fault family. Use the all-family row for the overall score. For DPSP, distinguish published results from the later rerun. Keep `relay_map.csv`, `cross_task.csv`, `strata_folds.csv.gz`, the associated `shards/` and `logs/` with the private diagnostic records. Preserve each study's own reference condition when reporting changes.
