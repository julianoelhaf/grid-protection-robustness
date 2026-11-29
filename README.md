# Grid Protection Robustness

Two studies on how missing measurements affect machine learning for power-system protection. Both benchmarks use [PROTECT-90 v1.0.0](https://zenodo.org/records/21109169), with 9,022 simulated episodes and fixed episode folds. The linked benchmark results come from the later PROTECT-90 runs.

## EUSIPCO 2025

Random forests for fault detection and faulted-line identification. The all-fault extension covers 260 cases and 1,300 fits.

Without current measurements, fault detection stayed near 0.99 macro F1 and **line identification dropped from 0.996 to 0.359**. These scores average five window lengths.

[Paper](https://arxiv.org/abs/2505.15560v2) · [BibTeX](benchmarks/eusipco/CITATION.bib) · [Reproduce](benchmarks/eusipco/README.md) · [PROTECT-90 results](benchmarks/eusipco/matrix_summary.csv)

## DPSP Global 2026

Neural networks for fault classification and localization. The PROTECT-90 rerun covers 29 conditions and 290 fits.

Without current measurements, classification fell from 0.990 to 0.964 macro F1 and **mean localization error rose from 7.77% to 20.56%** of line length.

[Paper](https://arxiv.org/abs/2512.15385v2) · [BibTeX](benchmarks/dpsp/CITATION.bib) · [Reproduce](benchmarks/dpsp/README.md) · [PROTECT-90 results](src/grid_protection_robustness/dpsp_protocol/reference_scores.csv)

## Citation and licenses

Cite the paper for the benchmark you use and the [PROTECT-90 dataset](https://doi.org/10.5281/zenodo.21109169). The software is MIT licensed under the [project license](LICENSE) and the [DPSP notice](benchmarks/dpsp/LICENSE). The dataset is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [dataset attribution](PROTECT-90-ATTRIBUTION.md) for creator credit and how each benchmark uses the data.
