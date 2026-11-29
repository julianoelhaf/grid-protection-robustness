# Grid Protection Robustness

**Two papers on what happens when power-system protection loses measurements.**

Both benchmarks use [PROTECT-90 v1.0.0](https://zenodo.org/records/21109169), a public dataset of 9,022 simulated episodes across four fault families. Each benchmark publishes its own experiment matrix, fixed episode folds, and held-out evidence. The later PROTECT-90 results are documented separately from the results in the papers.

| Study | What it evaluates | Start here |
| --- | --- | --- |
| **EUSIPCO 2025** | Random forests for fault detection and faulted-line identification. The all-fault extension covers 260 cases and 1,300 fits. | [Paper](https://arxiv.org/abs/2505.15560v2) · [BibTeX](benchmarks/eusipco/CITATION.bib) · [Reproduce](benchmarks/eusipco/README.md) · [Results](benchmarks/eusipco/matrix_summary.csv) |
| **DPSP Global 2026** | Neural networks for fault classification and fault localization. The PROTECT-90 rerun covers 29 conditions and 290 fits. | [Paper](https://arxiv.org/abs/2512.15385v2) · [BibTeX](benchmarks/dpsp/CITATION.bib) · [Reproduce](benchmarks/dpsp/README.md) · [Results](src/grid_protection_robustness/dpsp_protocol/reference_scores.csv) |

## What happens when current measurements are lost?

- **EUSIPCO:** Fault detection stayed near 0.99 macro F1, while faulted-line identification fell from **0.996 to 0.359**. These scores average the five window lengths.
- **DPSP:** Classification fell from **0.990 to 0.964** macro F1, while mean localization error rose from **7.77% to 20.56%** of line length.

## Reproduce

Choose a paper’s guide above for its locked Python environment, data setup, and commands to verify the evidence or train the models. After setup, a short run with real data exercises both tasks in the study you select.

```bash
grid-protection-robustness eusipco smoke --data "$DATA" --run runs/eusipco-smoke
grid-protection-robustness dpsp smoke --data "$DATA" --run runs/dpsp-smoke
```

## Citation and licenses

Use the BibTeX beside the relevant paper above and cite [PROTECT-90](https://doi.org/10.5281/zenodo.21109169) when using the benchmark data. The software is MIT licensed. Retain the [project license](LICENSE) and the [DPSP software notice](benchmarks/dpsp/LICENSE). PROTECT-90 is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [dataset attribution](PROTECT-90-ATTRIBUTION.md) for creator credit and how the benchmarks use episode metadata.
