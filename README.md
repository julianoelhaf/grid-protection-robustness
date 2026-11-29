<h1 align="center">Grid Protection Robustness</h1>

<p align="center"><strong>How well can machine learning protect the grid when measurements disappear?</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2505.15560v2"><img src="https://img.shields.io/badge/Paper-EUSIPCO_2025-2457AD?style=for-the-badge" alt="EUSIPCO 2025 paper"></a>
  <a href="https://arxiv.org/abs/2512.15385v2"><img src="https://img.shields.io/badge/Paper-DPSP_Global_2026-A84324?style=for-the-badge" alt="DPSP Global 2026 paper"></a>
  <a href="https://doi.org/10.5281/zenodo.21109169"><img src="https://img.shields.io/badge/Dataset-PROTECT--90-00645C?style=for-the-badge" alt="PROTECT-90 dataset"></a>
  <a href="#reproduce"><img src="https://img.shields.io/badge/Start-Reproduce-33465C?style=for-the-badge" alt="Start reproducing"></a>
</p>

Two benchmarks test what models can still infer when current, voltage, or other measurements are missing. Both use **9,022 simulated fault episodes** from [PROTECT-90 v1.0.0](https://zenodo.org/records/21109169) with fixed episode splits.

Loss of current has a very different effect across tasks. Fault detection stays near 0.99 macro F1, while identifying the faulted line and estimating the fault location become much harder.

![Current-loss comparison. Detection macro F1 changes from 0.993 to 0.995, faulted-line identification from 0.996 to 0.359, and fault classification from 0.990 to 0.964. Localization MAE rises from 7.77% to 20.56% of line length.](docs/media/current-loss.png)

*PROTECT-90 rerun results. EUSIPCO F1 averages five window lengths. DPSP values are means over five episode-grouped folds. Higher F1 and lower localization MAE are better. [Regenerate the figure](tools/plot_readme_results.py).*

## Reproduce

| Study | What to run | Where to start |
| --- | --- | --- |
| **EUSIPCO 2025** | Random forests for fault detection and faulted-line identification. 260 cases, 1,300 fits. | [Guide](benchmarks/eusipco/README.md) · [Results](benchmarks/eusipco/matrix_summary.csv) · [v2.0.0 release](https://github.com/julianoelhaf/grid-protection-robustness/releases/tag/v2.0.0) |
| **DPSP Global 2026** | Neural networks for fault classification and fault localization. 29 conditions, 290 fits. | [Guide](benchmarks/dpsp/README.md) · [Results](src/grid_protection_robustness/dpsp_protocol/reference_scores.csv) |

Each guide links the locked environment, input files, smoke test, full run, and evidence verifier for its study. The results above come from the later PROTECT-90 benchmarks. The guides identify differences from the historical paper results.

## Cite

Cite the relevant conference paper and the [PROTECT-90 dataset](https://doi.org/10.5281/zenodo.21109169).

<details open>
<summary><strong>EUSIPCO 2025 · BibTeX</strong></summary>

```bibtex
@inproceedings{oelhaf2025sparsity,
  author    = {Oelhaf, Julian and Kordowich, Georg and Kim, Changhun and
               P{\'e}rez-Toro, Paula Andrea and Maier, Andreas and
               J{\"a}ger, Johann and Bayer, Siming},
  title     = {Impact of Data Sparsity on Machine Learning for Fault Detection
               in Power System Protection},
  booktitle = {2025 33rd European Signal Processing Conference (EUSIPCO)},
  year      = {2025},
  pages     = {1997--2001},
  doi       = {10.23919/EUSIPCO63237.2025.11226584}
}
```

</details>

<details open>
<summary><strong>DPSP Global 2026 · BibTeX</strong></summary>

```bibtex
@inproceedings{oelhaf2026robustness,
  author    = {Oelhaf, Julian and Pashaei, Mehran and Kordowich, Georg and Bergler, Christian and
               Maier, Andreas and J{\"a}ger, Johann and Bayer, Siming},
  title     = {Robustness Evaluation of Machine Learning Models for Fault Classification and
               Localization in Power System Protection},
  booktitle = {20th IET International Conference on Developments in Power System Protection
               (DPSP Global 2026)},
  series    = {IET Conference Proceedings},
  pages     = {188--193},
  year      = {2026},
  publisher = {IET},
  doi       = {10.1049/icp.2026.1934}
}
```

</details>

The software is [MIT licensed](LICENSE), with a separate [DPSP copyright notice](benchmarks/dpsp/LICENSE). PROTECT-90 material is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [dataset attribution](PROTECT-90-ATTRIBUTION.md) for creator credit.

---

<p align="center">
  <a href="https://lme.tf.fau.de/"><img src="https://lme.tf.fau.de/wp-content/uploads/2019/10/cropped-prl_logo_new_blue_nolettering-e1572437106328-180x180.png" height="55" alt="Pattern Recognition Lab"></a>
  &nbsp;&nbsp;&nbsp;
  <a href="https://www.fau.eu/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://www.fau.eu/wp-content/themes/FAU-Elemental/assets/images/Logo-white.svg">
      <img src="https://www.fau.eu/wp-content/themes/FAU-Elemental/assets/images/logo-print.svg" height="42" alt="Friedrich-Alexander-Universität Erlangen-Nürnberg">
    </picture>
  </a>
</p>

<p align="center"><a href="https://lme.tf.fau.de/">Pattern Recognition Lab</a> · <a href="https://www.fau.eu/">Friedrich-Alexander-Universität Erlangen-Nürnberg</a></p>
