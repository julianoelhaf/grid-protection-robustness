<h1 align="center">Grid Protection Robustness</h1>

<p align="center"><strong>How well can machine learning protect the grid when relay measurements are degraded?</strong></p>

<p align="center">
  <a href="https://doi.org/10.23919/EUSIPCO63237.2025.11226584"><img src="https://img.shields.io/badge/IEEE-EUSIPCO_2025-2457AD" alt="EUSIPCO 2025 paper (IEEE)"></a>
  <a href="https://doi.org/10.1049/icp.2026.1934"><img src="https://img.shields.io/badge/IET-DPSP_Global_2026-A84324" alt="DPSP Global 2026 paper (IET)"></a>
  <a href="https://doi.org/10.5281/zenodo.21109169"><img src="https://img.shields.io/badge/Dataset-PROTECT--90-00645C" alt="PROTECT-90 dataset"></a>
  <a href="#reproduce"><img src="https://img.shields.io/badge/Start-Reproduce-33465C" alt="Start reproducing"></a>
</p>

We test how well machine learning detects, identifies, classifies, and locates faults when relay measurements are incomplete. Both benchmarks use **9,022 simulated fault episodes** from [PROTECT-90 v1.0.0](https://zenodo.org/records/21109169) with fixed episode splits.

[![Waveform poster. The same PROTECT-90 phase-A current and voltage pair under complete input, current loss, a 20 ms gap, and 400 Hz decimation. Current rises and voltage oscillates as the fault begins. Both changes remain visible after the gap.](docs/media/measurement-poster.svg)](docs/media/measurement-poster.svg)

[Open full-size figure](docs/media/measurement-poster.svg)

*A 50 ms excerpt from a 362 ms three-phase fault in PROTECT-90 episode 3767. The fault is still active when the 20 ms gap ends. Each channel is scaled to its peak absolute value in the complete window. Dots mark the samples retained at 400 Hz.*

[Waveform attribution](PROTECT-90-ATTRIBUTION.md) · [Regenerate the poster](tools/plot_measurement_poster.py)

**Tested disruptions.** Loss of current, voltage, a phase, a relay or a group of relays, contiguous gaps, and lower sampling rates. The benchmark guides define the exact conditions for each paper.

**Possible extensions.** Additive measurement noise, sensor gain or offset errors, clipping, sampling jitter, and clock offsets between relays.

**What changed most under current loss?** EUSIPCO fault detection stayed near 0.99 macro F1, while faulted-line identification fell from 0.996 to 0.359. DPSP localization error rose from 7.77% to 20.56% of line length. [See the current-loss comparison](docs/media/current-loss.png).

## Reproduce

| Study | What to run | Where to start |
| --- | --- | --- |
| **EUSIPCO 2025** | Random forests for fault detection and faulted-line identification. | [Guide](benchmarks/eusipco/README.md) · [Results](benchmarks/eusipco/matrix_summary.csv) · [v2.0.0 release](https://github.com/julianoelhaf/grid-protection-robustness/releases/tag/v2.0.0) |
| **DPSP Global 2026** | Neural networks for fault classification and localization. | [Guide](benchmarks/dpsp/README.md) · [Results](src/grid_protection_robustness/dpsp_protocol/reference_scores.csv) |

Each guide links the locked environment, input files, smoke test, full run, and evidence verifier for its study. The guides document differences between the PROTECT-90 reruns and the papers.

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
