# GridWaveforms window parity

This repository's installed EUSIPCO and DPSP commands retain their published window builders.
The parity suite runs those builders twice on synthetic 48-channel recordings. On the second
pass it substitutes the GridWaveforms selector at the point where each builder cuts windows.
The benchmark's own labels, channel checks, and DPSP sparsity transforms still run.

The adapter converts each benchmark's historical width and stride to whole-sample durations and
starts at the first included row. It uses recorded timestamps at both crop edges. A dedicated
fixture checks that fitted-grid cropping shifts the first window on a six-decimal time base.

The **GridWaveforms parity** CI job installs both wheels in a separate Python 3.12 environment
using the public GridWaveforms commit pinned in the workflow. From an equivalent environment, run
the suite from outside the checkout:

```bash
python -m pytest --import-mode=importlib /path/to/checkout/tools/window-parity
```

The tests cover all five EUSIPCO durations and 29 DPSP preparation conditions. They compare source
rows, channel order, waveform values and dtypes, emitted labels, and fold membership. They require
no dataset download or GPU.

Changing either benchmark default requires a separate run against the public PROTECT-90 release.
For EUSIPCO, compare the consumed arrays and ordered metadata, including source waveform hashes
and folds. For DPSP, compare both prepared-file SHA-256 digests with the archived cache receipts for
every condition. Record any serialization differences alongside decoded-input comparisons.
