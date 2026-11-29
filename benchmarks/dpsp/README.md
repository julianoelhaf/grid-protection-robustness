# Reproduce the DPSP Global 2026 PROTECT-90 rerun

[Conference paper (DOI)](https://doi.org/10.1049/icp.2026.1934) ·
[IEEE Xplore](https://ieeexplore.ieee.org/document/11775371) ·
[Corrected arXiv v2](https://arxiv.org/abs/2512.15385v2) ·
[Paper BibTeX](CITATION.bib) ·
[PROTECT-90 v1.0.0](https://doi.org/10.5281/zenodo.21109169)

This guide covers the later 290-fit DPSP benchmark on PROTECT-90. The
paper's historical patched execution has not been recovered. Its results
can differ from these. For example, its 100 Hz localization MAE is
14.67% of line length; the rerun gives 13.69%.

| Result | Select in the reference table | Expected artifact |
| --- | --- | --- |
| Complete input | baseline, both tasks | Macro F1 0.989758667, MAE 7.766508321 |
| Sensor loss | current_loss_all, voltage_loss_all | Two ablations, each compared with its task baseline |
| Reduced sampling rate | downsampling_2 through downsampling_64 | Six rates from 3.2 kHz through 100 Hz |
| Relay and relay-group loss | relay_failure_*, bus_failure_* | Eight relays and groups 1–2, 3–6, 7–8; physical bus identities unverified |
| Phase and temporal loss | phase_failure_*, temporal_loss_* | Three phases and six gap durations |

[Reference table](../../src/grid_protection_robustness/dpsp_protocol/reference_scores.csv)
contains five fold values, their mean and population SD, and relative
change against the matching task baseline for all 58 groups.
[Condition matrix](../../src/grid_protection_robustness/dpsp_protocol/CONDITIONS.json)
and [fit IDs](../../src/grid_protection_robustness/dpsp_protocol/TASKS.json) define
the exact selection. Localization uses inception windows and reports percentage
of line length. See the [fixed folds](../../src/grid_protection_robustness/dpsp_protocol/episode_folds.csv)
and [execution provenance](../../src/grid_protection_robustness/dpsp_protocol/provenance.json).

## Set up and check the installation

Use Linux x86-64 and CPython 3.12.12 for exact replay. Set WHEEL to the
absolute path of the combined wheel, and DATA to the directory containing
hv_double_line_90kv_labels.csv and hv_double_line_90kv_preprocessed_data.zip
from the Zenodo record. Obtain the pure-Python ANTLR wheel as described in
the [shared setup guide](../../docs/reproduce.md). The reconstructed wheel
hashes are fixed in [the DPSP lockfile](requirements.lock).

    python3.12 -m venv .dpsp-env
    source .dpsp-env/bin/activate
    python -m pip download --only-binary=:all: --require-hashes       --find-links wheelhouse -r benchmarks/dpsp/requirements.lock -d wheelhouse
    python -m pip install --no-index --find-links wheelhouse --require-hashes       -r benchmarks/dpsp/requirements.lock
    python -m pip install --no-deps "$WHEEL"
    grid-protection-robustness dpsp smoke --run "$SCRATCH/dpsp-smoke" --data "$DATA"

Use a DPSP-only environment to preserve its training dependencies.
The 20-episode diagnostic smoke checks both model paths. Its scores have
no benchmark interpretation.

## Replay and verify

Prepare condition 0 from the original ZIP. Every waveform is checked
before deserialization. The installed runner checks both regenerated cache
files against the original hashes. Set TMPDIR to node-local storage where
available; a full preparation temporarily extracts roughly 23 GB of
waveforms and also needs space for the feature batches and final cache.
Use an allocated compute node and a separate run directory.

    RUN="$SCRATCH/dpsp"
    CLI=$(command -v grid-protection-robustness)
    "$CLI" dpsp prepare 0 --run "$RUN" --data "$DATA"
    "$CLI" dpsp case 0 --run "$RUN"
    "$CLI" dpsp case 7 --run "$RUN"

Fit 0 is classification fold 1; fit 7 is localization fold 3. On Woody
their archived-equivalent prediction files and metrics were checked against
the 290-fit archive. Each installed fit writes an evidence file and a
receipt with its held-out count, split hash, metrics, and archive match.
The two-fold replay tests fresh training. The supplement verifier checks
all 290 saved predictions without fitting.

    "$CLI" dpsp verify --supplement /path/to/extracted/supplement

## Full matrix on Slurm

Choose site-specific resources and ensure scratch quota before scheduling
the full grid. Each condition's cache is immutable within its run. Prepare
an explicit subset of conditions to stay within quota, wait for those
jobs, then submit their fits. Result receipts remain usable if old cache
arrays are pruned while retaining ready.json. Run prepare again in the
same run to restore pruned arrays and validate them against the receipt.

    sbatch --array=0-4%1 slurm/dpsp-prepare.sbatch "$CLI" "$RUN" "$DATA"
    # Wait for the preparation jobs before collecting eligible fit IDs.
    ids=$("$CLI" dpsp remaining --run "$RUN" --array)
    test -z "$ids" || sbatch --array="$ids%4" slurm/dpsp-case.sbatch "$CLI" "$RUN"
    # Repeat for conditions 5–28, then after all fits complete:
    "$CLI" dpsp summarize --run "$RUN"

Pass known scheduled fit IDs via remaining --active when resubmitting.
The terminal comparison is between summary.csv and reference_scores.csv,
using unrounded means, population SD, and baseline-relative changes.

## Attribution

The frozen software is MIT licensed and credits Julian Oelhaf and Mehran
Pashaei. See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
The [PROTECT-90 attribution](../../PROTECT-90-ATTRIBUTION.md) applies to
the derived episode metadata, including the DPSP fold assignments, row
maps, and derived classification and localization targets.
