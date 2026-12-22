# PROTECT-90 noise pilot

This research pilot compares clean-trained and condition-specific retrained
fault-classification and fault-localization MLPs. It uses DPSP's 50 ms windows,
5 ms stride and published episode fold ledger, but a separate grouped inner
validation split and explicit early stopping. Its clean reference is therefore
not an exact reproduction of the historical DPSP results.

The pilot tests clean input and three **provisional synthetic** 20 dB conditions:
white noise, 1/f noise and a 250 Hz sinusoid. Noise is generated once per full
episode and channel. Its RMS is referenced to the interval from 81 to 31 ms
before annotated inception, preceding the earliest decision. Zero-reference
channels use the median pre-fault RMS of the same measurement quantity. The
operator is an offline stress generator, not a calibrated measurement-chain
model. Spectral normalization uses the complete generated episode.

Train, validation and test episodes are disjoint. The same test realization is
used for clean-trained and condition-trained models; training, validation and
test use different deterministic random streams. This pilot uses one model
seed and one test realization, so its numbers do not estimate variability.

After installing a wheel with its scientific dependencies, use a compute node:

```bash
python -m grid_protection_stress.noise_pilot prepare --data DATA --folds FOLDS --run RUN --wheel WHEEL
python -m grid_protection_stress.noise_pilot fit --run RUN --wheel WHEEL --task fc --condition clean
python -m grid_protection_stress.noise_pilot evaluate --run RUN --wheel WHEEL --task fc --condition clean
```

Run `fit` for each task (`fc`, `fl`) and condition (`clean`, `white`,
`power_law`, `narrowband`). Then run `evaluate` for each task and condition;
noisy evaluations require both the clean fit and the corresponding noisy fit.
Each result folder contains a receipt and predictions or fitted model. Preparation
and result publication use temporary directories and refuse to overwrite an
existing result. The ledger is authenticated before its waveform checksums are trusted. Use only
trusted release archives: pickle deserialization remains inherently unsafe for
untrusted data. The labels must match the pinned DPSP checksum. The supplied
wheel must contain the loaded pilot code. The run records its wheel hash,
Python and scientific-library versions, and verifies them at every stage.
Legacy pilot outputs lack this identity and must not be resumed with the new
runner. All data paths and compute resources must be selected by the user.

This is a pilot, not the full experiment. The full noise matrix remains on hold
until the pilot's results, assumptions and conditions have been reviewed.

## Full-study rehearsal (in progress)

`grid_protection_stress.noise_study_design` enumerates the proposed five-fold,
three-seed design. The experimental `noise_study_runner` prepares one fold,
trains individual models and evaluates individual predeclared cases. Its fold
cache and receipts have a separate identity from the pilot; they cannot be
resumed from legacy pilot outputs. Runs require the authenticated source data,
ledger and a wheel matching the loaded code. The evaluator checks the source
archive before and after each operation, which can be expensive on shared
storage.

The full-study runner is under verification. Do not interpret a successful
individual fit or evaluation as a completed study. The full experiment remains
on hold pending the bounded rehearsal, provenance and aggregation checks, and
review of its compute and storage costs.

The topology-aware study rule leaves the six current channels of each B line
flagged off unchanged, at both terminals; other channels retain their paired
synthetic noise. The prior median-reference fallback remains available only as
the legacy pilot behavior. The external-grid flag is study context, not a
reason to mask line measurements. The available labels have no load on/off flag.
The topology-aware 10/20 dB rehearsal also evaluates the 20 dB retrained models
at 10 dB; it does not authorize the full experiment.
