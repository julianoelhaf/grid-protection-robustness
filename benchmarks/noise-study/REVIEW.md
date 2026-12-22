# Pilot code and protocol review

Reviewed the pilot snapshot whose installed noise modules have SHA-256 hashes
matching the branch files. This is a review of the running pilot, not an
independent review by another person or a release approval.

## Findings and fixes

1. **The waveform ledger is not pinned by the reader.** `noise_pilot.prepare`
   accepts any `--folds` file; `load_episode` then verifies a pickle against the
   checksum supplied by that file before deserializing it. An untrusted ledger
   and archive can therefore agree on a malicious pickle. Bind the release
   ledger to an embedded trusted checksum before deserialization, and document
   that pickle input must be trusted. The running pilot used the ledger installed
   with the verified wheel; this finding does not establish that its inputs were
   altered. Fixed for new runs by authenticating the ledger bytes before
   parsing them; the original pilot remains unchanged.
2. **The run receipt does not bind the environment or code.** The manifest
   records input and condition hashes but not the pilot wheel hash, Python,
   NumPy or scikit-learn versions, or source revision. The archived artifacts
   and job records provide external evidence for this pilot, but the result
   directory alone cannot establish or reproduce the training environment.
   Fixed for new runs: preparation records the wheel hash, loaded module
   hashes, Python and scientific-library versions; fitting and evaluation
   verify the same identity before and after reading inputs. Legacy runs are
   explicitly refused by the updated runner.

## Verified for the current pilot

- The 207,506 clean windows and episode ids exactly match the existing 50 ms
  PROTECT-90 window cache. All source episodes were validated against the
  wheel-installed waveform ledger during preparation.
- The episode splits contain 6,495 training, 722 validation and 1,805 test
  episodes with no overlap. The held-out group matches the archived GroupKFold
  split for both classification and localization.
- Noise is generated once per episode, with separate deterministic streams for
  train, validation and test; both models in an evaluation read the same test
  condition array. The scaling interval ends before the first decision.
- The new validation and early-stopping procedure differs from the DPSP
  historical implementation. This is a separate pilot baseline, not an exact
  reproduction. One fold, model seed and test-noise realization do not estimate
  robustness across folds or realizations.
- The pilot uses 20 dB synthetic white, 1/f and 250 Hz conditions. It is not a
  field-calibrated noise model. The manifest reports 53,142 substituted
  episode-channel references for each noisy condition; the floor is a modelling
  choice, not a measured instrument-noise floor.
