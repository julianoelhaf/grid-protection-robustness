# Reproduce EUSIPCO v2.0.0

Use CPython 3.12 on Linux x86_64. Download wheels while online, then use the same
wheelhouse and environment on every compute node.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
mkdir -p wheelhouse
bash tools/build-antlr-wheel.sh wheelhouse
python -m pip download --find-links wheelhouse --require-hashes --only-binary=:all: -r requirements.lock -d wheelhouse
python -m pip install --no-index --find-links wheelhouse --require-hashes -r requirements.lock
python -m pip wheel --no-build-isolation --no-deps --no-index -w dist .
python -m pip install --no-index --no-deps dist/grid_protection_robustness-2.0.0-py3-none-any.whl
```

The locked ANTLR wheel is built from the upstream 4.9.3 source distribution.
The bootstrap checks the source hash and builds with the locked tooling. The
resulting wheel must match the hash in `requirements.lock`. On Woody, stage the official PROTECT-90 v1.0.0 labels
and ZIP before submitting work. Keep the source ZIP and extracted caches outside
Git. The preparation step validates every episode's SHA-256 before loading its
pickle. Check the downloaded archives against the official file hashes.

```bash
cd /path/to/staged-data
md5sum -c <<'EOF'
5f015330f77ed53b76bd5db26e83c48d  hv_double_line_90kv_labels.csv
7cf176f169299b825ba6a6be102edca8  hv_double_line_90kv_preprocessed_data.zip
EOF
```

From an allocated compute node, run the 20-episode sample in its own directory.
Both tasks run with complete input and phase-A loss.

```bash
grid-protection-robustness eusipco smoke --run /scratch/eusipco-smoke --data /path/to/staged-data --jobs 4
```

Run the five preparation tasks on Slurm. Set the resource flags and working
directory for your site. The preparation launcher requests 16 GiB. Wait for preparation and inspect the manifests before
submitting the case array.

```bash
sbatch slurm/prepare.sbatch "$(command -v grid-protection-robustness)" /scratch/eusipco /path/to/staged-data
bash slurm/submit-remaining.sh /scratch/eusipco
grid-protection-robustness eusipco summarize --run /scratch/eusipco
```

The default retry throttle is four. A new submission includes only incomplete
cases, excludes pending cases in this launcher's Slurm arrays, and skips active
case locks. Damaged results are reported separately. Once a case is inactive,
quarantine it with `grid-protection-robustness eusipco repair-case CASE --run /scratch/eusipco`.
The next submission can retry that case. If a window's manifest is unavailable,
restore it with `prepare`; submissions for other windows can continue.
Incomplete cases also require their cache inputs to be present before submission.
Completed receipts remain valid after pruning arrays. Retrying a case reclaims its
abandoned staging directories while holding its case lock.
Duplicate tasks cannot publish a second result. Summarization reads
the case receipts across arrays. The output directory is bound to the installed
code, protocol, episode split, data identity and environment. Leave the run
manifest, completed cases, and cache manifests in place. Window CSV files retain
the row order needed for prediction verification. Before reclaiming space,
wait for fits using the window to finish. You can then remove just that window's
`x.npy`. Run `prepare` for the same window and run directory to restore the array
after matching its checksum against the retained manifest.

Before extracting the supplement, compare its SHA-256 against the release's
`SHA256SUMS.txt`. Then invoke the installed verifier, which also checks the
prediction inventory against its pinned hash.

```bash
grid-protection-robustness eusipco verify --supplement /path/to/extracted-supplement
```

The verifier checks the pinned fold assignment, row uniqueness, eligible
held-out rows, ground-truth labels, fault families and all reported macro F1
scores. It regenerates both published tables and compares their SHA-256
digests. The supplement contains prediction arrays, row maps and original
execution provenance. It excludes waveform files, derived arrays, and logs.

## Legacy compatibility commands

The `sparse_fault_detect` preprocessing and window commands resolve
`dataset.preprocessed_data_directory` relative to `dataset.data_directory`
and Hydra's original working directory. The default is `data/preprocessed`.
An absolute directory override is also supported. Legacy training exports the
selected fold's fitted scaler and classifier together as a pipeline, so saved
models accept raw flattened windows after the configured sparsity transform.

## Compare the GridWaveforms slicing backend

Both EUSIPCO and DPSP use the legacy window builders by default. To evaluate
GridWaveforms, install the `gridwaveforms` extra in a separate verification
environment. The extra pins GridWaveforms to commit
[`d2099516`](https://github.com/julianoelhaf/GridWaveforms/tree/c20d6a3b56666690f7880e6a5a3c3097bc0349e3).
For published cache comparisons, use the corresponding study's locked
environment and preserve its dependency versions when adding the extra. The GridWaveforms direct Git installation metadata lets the runner verify
the revision.

```bash
python -m pip install '.[gridwaveforms]'
# In a separate environment for DPSP smoke tests:
python -m pip install '.[dpsp,gridwaveforms]'
```

GridWaveforms supplies waveform slices. Each study still derives labels from
the measured first and last sample timestamps using its strict 1 ms onset
margin. DPSP still applies its sparsity transforms and flattens the resulting
windows in the original order. Use fresh run directories for each backend.
The run binding records the GridWaveforms revision when selected.

```bash
grid-protection-robustness eusipco smoke --data /path/to/staged-data \
  --run /scratch/eusipco-gridwaveforms-smoke --window-backend gridwaveforms
grid-protection-robustness dpsp smoke --data /path/to/staged-data \
  --run /scratch/dpsp-gridwaveforms-smoke --window-backend gridwaveforms

python -m grid_protection_robustness.window_parity episode eusipco \
  --data /path/to/staged-data --episode 3 --window 20
python -m grid_protection_robustness.window_parity episode dpsp \
  --data /path/to/staged-data --episode 5309 --window 50
```

The adapter selects GridWaveforms' `recorded_timestamps` crop rule to reproduce
the original inclusive comparisons. For example, PROTECT-90 episode 5309
starts at 236.406 ms under both benchmark backends.

To verify the published caches, prepare each EUSIPCO width (10, 20, 30, 40 and 50 ms) and each
DPSP condition (0–28) with both backends. These commands illustrate one
geometry and one condition. Use the complete official PROTECT-90 files and run
the commands in the corresponding study environment. Prepare and compare one
geometry or condition at a time when scratch capacity is limited.

```bash
for backend in legacy gridwaveforms; do
  grid-protection-robustness eusipco prepare 20 --data /path/to/staged-data \
    --run "/scratch/eusipco-$backend" --window-backend "$backend"
done
python -m grid_protection_robustness.window_parity cache eusipco \
  --legacy-run /scratch/eusipco-legacy \
  --candidate-run /scratch/eusipco-gridwaveforms --window 20

for backend in legacy gridwaveforms; do
  grid-protection-robustness dpsp prepare 0 --data /path/to/staged-data \
    --run "/scratch/dpsp-$backend" --window-backend "$backend"
done
python -m grid_protection_robustness.window_parity cache dpsp \
  --legacy-run /scratch/dpsp-legacy \
  --candidate-run /scratch/dpsp-gridwaveforms --condition 0
```

The EUSIPCO comparison checks exact waveform bytes against a fresh legacy build
and verifies the published SHA-256 values for the label CSV and metadata.
DPSP compares the generated array archives against the published SHA-256
values for both inputs and labels. Smoke tests cover a subset of episodes.
Changing the default requires full parity across both studies.

The opt-in backend uses GridWaveforms for recorded-time slicing and physical
channel lookup. Each study still owns its onset label, perturbation order,
folds, and evidence checks. Use a fresh run directory for this backend build:
saved runs bind to the installed source and environment. Use the original
wheel and environment to resume a run created by an earlier release.
