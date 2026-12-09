# Causal protection stress replay

The runner applies a current-pickup rule and a learned detector to identical
recorded inputs. It reports trip correctness and decision timing for clean replay,
phase-L1 current dropout, a contiguous measurement gap, and seeded additive noise.

## Replay concepts

| Concept | How replay represents it |
| --- | --- |
| System under test | The algorithm and its fitted settings, operating on an ordered set of measurement channels. |
| Scenario and expected behavior | The event and measurement point, with a requirement to assert or restrain. |
| Stress condition | A change to the input, such as a measurement gap. The clean condition supplies a paired reference. |
| Execution mode | Causal replay feeds successive windows from a fixed recording. Batch evaluation works on prepared inputs or predictions. In closed-loop simulation, algorithm actions can change future measurements. This command implements causal replay. |
| Evaluation methodology and criteria | The scoring rules and requirements. For example, first-assertion delay is a measurement and the plan's deadline determines the timing verdict. |
| Test suite and evidence | The replay plan combines the episodes, stresses, and settings. The reports record verdicts, provenance, and optional per-window decisions. |

## Run the synthetic demo

From a checkout, install the package with the pinned GridWaveforms extra.

```bash
python -m pip install '.[gridwaveforms]'
python examples/stress_replay/make_demo.py /tmp/grid-stress-demo
grid-protection-stress replay --plan /tmp/grid-stress-demo/plan.json --out /tmp/grid-stress-report
```

The demo uses 6.4 kHz data, 20 ms windows, and a 5 ms stride. The 100 A pickup,
20 ms deadline, 5 ms gap, and 1% noise scale are synthetic fixture values. The demo
includes healthy, external-fault, and required-trip episodes. Each scenario
contributes four training episodes and two evaluation episodes.

## Reproduce the PROTECT-90 relay profile

Download the waveform ZIP and scenario CSV from [PROTECT-90 v1.0.0 on
Zenodo](https://doi.org/10.5281/zenodo.21109169). Build and verify the 20 ms
GridWaveforms partition using the [framework recipe at
`f916e00`](https://github.com/julianoelhaf/protection-eval-framework/blob/f916e00cbc8899cf186b990a1c14680d7717ddb5/runs/README.md#reproduce-the-20-ms-mlp-cell-from-protect-90).
Run its `build` and `verify` commands. The framework MLP training command is
optional for this recipe. Use a compute node for the full release.

From a checkout of this repository, in an environment with the benchmark and
its pinned GridWaveforms extra installed, run the following. Choose a new
output directory for each run.

```bash
DATA=/absolute/path/to/PROTECT-90-downloads
WORK=/absolute/path/to/reference-20ms-work
OUT=/absolute/path/to/protect90-replay
RAW="$WORK/windows/PROTECT-90/X_hv_double_line_90kv_W0p020_S0p005_recorded_timestamps.raw"
python examples/stress_replay/prepare_protect90.py \
  --partition "$RAW" --scenarios "$DATA/hv_double_line_90kv_labels.csv" \
  --archive "$DATA/hv_double_line_90kv_preprocessed_data.zip" --out "$OUT/prepared"
grid-protection-stress replay --plan "$OUT/prepared/plan.json" --out "$OUT/report"
```

The preparation verifies the release ZIP, CSV, waveform, ordered reference labels,
and [saved framework fold assignments](../examples/stress_replay/protect90_episode_folds.csv).
Fold 1 is held out and folds 2–5 are used for fitting. The profile uses
`Bus_1_Line_01_02B` in current-first order. The release’s `line_1_2_b_on` flag
determines whether the relay is in service. An in-service fault on
`Line_1_2_b` requires a trip if it remains active through replay. An
in-service external fault requires restraint. Out-of-service episodes and
own-line faults that clear at or before the final decision are listed in
`eligibility.csv` with their original fold and exclusion reason.

The recipe retains 3,427 fitting and 878 evaluation episodes, including 216
sustained own-line faults in evaluation. It excludes 50 early-clearing
own-line faults from evaluation. The 20 ms deadline is a research criterion
measured from the first recorded sample at or after annotated inception. The
5 ms zero-filled measurement gap straddles that sample. Preparation reads the
original timestamps from each release recording to place the gap. Pickup and noise
reference scales are calibrated on clean fitting episodes and recorded in
`preparation.json`. The two algorithms receive identical inputs under each
condition. The report contains 7,024 episode comparisons and 16 summaries.

## EvEMTBench capacitor-energization pilot

Use the [EvEMTBench v0.1 release](https://doi.org/10.48742/fau.abpd-r521)
DoubleLine `adapt_grid` archive and its 50 ms global GridWaveforms windows.
Use the archive's `settings_clean.csv` and the DoubleLine train and validation
lists under `src/evemtbench/splits/v1.0/held_out/double_line/` in EvEMTBench
commit `4584e1ee99d14d228dc8b65ce3543004662cbdd2`. Set `RAW`, `ARCHIVE`,
`SETTINGS`, and `SPLITS` to those paths and choose a new output directory.

```bash
python examples/stress_replay/prepare_evemtbench_capacitor.py \
  --partition "$RAW" --archive "$ARCHIVE" --settings "$SETTINGS" \
  --train-split "$SPLITS/train.txt" --val-split "$SPLITS/val.txt" \
  --out "$OUT/prepared"
grid-protection-stress replay --plan "$OUT/prepared/plan.json" --out "$OUT/replay"
python examples/stress_replay/summarize_evemtbench_capacitor.py \
  --eligibility "$OUT/prepared/eligibility.csv" \
  --episodes "$OUT/replay/episodes.csv" --out "$OUT/pilot-summary.json"
```

The two software trip rules see the same three currents and three voltages
from `Bus_1_Line_1-2A`. Capacitor energization is a restraint case. Short
circuits on `Line_1-2A` provide positive controls with a 20 ms research
deadline. The preparation fits pickup on clean training episodes, and the
replay fits the learned detector on those same episodes. Validation episodes
are held out from fitting.

The scenario is capacitor energization and its expected behavior is restraint.
The measurement stress is a gap. It zeros 48 samples at 9.6 kHz, starting
24 samples before the first recorded sample at or after annotated inception.
The same episode is replayed clean and with the gap. The summary counts
false assertions in both conditions and lists episode IDs that changed
verdict. The own-line timing outcomes have their own denominator. These are
software assertions on simulated waveforms. The recipe uses only the pinned
train and validation episode payloads. The preparation pins the waveform and
its sidecars by SHA-256. If you rebuild or replace the partition, regenerate the
plan before replay.

To inspect the decisions behind a verdict, replay the same plan into a fresh
report directory with tracing enabled.

```bash
grid-protection-stress replay --plan "$OUT/prepared/plan.json" \
  --out "$OUT/replay-with-trace" --decision-trace
```

Filter `decisions.csv` by `sample_id`, `algorithm`, and `condition` to see the sequence
behind that row in `episodes.csv`. The two conditions share the same decision
schedule and detector settings.

## Bring a recording

Use a GridWaveforms global `X_*.raw` partition with its manifest, metadata, and
Parquet labels. The chosen relay must have three phase currents in A and three
phase voltages in V. Labels provide `sample_id`, consecutive zero-based
`window_idx`, and `window_start_time` in seconds. Use a fixed sliding schedule
for all plan episodes. Repeated samples in overlapping windows must agree.
Keep the waveform and its sidecars unchanged during replay. The runner checks
their checksums again before publishing the report.
If a historical sliding partition omits its sample rate, replay validates the
timestamps using the rate in the plan. A waveform symlink can point to shared
storage while its sidecars remain beside the link.

Use the generated plan as a template. It declares the relay, sample rate, stride,
inclusive observation bounds, deadline in samples, pickup in A RMS, and the
train/evaluation episode split. Views of a common source episode must stay in the
same split. For double-ended line views, the runner groups by `(graph_id, result_id)`.
`time_origin_s` is the timestamp at sample zero.
`onset_sample` is required for `required_trip` episodes. Healthy and
`external_fault` episodes should remain restrained. The gap start is on the
same sample clock as the observation. An episode can override the plan-wide
gap start with `gap_start_sample`. The six noise reference scales follow
current-first order, in A for the first three and V for the final three.
Each stress is created once per episode and shared by both algorithms.
A plan can select a subset with `conditions`, including `clean`. Plans without
that field use all four conditions.

The learned detector fits once on clean training windows. Windows from a
required-trip training episode become positive at the first decision at or after
onset. Evaluation and stress data are excluded from fitting. Each algorithm sees
only its current window. By default, replay stops at the first assertion for each
episode, algorithm, and condition. With `--decision-trace`, replay continues through
the observation end and uses the same first assertion for scoring. The sample-clock
latency uses the last available sample as the decision instant. It excludes
computation, communication, and breaker operating time.

## Read the report

- `manifest.json` stores the plan, partition digests, ordered channels, versions,
  and fitted algorithm parameters.
  The embedded plan and checksum describe the bytes read at replay startup.
- `episodes.csv` contains one row per episode, algorithm, and condition. It
  records the first trip, latency where meaningful, waveform fingerprint, and an
  explicit verdict and reason for each task.
- `summary.json` counts pass, fail, and not-applicable verdicts and lists episodes
  that passed clean but failed under each stress.
- `decisions.csv` is written when `--decision-trace` is set. Its schema has
  `sample_id`, `algorithm`, `condition`, `decision_sample`, and `asserted` (0 or 1).
  Within each episode, algorithm, and condition, `decision_sample` increases on
  the episode's sample clock. Using the embedded plan, recover the decision
  timestamp as `time_origin_s + decision_sample / sampling_frequency_hz`.
  The manifest records the trace schema version and SHA-256 checksum.

An eventual late trip can pass trip correctness while failing decision timing.
A missed or premature required trip fails both checks. A false trip fails trip
correctness on a restraint episode. Decision timing is not applicable on restraint
episodes. A completed report can contain failed checks. The command exits with an
error when the input or evaluation cannot be completed.

EUSIPCO and DPSP keep their published command, data contracts, and dependency locks.
