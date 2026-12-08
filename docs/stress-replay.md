# Causal protection stress replay

The runner applies a current-pickup rule and a learned detector to identical
recorded inputs. It reports trip correctness and decision timing for clean replay,
phase-L1 current dropout, a contiguous measurement gap, and seeded additive noise.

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
same sample clock as the observation. The six noise reference scales follow
current-first order, in A for the first three and V for the final three.
Each stress is created once per episode and shared by both algorithms.

The learned detector fits once on clean training windows. Windows from a
required-trip training episode become positive at the first decision at or after
onset. Evaluation and stress data are excluded from fitting. Each algorithm sees
only its current window. Once it issues a trip, the runner records that first
decision. The sample-clock latency uses the last available sample as the decision
instant. It excludes computation, communication, and breaker operating time.

## Read the report

- `manifest.json` stores the plan, partition digests, ordered channels, versions,
  and fitted algorithm parameters.
  The embedded plan and checksum describe the bytes read at replay startup.
- `episodes.csv` contains one row per episode, algorithm, and condition. It
  records the first trip, latency where meaningful, waveform fingerprint, and an
  explicit verdict and reason for each task.
- `summary.json` counts pass, fail, and not-applicable verdicts and lists episodes
  that passed clean but failed under each stress.

An eventual late trip can pass trip correctness while failing decision timing.
A missed or premature required trip fails both checks. A false trip fails trip
correctness on a restraint episode. Decision timing is not applicable on restraint
episodes. A completed report can contain failed checks. The command exits with an
error when the input or evaluation cannot be completed.

EUSIPCO and DPSP keep their published command, data contracts, and dependency locks.
