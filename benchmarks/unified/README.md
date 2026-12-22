# Unified robustness study (in development)

Both published studies use the same PROTECT-90 episodes, folds, windows, labels and restrictions. They still differ in model, task, window length, sampling rates, gap lengths, seeds and scoring. As a result, a task difference in Chapter 9 cannot be separated from a model difference.

This study runs **both models on all four tasks** with one protocol:

- **Models:** random forest and MLP.
- **Tasks:** detection, faulted-line identification, fault classification and localization.
- **Windows and restrictions:** every window length, the union of both studies' restrictions.
- **Seeds:** five.

The two published studies stay frozen. Their drivers, protocol files and evidence are unchanged.

No results are published yet. The code, tests and Slurm scripts are in place. The smoke test and the Stage 0 timing pilot have run on Woody; no later stage has been summarized.

See [protocol.md](protocol.md) for the exact definitions.

## Stages

| Stage | Content | Fits |
| --- | --- | ---: |
| `0` | Timing pilot: complete inputs, 10 and 50 ms, fold 1, seed 42, 4 tasks x 2 models | 16 |
| `1` | Seed 42, full grid: 140 window x restriction cells x 4 tasks x 2 models x 5 folds | 5,600 |
| `2` | Seeds 43–46 at 50 ms on 14 headline restrictions | 2,240 |
| `smoke` | EUSIPCO smoke caches (8 episodes, folds 2–4), 20 ms, 5 restrictions, small models; folds without test or training episodes are skipped | 200 planned, 120 on these caches |

Stage 0 fits are part of Stage 1. Every fit has a key built from its content, for example `w50-gap_ms-20-fd-rf-s42-f3`. A fit that already has a receipt is never repeated.

## Run on Woody

The study reads the verified EUSIPCO v2 window caches (`cache/<ms>/`) and never writes into them. Python runs only on compute nodes.

```bash
PY=/path/to/venv/bin/python
CACHES=/path/to/eusipco-v2-run/cache
RUN=/path/to/unified-runs/stage1
```

**1. Smoke test** on the pinned 20-episode caches (one short job):

```bash
sbatch slurm/unified-step.sbatch "$PY" smoke --run "$RUN-smoke" --caches "${CACHES%/cache}/smoke-cache"
```

**2. Bind the run** to the full caches. This checks folds, row maps and channel names.

```bash
sbatch slurm/unified-step.sbatch "$PY" init --run "$RUN" --caches "$CACHES"
```

**3. Submit a stage, one model at a time.** Preview with `--dry-run` first.

```bash
slurm/submit-unified.sh --dry-run "$PY" "$RUN" 0 rf
slurm/submit-unified.sh "$PY" "$RUN" 0 rf
slurm/submit-unified.sh "$PY" "$RUN" 0 mlp
```

- **Random forest** shards are 30-minute array tasks. A task starts no new fit after 20 minutes.
- **MLP** fits run one per task, with a 3.5-hour limit. One scikit-learn MLP fold took 2.3–2.7 h in the DPSP rerun.
- **Shard size:** after Stage 0, write `timings.csv` with `unified-step.sbatch "$PY" timings --run "$RUN"`, then set the random-forest shard size from the measured times.
- **Throttle:** `THROTTLE` limits concurrent array tasks. The default is 50.
- **Resubmitting** the same command submits only the fits without a receipt.

**4. Summarize and verify** a complete stage:

```bash
sbatch slurm/unified-step.sbatch "$PY" summarize --run "$RUN" --stage 1
sbatch slurm/unified-step.sbatch "$PY" verify --run "$RUN" --stage 1
```

`summary/stage-<s>/` holds:

| File | Contents |
| --- | --- |
| `fold_scores.csv` | Every metric per fit and stratum. |
| `seed_summary.csv` | Fold mean and SD per seed. |
| `summary.csv` | Across seeds, both spreads and the change against complete inputs. |
| `cross_task_50ms.csv` | All four tasks x both models at 50 ms. |
| `cross_task_window_mean.csv` | Averaged over the five windows, for restrictions defined at all five. |
| `timings.csv` | Fit times and memory. |

`verify` recomputes every score from the saved predictions. It checks that the five folds partition each task's rows.

**5. Diagnostics** (strata, confusions, relay by faulted line) read the same predictions:

```bash
sbatch slurm/diagnostics.sbatch ...   # or directly:
python tools/framework_diagnostics.py --studies unified --unified-run "$RUN" \
  --labels /path/to/hv_double_line_90kv_labels.csv --out "$RUN/diagnostics"
```

`checks.json` compares the unified fits with both published studies:

- **Random forest, detection and line ID:** against `all_fold_scores.csv`. The difference should be 0.
- **MLP, classification and localization at 50 ms:** against the DPSP reference scores. The difference is reported as is.

## Reproduction anchors

**Random forest, detection and line ID.** These cells are the published EUSIPCO v2 cases. The unified run uses:

- the same caches, rows, folds and float32 inputs;
- the same scaler and estimator, with the same seed;
- the same package versions (numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1).

The fold scores should therefore be identical.

**MLP, classification and localization at 50 ms.** These cells repeat the DPSP rerun. They will match only approximately, for three reasons:

- the rows are in another order;
- the inputs are float32;
- the DPSP environment used numpy 2.5.4 and pandas 3.0.6.

Report the difference rather than tune it away.
