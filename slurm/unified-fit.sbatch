#!/usr/bin/env bash
# Unified-study fits from a queue file, submitted by slurm/submit-unified.sh.
# Usage: sbatch [--array=0-N] slurm/unified-fit.sbatch PYTHON RUN QUEUE SHARD_SIZE [STOP_AFTER_MIN]
#   Array task i (0 outside an array) handles queue lines [i * SHARD_SIZE, (i + 1) * SHARD_SIZE).
#   WORKERS=P (default 1) runs P fit processes on that shard at once. Each fit is claimed with
#   a lock, so the workers, and jobs sharing the queue, never repeat a fit.
#   THREADS=T (default CPUs / WORKERS) sets BLAS/OpenMP threads and random-forest n_jobs per
#   worker, independent of any CPU count Slurm adds for memory.
#   Each worker logs to RUN/logs/fit-<job>-<index>-w<worker>.log.
#SBATCH --job-name=gpr-unified
#SBATCH --partition=work
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --constraint=icx
set -euo pipefail
python=$1 run=$2 queue=$3 shard=$4 stop=${5:-}
cpus=${SLURM_CPUS_PER_TASK:-1}
workers=${WORKERS:-1}
threads=${THREADS:-$(( cpus / workers > 0 ? cpus / workers : 1 ))}
index=${SLURM_ARRAY_TASK_ID:-0}
export OPENBLAS_NUM_THREADS=$threads OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads
export PYTHONUNBUFFERED=1 PYTHONPATH="$SLURM_SUBMIT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
echo "workers=$workers threads=$threads cpus=$cpus index=$index queue=$queue"
mkdir -p "$run/logs"
logs=() pids=()
for (( w = 0; w < workers; w++ )); do
  log="$run/logs/fit-${SLURM_JOB_ID:-local}-$index-w$w.log"
  "$python" -m grid_protection_robustness.unified.cli fit --run "$run" --queue "$queue" \
    --index "$index" --shard-size "$shard" --jobs "$threads" \
    ${stop:+--stop-after-min "$stop"} > "$log" 2>&1 &
  pids+=("$!") logs+=("$log")
  sleep 2  # stagger the first claims
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
for log in "${logs[@]}"; do echo "== $log"; tail -n 3 "$log"; done
exit "$status"
