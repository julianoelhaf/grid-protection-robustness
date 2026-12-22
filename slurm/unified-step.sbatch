#!/usr/bin/env bash
# A short single-CPU unified-study step: init, summarize, verify, timings or smoke.
# Usage: sbatch slurm/unified-step.sbatch PYTHON COMMAND [args...]
#SBATCH --job-name=gpr-unified-step
#SBATCH --partition=work
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:15:00
set -euo pipefail
python=$1
shift
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$SLURM_SUBMIT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$python" -m grid_protection_robustness.unified.cli "$@"
