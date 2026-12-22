#!/usr/bin/env bash
# Post-hoc framework diagnostics from saved predictions; refits nothing.
# One short job per shard; see slurm/submit-diagnostics.sh for the split and the merge job.
# Usage: sbatch slurm/diagnostics.sbatch PYTHON EUSIPCO_RUN DPSP_SUPPLEMENT OUT [extra args...]
#SBATCH --job-name=gpr-diagnostics
#SBATCH --partition=work
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=slurm-diagnostics-%j.out
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
python=$1 eusipco_run=$2 supplement=$3 out=$4
shift 4
exec "$python" -I "$SLURM_SUBMIT_DIR/tools/framework_diagnostics.py" \
  --eusipco-run "$eusipco_run" --dpsp-supplement "$supplement" --out "$out" "$@"
