#!/usr/bin/env bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=76G
#SBATCH --time=02:00:00
set -euo pipefail
exec "$1" dpsp prepare "$SLURM_ARRAY_TASK_ID" --run "$2" --data "$3"