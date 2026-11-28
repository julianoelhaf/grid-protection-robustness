#!/usr/bin/env bash
#SBATCH --cpus-per-task=10
#SBATCH --mem=76G
#SBATCH --time=08:00:00
set -euo pipefail
exec "$1" dpsp case --run "$2" "$SLURM_ARRAY_TASK_ID"