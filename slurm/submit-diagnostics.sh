#!/usr/bin/env bash
# Submit the framework diagnostics as short shards plus one merge job that waits for them.
# Usage: slurm/submit-diagnostics.sh PYTHON EUSIPCO_RUN DPSP_SUPPLEMENT OUT
# Shards: EUSIPCO per window length x two condition groups (10 jobs), DPSP x two groups (2 jobs).
# Run from the repository root; every job uses the 15-minute default of diagnostics.sbatch.
set -euo pipefail
python=$1 eusipco_run=$2 supplement=$3 out=$4
groups=("current_loss voltage_loss phase_ relay_ bus_" "decim_ gap_")
names=(channels temporal)
mkdir -p "$out/shards" "$out/logs"
ids=() shards=()
submit() {  # name, then extra arguments
  local name=$1; shift
  local id
  id=$(sbatch --parsable --job-name="gpr-diag-$name" --output="$out/logs/$name-%j.out" \
    slurm/diagnostics.sbatch "$python" "$eusipco_run" "$supplement" "$out/shards/$name" --shard "$@")
  ids+=("$id") shards+=("$out/shards/$name")
  echo "$name $id"
}
for g in 0 1; do
  read -r -a conditions <<< "${groups[$g]}"
  for w in 10 20 30 40 50; do
    submit "eusipco-${w}ms-${names[$g]}" --studies eusipco --windows "$w" --conditions "${conditions[@]}"
  done
  submit "dpsp-${names[$g]}" --studies dpsp --conditions "${conditions[@]}"
done
dependency=$(IFS=:; echo "afterok:${ids[*]}")
merge=$(sbatch --parsable --dependency="$dependency" --job-name=gpr-diag-merge \
  --output="$out/logs/merge-%j.out" \
  slurm/diagnostics.sbatch "$python" "$eusipco_run" "$supplement" "$out" --merge "${shards[@]}")
echo "merge $merge (after ${#ids[@]} shards)"
