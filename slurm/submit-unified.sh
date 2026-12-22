#!/usr/bin/env bash
# Submit the pending fits of one unified-study stage.
#
# Usage: slurm/submit-unified.sh [options] PYTHON RUN STAGE MODEL [SHARD_SIZE]
#   STAGE       0, 1, 2 or smoke (key lists come from RUN/plan, written by `unified init`)
#   MODEL       rf, mlp or any
#   SHARD_SIZE  fits per array task (default 1; array mode only)
# Options:
#   --dry-run          print what would be submitted and change nothing
#   --summarize        add a summary job after the fits (afterok)
#   --match REGEX      only keys matching REGEX (grep -E), e.g. '^w(10|20)-decimation-(32|64)-'
#   --chain N          N jobs, each after the previous one (afterany), all sharing one queue;
#                      replaces the array.
#   --lanes K          K chains side by side on the same queue (default 1): at most K jobs run
#   --after JOBID      the first job of each lane waits for JOBID (afterany)
#   --workers P        fit processes per job (default 1; with --chain 2 for rf, 4 for mlp)
#   --threads T        threads per worker (default 8 for rf, 4 for mlp and any)
#   --mem M --time T   override memory and wall time; --stop-after MIN: start no fit after MIN
# The queue is ordered by expected cost, largest first (Stage 0 timings: task, model, window;
# decimation by k), so long fits start early and short ones fill the end of a job.
# Array defaults per job: rf 30 min (stop after 20), mlp 3:30 h, 64G. Chain defaults: 16-core
# jobs (rf 2x8, mlp 4x4), 120G, rf 2 h (stop after 75 min), mlp 8 h (stop after 270 min).
# Jobs run from a copy of src/, tools/ and slurm/ in RUN/code/<stamp>. Environment: THROTTLE
# (default 50) limits concurrent array tasks; RF_TIME and MLP_TIME override the wall time.
set -euo pipefail
dry=0 summarize=0 match='' chain=0 lanes=1 after='' workers='' threads='' mem='' wall='' stop_opt=''
while [[ ${1:-} == --* ]]; do
  case $1 in
    --dry-run) dry=1 ;;
    --summarize) summarize=1 ;;
    --match) match=$2; shift ;;
    --chain) chain=$2; shift ;;
    --after) after=$2; shift ;;
    --lanes) lanes=$2; shift ;;
    --workers) workers=$2; shift ;;
    --threads) threads=$2; shift ;;
    --mem) mem=$2; shift ;;
    --time) wall=$2; shift ;;
    --stop-after) stop_opt=$2; shift ;;
    *) echo "Unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
if (( $# < 4 )); then
  sed -n '2,24p' "$0" >&2
  exit 2
fi
python=$1 run=$2 stage=$3 model=$4 shard=${5:-1}
here=$(cd "$(dirname "$0")" && pwd)
plan="$run/plan/stage-$stage.txt"
[[ -f $plan ]] || { echo "Missing $plan; run 'unified init' first" >&2; exit 1; }
[[ $model == rf || $model == mlp || $model == any ]] || { echo "MODEL must be rf, mlp or any" >&2; exit 2; }
if (( chain > 0 )); then  # production chains: 16-core jobs (fit in node gaps, backfill)
  [[ $model == rf ]] && workers=${workers:-2} || workers=${workers:-4}
fi
workers=${workers:-1}
for value in "$shard" "$workers" "$chain" "$lanes"; do
  [[ $value =~ ^[0-9]+$ ]] || { echo "SHARD_SIZE, --workers, --chain and --lanes must be integers" >&2; exit 2; }
done
(( shard > 0 && workers > 0 && lanes > 0 )) || { echo "SHARD_SIZE, --workers and --lanes must be positive" >&2; exit 2; }

pending=()
while IFS=$'\t' read -r key fit_model; do
  [[ $model == any || $fit_model == "$model" ]] || continue
  [[ -z $match ]] || grep -qE -- "$match" <<< "$key" || continue
  [[ -f "$run/results/$key/receipt.json" ]] || pending+=("$key")
done < "$plan"
count=${#pending[@]}
if (( count == 0 )); then
  echo "Stage $stage, $model: nothing pending"
  exit 0
fi
# Expected seconds per fit, largest first (sort is stable for equal costs).
mapfile -t pending < <(printf '%s\n' "${pending[@]}" | awk -F- '
  BEGIN { b["fd rf"]=1300; b["fc rf"]=1600; b["fli rf"]=130; b["fl rf"]=240
          b["fd mlp"]=830; b["fc mlp"]=850; b["fli mlp"]=800; b["fl mlp"]=3000 }
  NF < 5 { printf "0\t%s\n", $0; next }
  { w = substr($1, 2) + 0; task = $(NF-3); m = $(NF-2); k = 1
    if ($2 == "decimation") k = (m == "rf") ? sqrt($3) : $3
    printf "%.3f\t%s\n", b[task " " m] * (0.3 + 0.7 * w / 50) / k, $0 }' |
  sort -t$'\t' -k1,1gr -s | cut -f2)

if (( chain > 0 )) && [[ $model == rf ]]; then
  threads=${threads:-8} wall=${wall:-${RF_TIME:-02:00:00}} stop=${stop_opt:-75}
elif (( chain > 0 )); then
  threads=${threads:-4} wall=${wall:-${MLP_TIME:-08:00:00}} stop=${stop_opt:-270}
elif [[ $model == rf ]]; then
  threads=${threads:-8} wall=${wall:-${RF_TIME:-00:30:00}} stop=${stop_opt:-20}
else
  threads=${threads:-4} wall=${wall:-${MLP_TIME:-03:30:00}} stop=${stop_opt}
fi
# 16 cores x 7.75 GB is Woody's most for 16 cores; arrays keep 64G.
if (( chain > 0 )); then mem=${mem:-120G}; else mem=${mem:-64G}; fi
cpus=$(( workers * threads ))
stamp=$(date +%Y%m%d-%H%M%S)
queue="$run/queues/stage-$stage-$model-$stamp.txt"
log="$run/logs"
common=(--parsable --time="$wall" --cpus-per-task="$cpus" --mem="$mem"
        --export=ALL,WORKERS="$workers",THREADS="$threads" --job-name="gpr-u$stage-$model")
if (( chain > 0 )); then
  shard=$count
  echo "Stage $stage, $model: $count pending fits in $lanes lane(s) of $chain chained jobs, $workers workers x $threads threads"
  common+=(--output="$log/%x-%j.out")
else
  tasks=$(( (count + shard - 1) / shard ))
  echo "Stage $stage, $model: $count pending fits in $tasks array tasks of $shard"
  common+=(--array="0-$((tasks - 1))%${THROTTLE:-50}" --output="$log/%x-%A_%a.out")
fi
args=("$here/unified-fit.sbatch" "$python" "$run" "$queue" "$shard" $stop)
jobs_total=$(( chain > 0 ? chain : 1 ))
if (( dry )); then
  echo "queue: $queue (first: ${pending[0]}, last: ${pending[$((count - 1))]})"
  for (( l = 0; l < (chain > 0 ? lanes : 1); l++ )); do
    for (( j = 0; j < jobs_total; j++ )); do
      dep=$after; (( j > 0 )) && dep='<previous>'
      echo "lane $((l + 1)): sbatch ${common[*]} ${dep:+--dependency=afterany:$dep }${args[*]}"
    done
  done
  (( summarize )) && echo "sbatch --dependency=afterok:<fit job> $here/unified-step.sbatch $python summarize --run $run --stage $stage"
  exit 0
fi
mkdir -p "$run/queues" "$log"
printf '%s\n' "${pending[@]}" > "$queue"
# Jobs run from a frozen copy of the code, so later edits in the checkout cannot reach jobs
# that start later (Slurm's working directory supplies PYTHONPATH=<copy>/src).
code="$run/code/$stamp"
mkdir -p "$code"
cp -a "$here/../src" "$here/../tools" "$here/../slurm" "$code/"
find "$code" -name __pycache__ -prune -exec rm -rf {} +
echo "Code snapshot: $code"
cd "$code"
args[0]="$code/slurm/unified-fit.sbatch"
lane_last=()
for (( l = 0; l < (chain > 0 ? lanes : 1); l++ )); do
  job=$after
  for (( j = 0; j < jobs_total; j++ )); do
    job=$(sbatch "${common[@]}" ${job:+--dependency=afterany:$job} "${args[@]}")
    echo "Submitted fits: $job (lane $((l + 1)), $((j + 1))/$jobs_total)"
  done
  lane_last+=("$job")
done
job=$(IFS=:; echo "${lane_last[*]}")
if (( summarize )); then
  sbatch --dependency="afterok:$job" --output="$log/%x-%j.out" \
    slurm/unified-step.sbatch "$python" summarize --run "$run" --stage "$stage"
fi
