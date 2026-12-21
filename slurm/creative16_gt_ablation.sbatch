#!/bin/bash
#SBATCH --job-name=mp5-c16-ablation
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/%u/mp5_runs/logs/%x-%j.out
#SBATCH --error=/scratch/%u/mp5_runs/logs/%x-%j.err

# MP5 creative16 start-up ablation in gt mode (MP5's Find, no LLM, no API): 16 tasks x 5 seeds.
# Account and partition are set on the sbatch command line (see slurm/creative16/LAUNCH.md).
#   STARTUP=lookaround|noturn|stock   WORKERS=6   GAP=90 (s between shard starts)   OUT=<run dir>
# Every shard runs eval/run_creative16.py --skip-done, so a restart only runs episodes without a JSON.
# A shard that exits with episodes left (Minecraft/Gradle launch failure) is restarted, at most
# MAX_RESTARTS times; finished episodes, deaths included, are never rerun.
set -uo pipefail
SCR=${SCR:-/scratch/$USER}
MP5=${MP5:-$SCR/cv_project_2026/MP5_plus-wt/hookup}
ENVSH=${ENVSH:-$SCR/mp5_env.sh}
SIF=${SIF:-$SCR/env/minedojo.sif}
STARTUP=${STARTUP:-lookaround}
WORKERS=${WORKERS:-6}
GAP=${GAP:-90}
MAX_RESTARTS=${MAX_RESTARTS:-3}
OUT=${OUT:-$SCR/mp5_runs/creative16/gt_$STARTUP}
export SCR MP5
export PATH=$SCR/env/bin:$PATH
unset SINGULARITY_BIND APPTAINER_BIND
mkdir -p "$SCR/mp5_runs/logs" "$OUT"

pending() {  # episodes of shard $1 without a JSON (same order as run_creative16.py: seeds, then tasks)
  local i=$1 k=0 n=0 s a b
  for s in 9 19 29 39 49; do for a in 1 2 3 4; do for b in 1 2 3 4; do
    if [ $((k % WORKERS)) -eq "$i" ] && [ ! -f "$OUT/$a-$b/$s.json" ]; then n=$((n + 1)); fi
    k=$((k + 1))
  done; done; done
  echo "$n"
}

declare -a PID RESTARTS
start_shard() {
  local i=$1
  (
    # One Gradle user home per worker on node-local tmp (lfnav/env/gradle_home.sh, removed on exit):
    # concurrent Minecraft launches on the shared $SCR/.gradle time out on its cache lock.
    export WORKER_ID=$i GRADLE_WORKER_COPIES=1
    # shellcheck disable=SC1091
    source "$MP5/lfnav/env/gradle_home.sh"
    singularity exec --bind /scratch --bind "$HOME" -B "$GRADLE_USER_HOME" "$SIF" bash -c '
      source "$1" && export GRADLE_USER_HOME="$2" && cd "$3" &&
      xvfb-run -a python eval/run_creative16.py --mode gt --startup "$4" --out "$5" --shard "$6" --skip-done
    ' _ "$ENVSH" "$GRADLE_USER_HOME" "$MP5" "$STARTUP" "$OUT" "$i/$WORKERS"
  ) >> "$OUT/worker_$i.log" 2>&1 &
  PID[$i]=$!
}

echo "$(date -u +%FT%T) job ${SLURM_JOB_ID:-?} on $(hostname): STARTUP=$STARTUP WORKERS=$WORKERS OUT=$OUT commit $(git -C "$MP5" rev-parse --short HEAD)"
for i in $(seq 0 $((WORKERS - 1))); do
  RESTARTS[$i]=0
  start_shard "$i"
  sleep "$GAP"
done
while :; do
  alive=0
  for i in $(seq 0 $((WORKERS - 1))); do
    if kill -0 "${PID[$i]}" 2>/dev/null; then alive=1; continue; fi
    left=$(pending "$i")
    if [ "$left" -gt 0 ] && [ "${RESTARTS[$i]}" -lt "$MAX_RESTARTS" ]; then
      RESTARTS[$i]=$((RESTARTS[$i] + 1))
      echo "$(date -u +%FT%T) shard $i exited with $left episodes left: restart ${RESTARTS[$i]}/$MAX_RESTARTS"
      start_shard "$i"
      alive=1
      sleep "$GAP"
    fi
  done
  [ "$alive" = 0 ] && break
  sleep 60
done
echo "$(date -u +%FT%T) done: $(ls "$OUT"/*/*.json 2>/dev/null | wc -l)/80 episodes in $OUT"
