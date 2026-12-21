#!/bin/bash
# MP5 on creative16-v3 scenes. bash run.sh <mode: gt|never|llm> <out> <workers> [run_creative16.py args...]
# SHARD_IDS="0 1" runs only those shards of <workers> (start the rest later with the same <workers>).
# llm mode needs ~/.mp5_openai.env (OPENAI_API_KEY=<OpenRouter key>).
set -uo pipefail
SCR=/scratch/jl16678
REPO=${REPO:-$SCR/cv_project_2026/MP5_plus-wt/hookup}
MODE=$1; OUT=$2; WORKERS=$3; shift 3
mkdir -p "$OUT"
export PATH=$SCR/env/bin:$PATH
unset SINGULARITY_BIND APPTAINER_BIND
for i in ${SHARD_IDS:-$(seq 0 $((WORKERS-1)))}; do
  singularity exec --bind /scratch --bind "$HOME" "$SCR/env/minedojo.sif" bash -c '
    source "$1" || exit 90
    if [ "$3" = llm ]; then source "$HOME/.mp5_openai.env" || exit 91; fi
    shift 1; repo=$1; mode=$2; out=$3; shard=$4; shift 4
    xvfb-run -a python "$repo/eval/run_creative16.py" --mode "$mode" --out "$out" --shard "$shard" --skip-done "$@"
  ' _ "$SCR/mp5_env.sh" "$REPO" "$MODE" "$OUT" "$i/$WORKERS" "$@" > "$OUT/worker_$i.log" 2>&1 &
  sleep 20
done
wait
echo "done: $OUT"
