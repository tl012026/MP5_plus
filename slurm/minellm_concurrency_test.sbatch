#!/bin/bash
#SBATCH --job-name=mp5-minellm-concurrency
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --mem=80G
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/wz2999/logs/%x_%j.out
#SBATCH --error=/scratch/wz2999/logs/%x_%j.err

# Can one MineLLM server answer 2-3 simultaneous requests correctly, and how fast?
# For each delta in DELTAS (default: the QA checkpoint, then the caption checkpoint) start
# the real server, run tools/minellm_concurrency_test.py at levels 1,2,3 on IMAGE_DIR,
# sample nvidia-smi every 5 s, stop the server. No MineDojo, no OpenRouter, no API key.
# Report: /scratch/wz2999/integration_test/concurrency_<jobid>/report_<delta>.md (+ gpu_<delta>.csv)
#
#   env -u SBATCH_ACCOUNT -u SBATCH_PARTITION sbatch -A <account> slurm/minellm_concurrency_test.sbatch
# Each server load takes ~6-7 min; the whole job ~35 min.
set -uo pipefail
MP5_ROOT=${MP5_ROOT:-$HOME/MP5_plus}
IMAGE_DIR=${IMAGE_DIR:-/scratch/wz2999/minellm_test/images}
ROUNDS=${ROUNDS:-6}
CAPTION_DELTA=/scratch/wz2999/models/minellm/Mine_52k_caption_Vicuna_13b_v1.5_epoch_3_mlp2x_gelu/pytorch_model.pt
DELTAS=${DELTAS:-"qa caption"}
OUT=/scratch/wz2999/integration_test/concurrency_${SLURM_JOB_ID:-local}
mkdir -p "$OUT"
export MINELLM_LOG_DIR=$OUT
# shellcheck source=slurm/minellm_server.sh
source "$MP5_ROOT/slurm/minellm_server.sh"
trap 'minellm_stop 2>/dev/null; kill ${SMI_PID:-} 2>/dev/null' EXIT

for d in $DELTAS; do
    case "$d" in qa) export MINELLM_DELTA="" ;; caption) export MINELLM_DELTA=$CAPTION_DELTA ;; *) echo "unknown delta $d" >&2; exit 1 ;; esac
    MINELLM_PID=""
    minellm_start && minellm_wait_ready || { echo "MineLLM ($d) did not start" >&2; exit 1; }
    echo "[$(date '+%F %T')] $d ready after ${MINELLM_READY_SECONDS}s"
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 5 > "$OUT/gpu_$d.csv" &
    SMI_PID=$!
    python3 -I "$MP5_ROOT/tools/minellm_concurrency_test.py" "$IMAGE_DIR" --url "$MINELLM_URL" \
        --levels 1,2,3 --rounds "$ROUNDS" --out "$OUT/report_$d.md" > "$OUT/test_$d.log" 2>&1
    echo "[$(date '+%F %T')] $d test rc=$?"
    kill "$SMI_PID" 2>/dev/null; SMI_PID=""
    grep -c "Traceback\|Error" "$MINELLM_LOG" | sed "s/^/server log error lines ($d): /"
    minellm_stop
done
echo "reports in $OUT"
