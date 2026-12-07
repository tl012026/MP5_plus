#!/bin/bash
# Submit one slurm/integration_batch.sbatch job per task list (small Table 3 run, or a rerun)
# and record the job ids.
#
#   bash slurm/submit_table3.sh JOBS_FILE LIST [LIST ...]
#   e.g. bash slurm/submit_table3.sh /scratch/wz2999/integration_test/lists/table3_small/jobs.tsv \
#            /scratch/wz2999/integration_test/lists/table3_small/{A,G}_*.txt
#
# Run it from a shell where OPENAI_API_KEY is exported (it is checked, never printed); sbatch's
# default --export=ALL passes it to the jobs. Each list must hold one method only:
#   method=active  -> QA checkpoint (MINELLM_DELTA unset), EPISODE_TIMEOUT_ACTIVE, TIME_A
#   method=caption -> caption checkpoint (MINELLM_DELTA), EPISODE_TIMEOUT_CAPTION, TIME_G
# Every job: MAX_STEPS (default 4000). JOBS_FILE gets one line per job, appended:
#   job_id  method  list  submitted  commit
# A list already in JOBS_FILE is skipped, so running the command twice does not submit twice.
# Overrides: ACCOUNT, MAX_STEPS, EPISODE_TIMEOUT_ACTIVE (1500), EPISODE_TIMEOUT_CAPTION (2400),
# TIME_A (01:05:00), TIME_G (04:30:00), END_RESERVE (300), DRY_RUN=1 (print, do not submit).
set -uo pipefail
MP5_ROOT=${MP5_ROOT:-$HOME/MP5_plus}
ACCOUNT=${ACCOUNT:-csci_ga_2271-2026fa}
export MAX_STEPS=${MAX_STEPS:-4000}
export EPISODE_TIMEOUT_ACTIVE=${EPISODE_TIMEOUT_ACTIVE:-1500}
export EPISODE_TIMEOUT_CAPTION=${EPISODE_TIMEOUT_CAPTION:-2400}
export END_RESERVE=${END_RESERVE:-300}
TIME_A=${TIME_A:-01:05:00}
TIME_G=${TIME_G:-04:30:00}
CAPTION_DELTA=/scratch/wz2999/models/minellm/Mine_52k_caption_Vicuna_13b_v1.5_epoch_3_mlp2x_gelu/pytorch_model.pt
DRY_RUN=${DRY_RUN:-0}

[ $# -ge 2 ] || { sed -n '2,20p' "$0"; exit 2; }
JOBS_FILE=$1; shift
if [ "$DRY_RUN" != 1 ]; then
    [ -n "${OPENAI_API_KEY:-}" ] || { echo "OPENAI_API_KEY is not exported in this shell (value not shown)." >&2; exit 1; }
fi
[ -r "$CAPTION_DELTA" ] || { echo "missing $CAPTION_DELTA" >&2; exit 1; }
commit=$(git -C "$MP5_ROOT" rev-parse --short HEAD)
[ -n "$(git -C "$MP5_ROOT" status --porcelain --untracked-files=no)" ] && echo "WARNING: tracked files in $MP5_ROOT are modified; jobs run the working tree, not $commit." >&2
mkdir -p "$(dirname "$JOBS_FILE")"
[ -f "$JOBS_FILE" ] || printf 'job_id\tmethod\tlist\tsubmitted\tcommit\n' > "$JOBS_FILE"

n=0
for list in "$@"; do
    list=$(readlink -f "$list")
    if cut -f3 "$JOBS_FILE" | grep -qxF "$list"; then echo "skip (already in $JOBS_FILE): $list"; continue; fi
    methods=$(grep -v '^#' "$list" | grep -o 'method=[a-z]*' | sort -u | cut -d= -f2)
    case "$methods" in
        active)  delta=""; t=$TIME_A ;;
        caption) delta=$CAPTION_DELTA; t=$TIME_G ;;
        *) echo "skip (needs exactly one method, found: $(echo $methods)): $list" >&2; continue ;;
    esac
    name="mp5-t3-$(basename "$list" .txt)"
    cmd=(env -u SBATCH_ACCOUNT -u SBATCH_PARTITION TASK_LIST="$list" MINELLM_DELTA="$delta"
         sbatch --parsable -A "$ACCOUNT" --time="$t" --job-name="$name" "$MP5_ROOT/slurm/integration_batch.sbatch")
    if [ "$DRY_RUN" = 1 ]; then echo "DRY_RUN: ${cmd[*]}"; continue; fi
    id=$("${cmd[@]}") || { echo "sbatch failed for $list" >&2; continue; }
    id=${id%%;*}
    printf '%s\t%s\t%s\t%s\t%s\n' "$id" "$methods" "$list" "$(date '+%F %T')" "$commit" >> "$JOBS_FILE"
    echo "$id  $methods  $list"
    n=$((n + 1))
done
echo "submitted $n jobs; ids in $JOBS_FILE"
