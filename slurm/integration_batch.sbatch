#!/bin/bash
#SBATCH --job-name=mp5-int-batch
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --mem=80G
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/wz2999/logs/%x_%j.out
#SBATCH --error=/scratch/wz2999/logs/%x_%j.err

# Several episodes against one real MineLLM (A100), OpenRouter (configs/openrouter.yaml),
# max_steps 12000, one fresh MineDojo per episode, 3000 s (active) or 4500 s (caption) per
# episode, 10 min kept for summary and shutdown. Episodes come from TASK_LIST, one "<task.json> <seed>" per line.
# Summary: /scratch/wz2999/integration_test/summary_<jobid>.md (+ results.csv in the run dir)
#
# Submit from a host shell where OPENAI_API_KEY (OpenRouter key) is exported; the default
# --export=ALL passes it and TASK_LIST to the job. Unset the SBATCH_* vars from mp5_env.sh:
#   TASK_LIST=/scratch/wz2999/integration_test/lists/wooden_parser_5seeds.txt \
#     env -u SBATCH_ACCOUNT -u SBATCH_PARTITION sbatch -A <account> slurm/integration_batch.sbatch
# Rehearse first with slurm/integration_batch_rehearsal_cpu.sbatch (no GPU).

MP5_ROOT=${MP5_ROOT:-$HOME/MP5_plus}
export MINELLM_MODE=real
export MAX_STEPS=${MAX_STEPS:-12000}
exec bash "$MP5_ROOT/slurm/integration_batch.sh"
