#!/bin/bash
#SBATCH --job-name=mp5-int-batch-rehearsal
#SBATCH --partition=n2c48m24
#SBATCH --mem=22G
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/wz2999/logs/%x_%j.out
#SBATCH --error=/scratch/wz2999/logs/%x_%j.err

# CPU rehearsal of slurm/integration_batch.sbatch: same multi-episode flow, but MineLLM is
# tools/fake_minellm_server.py (same /image interface, fixed answer, no GPU) and
# max_steps is 300, so each episode ends quickly. It checks list parsing, one server for
# several episodes, a fresh MineDojo per episode, per-episode outputs and the summary/CSV.
# n2c48m24 nodes have 24 CPUs and 23500 MB and are exclusive, so --mem stays at 22G.
#
# Submit from a host shell where OPENAI_API_KEY (OpenRouter key) is exported:
#   TASK_LIST=/scratch/wz2999/integration_test/lists/rehearsal_wooden_2.txt \
#     env -u SBATCH_ACCOUNT -u SBATCH_PARTITION sbatch -A <account> slurm/integration_batch_rehearsal_cpu.sbatch

MP5_ROOT=${MP5_ROOT:-$HOME/MP5_plus}
export MINELLM_MODE=fake
export MAX_STEPS=${MAX_STEPS:-300}
exec bash "$MP5_ROOT/slurm/integration_batch.sh"
