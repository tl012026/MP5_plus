#!/bin/bash
#SBATCH --job-name=planner-8b
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --partition=<partition>
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH -o <LOG_DIR>/planner_8b_%j.out
#SBATCH -e <LOG_DIR>/planner_8b_%j.err
set -eo pipefail
trap 'pkill -f "vllm serve" || true' EXIT
export HF_HOME='<HF_HOME>' TMPDIR='<TMPDIR>'
export VLM_BASE_URL=http://127.0.0.1:8000/v1 VLM_API_KEY=EMPTY
export VLM_MODEL=qwen3-vl-8b
nvidia-smi --query-gpu=name,memory.total --format=csv
source '<CONDA_SH>'
conda activate '<VLLM_ENV>'
vllm serve '<MODEL_PATH>' --served-model-name qwen3-vl-8b --host 127.0.0.1 --port 8000 --max-model-len 16384 --gpu-memory-utilization 0.8 --limit-mm-per-prompt '{"image": 2, "video": 0}' > '<LOG_DIR>/vllm_planner_8b.log' 2>&1 &
timeout 900 bash -c 'until curl -sf http://127.0.0.1:8000/health > /dev/null; do sleep 10; done'
curl -sf http://127.0.0.1:8000/v1/models
cd '<RUN_COPY>'
git log -n 1 --oneline
mkdir -p '<RUN_DIR>/probe_out'
'<THOR_PYTHON>' -u '<RUN_COPY>/thor_planner/construct/probe_planner.py' --frames '<FRAME_MUG>' '<FRAME_LAPTOP>' --categories mug laptop --out '<RUN_DIR>/probe_out' > '<RUN_DIR>/probe_raw.txt'
'<THOR_PYTHON>' -u - <<'PY'
import json
from pathlib import Path
src = json.loads(Path("<RUN_COPY>/thor_planner/construct/task_cells.json").read_text())
index = next(i for i, cell in enumerate(src["cells"]) if cell["room"] == "kitchen" and cell["level"] == 2)
cell = src["cells"][index]
doc = {"cell_index": index, "counts": [{"room": cell["room"], "level": cell["level"], "n": 1}], "cells": [cell], "total": 1}
Path("<RUN_DIR>/cell.json").write_text(json.dumps(doc) + "\n")
PY
cd '<RUN_COPY>/thor_planner'
'<THOR_PYTHON>' -u -m construct.run_batch_eval --cells '<RUN_DIR>/cell.json' --configs gt fixed gated_only gated_approach --out-dir '<RUN_DIR>' --model qwen3-vl-8b
