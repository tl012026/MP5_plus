#!/bin/bash
#SBATCH --job-name=planner-8b
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --partition=<partition>
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH -o <LOG_DIR>/planner_8b_%j.out
#SBATCH -e <LOG_DIR>/planner_8b_%j.err
set -eo pipefail
set -a
source ~/.openrouter_env
set +a
export VLM_MODEL=qwen/qwen3-vl-8b-instruct
export LD_LIBRARY_PATH='<THOR_LIB>'
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd '<RUN_COPY>'
git log -n 1 --oneline
mkdir -p '<RUN_DIR>/probe_out'
'<THOR_PYTHON>' -u '<RUN_COPY>/thor_planner/construct/probe_planner.py' --frames '<FRAME_MUG>' '<FRAME_LAPTOP>' --categories mug laptop --out '<RUN_DIR>/probe_out' > '<RUN_DIR>/probe_raw.txt'
cd '<RUN_COPY>/thor_planner/construct'
'<THOR_PYTHON>' -u - <<'PY'
import json
import sys
from pathlib import Path

import planner

root = Path("<RUN_DIR>")
episodes = Path("<EPISODES>")
frames = []
for path in sorted((root / "probe_out").glob("localize_*.json")):
    row = json.loads(path.read_text())
    frame = Path(row["frame"])
    episode_id = frame.parent.name
    rel = "frames/" + episode_id + "/" + frame.name
    gt_pixels = None
    with episodes.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            episode = json.loads(line)
            if episode.get("id") != episode_id:
                continue
            for step in episode.get("steps") or []:
                if step.get("frame") == rel:
                    gt_pixels = (step.get("roles") or {}).get("target", {}).get("px")
            break
    if not gt_pixels:
        sys.exit("bbox convention unset")
    frames.append({
        "objects": row["objects"],
        "width": row["width"],
        "height": row["height"],
        "gt_pixels": gt_pixels,
    })
scale = planner.convention_from_frames(frames)
if scale not in ("pixels", "norm1000"):
    sys.exit("bbox convention unset")
(root / "bbox_convention.json").write_text(json.dumps({"scale": scale}) + "\n")
print("bbox_convention", scale, flush=True)
PY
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
'<THOR_PYTHON>' -u -m construct.run_batch_eval --cells '<RUN_DIR>/cell.json' --configs gt fixed gated_only gated_approach gated_planner --bbox-convention '<RUN_DIR>/bbox_convention.json' --out-dir '<RUN_DIR>' --model qwen/qwen3-vl-8b-instruct
