# Oracle Percipient

`answer_model: oracle` replaces MineLLM with answers read from the simulator. The Patroller still writes the questions and decides when to stop, and the Planner and Performer are unchanged. A run therefore shows how far the rest of the system gets with perfect perception. Compare it with MineLLM and with a GPT vision model on the same tasks, seeds, config and judging rule:

- oracle low: the gap is environment setup, exploration or judging, and no perception model will close it;
- oracle high, vision models low: the gap is perception.

No MineLLM server or GPU is needed.

```bash
python3 eval/run_batch.py --config configs/openrouter.yaml \
  --tasks MP5_agent/agent/tasks/creative --seeds configs/seeds_example.txt \
  --out /scratch/$USER/mp5_runs/oracle_active --answer-model oracle --answer-method active
```

`--answer-method caption` gives the G column of MP5 Table 3 (one full description per frame) instead of A (Patroller questions). `run_agent.py --answer_model oracle` does the same for one episode.

## What the oracle reports

Code: `MP5_agent/agent/utils/ground_truth.py`.

| Question about | Source |
|---|---|
| creatures | `rays.entity_name` / `entity_distance`, dropped when a solid block on the same ray is closer |
| blocks | `rays.block_name` / `block_distance`; `air` is a miss |
| a named thing ("is there a pig / tree / grass") | the two above; tree is `wood`, `log` or `leaves`; grass includes `grass block` |
| biome | `location_stats.biome_id`, vanilla Minecraft 1.11 ids (4 = forest and 1 = plains checked on real observations) |
| time of day | day when `sun_brightness >= 0.42` |
| weather | `is_raining` |
| brightness | sufficient when `light_level >= 13` |

The time and brightness thresholds are lfnav's calibration on `origin/master` (`configs/lfnav/default.yaml`, 2026-11-08).

In creative16 runs (`eval/run_creative16.py`) the oracle instead reads what the judge sees: hits on lfnav's image-aligned rays (a 3×3 bundle per 14-pixel patch of the 224×364 frame, 70° vertical field of view, up to 16 blocks, HUD left out).

On MP5's own lidar, a ray counts as in the frame when its yaw/pitch offset lands inside a pinhole camera with a 70° vertical field of view and the frame's aspect ratio (about 97° wide at 820×512). Set `percipient.oracle_fov_v_deg` to change it.

Questions are routed by keywords in the question and in the questioner's query type (`creature`, `block`, `biome`, `datetime`, `weather`, `bright`). A question that matches nothing, including the caption prompt, gets the full description.

## Ground truth in every run

Every `perception_call` event now has a `gt` field, for MineLLM and GPT vision runs as well. Each answer can be scored against the frame it was about, and each frame can be checked against the task conditions, for example with the paper's two failure rules, without re-running anything.

## Limits

- Block hits stop at `lidar_range`, 10 blocks in `configs/code_default.yaml`, so water 15 blocks away is visible in the image but not to the oracle. Raising `lidar_range` also changes the scripted mover, so keep it equal across compared arms.
- Entity hits are not cut at that range. A probe on real observations (forest and plains, seeds 10001 and 20002) reported pigs 19 to 38 blocks away, and each was visible in its frame. Beyond 10 blocks there is no block hit to test occlusion against, so a distant animal behind a hill can still be reported. Probe script, frames and answers: `/scratch/jl16678/mp5_runs/oracle_probe/` (HPC, not in Git).
- Rays are 5° apart, so small or distant entities can fall between them.
- The 70° field of view is lfnav's uncalibrated default. The in-frame test is exact only while the agent looks level.
- Biome ids other than 1, 2 and 4 come from the vanilla table and have not been checked against MineDojo. Desert (2) was confirmed on the 15 creative16 desert start frames (tasks 2-3, 3-3 and 4-3, 2026-12-21).
- The oracle does not set up the environment. The creative task files (for example `tasks/creative/3-4.json`) only describe the task, so night, rain or desert conditions must be configured per task (lfnav's task specs have them) before results can be compared with Table 3.

## Results

creative16-v3, 16 tasks × 5 seeds: [`result/creative16_oracle_llm/`](../result/creative16_oracle_llm/README.md).
