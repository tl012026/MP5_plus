# MP5 with an oracle Percipient on creative16-v3 (Track A)

This run measures how far MP5 gets when perception is perfect. The Planner and Patroller are the real LLM loop. MineLLM is replaced by answers read from the simulator (see [`docs/oracle_percipient.md`](../../docs/oracle_percipient.md)). Failures left in this run come from exploration, from when MP5 chooses to look, or from the environment. They do not come from perception errors.

All 80 episodes finished (16 tasks × 5 seeds). No episode failed because of the API or the infrastructure, so nothing was rerun.

## Setup

| | |
|---|---|
| Tasks | The 16 creative find-tasks 1-1 … 4-4 of [creative16-v3](../../benchmark/creative16/README.md). Specs are in `lfnav/tasks/specs/`. |
| Scene | `lfnav.env.scene.make_scene_env` with `configs/lfnav/main.yaml`. Biome, time and weather are set per task. Animals walk. The difficulty is `/difficulty peaceful`. |
| Difficulty | `easy`: target mobs are summoned 4–8 blocks away at any yaw. There are no distractors and no minimum distance for block targets. |
| Seeds | 9, 19, 29, 39, 49 (`configs/lfnav/eval_seeds_baseline.txt`) |
| Step limit | 3,000 env steps |
| Agent | MP5 `llm` mode of `eval/run_creative16.py`. The Planner, Patroller and Percipient question writer all use `openai/gpt-4.1-mini` via OpenRouter at temperature 0 (`configs/openrouter.yaml`). |
| Percipient | `answer_model: oracle`, `answer_method: active`. The Patroller writes the questions and the oracle answers them from the image-aligned rays, biome id, sun brightness, rain flag and light level. |
| Judge | `lfnav.gt.judge` runs on **every step**, not only on the frames MP5 looked at. SR-a means the target and every `near` object are in view and biome, time, weather and brightness match. SR-b means SR-a holds and the target is ≤ 3 blocks away on an aligned ray. |
| Code | Branch `feat/mp5-creative16-hookup` at `74d3a0a` |
| Launch | `run.sh llm <out> 4 --answer-model oracle`: 4 Singularity workers, each running `eval/run_creative16.py --mode llm --shard i/4 --skip-done`. Episodes record `policy: mp5-oracle-active`. |
| Runs | 54 episodes ran on 2026-12-10. The Slurm job ended before the rest finished. The other 26 ran from 2026-12-18 to 2026-12-19 with `--skip-done` on the same commit. Two episodes cut off mid-run were discarded and rerun from the start. The sum of episode wall time is about 14.6 h. |

### Episode categories

| | Meaning |
|---|---|
| **A** | Stopped on a frame that meets SR-a |
| **B** | Stopped on a frame that does not meet SR-a (false stop) |
| **C** | Some frame met SR-a, but MP5 did not stop (missed) |
| **D** | No frame met SR-a within 3,000 steps (timeout) |
| **E** | The agent died. The cause comes from the Minecraft log. |

There are two success rates:
- **Target found** = A / all. A death counts as a failure.
- **Paper rule** = (A + D) / all. This is MP5 Sec. 4.1.3: an episode fails only on a false stop or a missed stop, so a timeout that never saw the target still counts as a success. Deaths count as failures here too.

`eval/creative16_report.py` defines paper success with A′ (first met step = stop step). That gives 0 when every step is judged, and it also leaves deaths out of the denominator. Do not use its `paper_success` for this run. The numbers below were computed from the episode JSONs.

## Results

### Per level (n = 20 each)

| Level | A | B | C | D | E | **Target found** | **Paper rule** | SR-b |
|---|---|---|---|---|---|---|---|---|
| 1 Easy | 14 | 0 | 0 | 6 | 0 | **14/20 (70%)** | 20/20 (100%) | 8/20 |
| 2 Mid | 5 | 0 | 2 | 11 | 2 | **5/20 (25%)** | 16/20 (80%) | 3/20 |
| 3 Hard | 11 | 0 | 1 | 7 | 1 | **11/20 (55%)** | 18/20 (90%) | 5/20 |
| 4 Complex | 7 | 0 | 2 | 9 | 2 | **7/20 (35%)** | 16/20 (80%) | 4/20 |
| **All** | 37 | 0 | 5 | 33 | 5 | **37/80 (46%)** | **70/80 (88%)** | 20/80 |

### Per task (seeds 9 / 19 / 29 / 39 / 49; `*` = SR-b)

| Task | Target | 9 | 19 | 29 | 39 | 49 | A/5 |
|---|---|---|---|---|---|---|---|
| 1-1 | tree | A* | A* | A | A | A* | 5 |
| 1-2 | grass | A* | A* | A* | A* | A* | 5 |
| 1-3 | cow | A | D | D | A | A | 3 |
| 1-4 | pig | D | A | D | D | D | 1 |
| 2-1 | tree, forest | A* | A* | A | A | A* | 5 |
| 2-2 | grass, near pig | D | C | D | D | D | 0 |
| 2-3 | cow, desert | D | D | E | E | D | 0 |
| 2-4 | pig, night | D | C | D | D | D | 0 |
| 3-1 | tree, forest, night | A* | A* | A | A | A* | 5 |
| 3-2 | grass, near pig, plains | A* | C | D | D | A* | 2 |
| 3-3 | cow, desert, day | A | D | E | A | D | 2 |
| 3-4 | pig, night, rain | D | A | D | D | A | 2 |
| 4-1 | tree, forest, night, clear | A* | A* | A | A | A* | 5 |
| 4-2 | grass, near pig, plains, day | A* | C | D | D | D | 1 |
| 4-3 | cow, near water, desert, day, clear | D | D | E | E | D | 0 |
| 4-4 | pig, near grass, plains, day, clear, bright | D | C | A | D | D | 1 |

Per-episode data: [`episodes.csv`](episodes.csv) and [`episodes/<task>/<seed>.json`](episodes/). Each JSON holds the per-step judge timeline, the start-frame state and MP5's LLM call counts. Frames, MP5 event logs and Minecraft logs total 282 MB and stay on the HPC at `/scratch/jl16678/mp5_runs/creative16/oracle_llm/`.

## Findings

1. **With perfect perception, MP5 never stops falsely (B = 0).** Every stop was on a frame that met all the task conditions. The remaining gap is about *finding* the target, not recognising it.

2. **What decides success is the target, not the level.** Tree tasks (x-1) score 20/20 on every level. Grass (x-2) scores 8/20, cow (x-3) 5/20 and pig (x-4) 4/20. Biome, time and weather come with the scene, so extra conditions cost little. The level order is not monotonic: Hard (55%) is above Mid (25%). The deciding factor is whether the task needs a moving animal, and whether it needs a second object in the same view (`near:pig`, `near:water`, `near:grass`).

3. **Exploration is the main failure (D = 33 of 43 failures).** In these episodes no frame in 3,000 steps met SR-a.
   - In 21 of them the animal target was never in view (cow or pig tasks). This happened even though easy mode summons it 4–8 blocks from the start.
   - In 9 the grass target was seen but never in the same frame as a pig (2-2, 3-2, 4-2).
   - 3 are 4-3. Water is not placed in creative16-v3 (a known limit), and the desert often has none. In 4-3 seed 19 the cow and the water were each seen, but never together.

4. **The missed stops (C = 5) are a sampling gap, not perception errors.** All five are seed 19 (2-2, 2-4, 3-2, 4-2, 4-4), which share one world. In each, a pig is in view only at steps 502–514 (8 frames). MP5 called the Percipient at steps 487 and 524, about every 37 steps, so the oracle was never asked about those frames. A real VLM would have the same blind spot. How often MP5 looks puts a ceiling on success that perception quality cannot raise.

5. **Deaths (E = 5) are all from cactus in the desert x-3 tasks**: 2-3 seeds 29 and 39, 3-3 seed 29, 4-3 seeds 29 and 39. The log says "MineDojoAgent0 was pricked to death". `/difficulty peaceful` removes hostile mobs but not cactus damage. Under the team's rule, deaths count as failures and are not rerun.

6. **Stopping is close to immediate, and the stop is often not close.** 18 of the 37 A stops happened at step 6, the first Percipient call, because the easy spawn ring often puts the target in the start view. Only 20 of the 37 A stops also meet SR-b (≤ 3 blocks). MP5's Find stops as soon as the target is seen and does not walk up to it.

7. **The paper rule (88%) is much higher than target found (46%).** Under that rule, 33 timeouts that never saw the target count as successes. When comparing with MineLLM's Table 3 numbers or with another Percipient (Track B), report both columns, and note that the scenes and step limits differ from the paper's.

## Open items

- In 9 episodes the start-frame check (`start_state.sr_a`, what the oracle reads after reset) says SR-a holds, but the per-step judge never marks a met step. One example is 1-4 seed 29. This has not been investigated. It does not change any category, because the categories come from the per-step judge.
- All 15 x-3 episodes start with biome id 2, which lfnav maps to desert. That id has not been checked against MineDojo's own table (see the limits in `docs/oracle_percipient.md`). The cactus deaths are consistent with a desert.
