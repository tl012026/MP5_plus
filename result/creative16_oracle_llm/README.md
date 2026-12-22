# MP5 with an oracle Percipient on creative16-v3 (Track A)

**Question.** How far does MP5 get when perception is perfect? The Planner and Patroller are the real LLM loop (`openai/gpt-4.1-mini` via OpenRouter, temperature 0). MineLLM is replaced by answers read from the simulator ([`docs/oracle_percipient.md`](../../docs/oracle_percipient.md), `answer_method: active`).

**Setup.** The 16 tasks of [creative16-v3](../../benchmark/creative16/README.md) were run on seeds 9/19/29/39/49 at `easy` difficulty (mobs summoned 4–8 blocks away), 3,000 steps, `/difficulty peaceful`, using `make_scene_env` with `configs/lfnav/main.yaml`. The `lfnav` judge scores **every step**:
- SR-a: the target and any `near` object are in view, and the conditions match.
- SR-b: SR-a holds and the target is ≤ 3 blocks away.

That gives 80 episodes with no API or infrastructure failures, run with code at `74d3a0a`. Each episode falls into one category:

| | Meaning |
|---|---|
| A | stopped on a frame that meets SR-a |
| B | stopped on a frame that does not meet SR-a |
| C | timed out after a frame the Percipient was asked about met SR-a |
| D | timed out; no frame the Percipient was asked about met SR-a |
| E | death |

The rates are:
- **Target found** = A / n.
- **Paper rule** = (A + D) / n. MP5 Sec. 4.1 counts only two cases as failures: "There is an observation that meets all the conditions, but the agent does not end the task" (C) and "The last observation does not meet all the conditions, yet the agent ends the task" (B); "Otherwise" the task succeeds. The observations are the ones active perception retains, i.e. the frames of the perception calls (`inspected_steps` in each episode). An episode that stops on a met frame counts as a success even if an earlier inspected frame also met SR-a; finding 5 gives the stricter reading.

A death counts as a failure in both rates; the paper's rule for these tasks does not mention deaths. Judging every frame instead of the inspected ones gives the stricter *every-frame* variant (finding 3).

**Unit of analysis.** Seed plus biome fixes the terrain. Within a world, MP5 follows nearly the same path for every task until it stops; for example, seven seed-29 plains tasks all have path length 202.62. So the sample is **15 worlds**, not 80 independent episodes, and the intervals below come from a bootstrap over worlds.

## Results

| Level | Target found | 95% CI (worlds) | Paper rule | SR-b | `gt_stop` target found |
|---|---|---|---|---|---|
| 1 | 14/20 | [0.58, 0.86] | 20/20 | 8/20 | 14/20 |
| 2 | 5/20 | [0.08, 0.50] | 18/20 | 3/20 | 7/20 |
| 3 | 11/20 | [0.32, 0.78] | 19/20 | 5/20 | 12/20 |
| 4 | 7/20 | [0.16, 0.58] | 18/20 | 4/20 | 9/20 |
| **All** | **37/80** | **[0.32, 0.64]** | **75/80** | **20/80** | **42/80** |

Categories: A 37, B 0, C 0, D 38, E 5. Judged on every frame, 5 of the D are C, and the paper rule is 70/80.

`gt_stop` is a reference run of MP5's Find with no LLM that stops on the first frame meeting SR-a. It agrees with this run on 75 of 80 episodes, counting the every-frame categories. The 5 episodes with a met frame between two perception calls are A in `gt_stop`. The other 5 are desert episodes where D and E swap.

## Findings

1. **Most failures trace to MP5's start-up turn: Find never looks around.**
   - **The turn:** stock MP5 makes one camera move right after reset, `warmup_action: [0,0,0,12,6,0,0,0]`. That is yaw bin 6 against a neutral 12 at 15° per bin, so a 90° left turn. It is in the original code (`806ef30`).
   - **No look-around:** after the turn, `explore_above_ground` walks straight ahead and turns only when something blocks it.
   - **The data:** of the 55 episodes with a summoned mob, MP5 found 11 of the 14 whose mob was inside the view after the turn (bearing −138° to −42°). It found 1 of the other 41; `gt_stop`, which stops perfectly, found 6 of those 41. Every grass, cow or pig success met SR-a by step 6. In the 43 such episodes where nothing met SR-a by step 6, MP5 found the target 0 times.
   - **Direction:** the data fits a left turn. Mobs in the mirrored window to the right (+42° to +138°) were found 0 of 20 times.
   - **Status:** so far this is a correlation over 15 worlds. A `gt_stop` run with a 4 × 90° look-around in place of the turn tests the cause (prediction below).
2. **The level comparison is not meaningful here.**
   - Under the oracle, biome, time and weather are set by the scene and read exactly, so they never failed. The only conditions that ever failed were the target itself (59 episodes), `near` (21) and brightness (4, all 4-4, while the agent stood in dark spots for 254–1,188 steps).
   - The level differences are within the world-level intervals. They reflect where the mob landed and how the task is worded, not how many conditions there are.
   - Tree tasks score 20/20, but they are 5 trajectories; on seeds 9, 19 and 49 the four tree tasks are exact copies.
3. **Some results hold by construction.**
   - **B = 0 and C = 0:** the oracle reads the same rays as the judge. No episode timed out after a frame the Percipient was asked about met SR-a.
   - **The every-frame misses (5) are one trajectory:** in the seed-19 plains world, a pig is in view only at steps 502–514. MP5 called the Percipient at steps 487 and 524, once per ~37-step Find iteration. The paper's rule does not see these frames, so the 5 episodes pass it.
4. **All deaths are from cactus** in the desert x-3 tasks (5). `/difficulty peaceful` does not prevent cactus damage.
5. **The paper rule (94%) does not measure finding.** As scored here, the oracle makes neither of the paper's two errors, so its only failures under the rule are the 5 deaths, and all 38 timeouts pass. That is within the paper's MP5 range (91.0–98.5% per level), while the oracle found the target in 46% of episodes.
   - **A stricter reading gives 62/80 (77.5%).** The paper's first failure case can also be read as moving on from *any* met observation, even if the agent stops correctly later. That fails 13 of the 37 A episodes, all tree tasks, and leaves 16, 15, 16 and 15 of 20 on levels 1–4.
   - **Why the agent moved on:** in 11 of the 13, the earlier inspected frames showed leaves but no wood. The judge accepts leaves as a tree; the agent stopped only once wood was in view. In the other 2 (1-1, seeds 29 and 39), wood had already been reported. Asking twice about the same view without moving (3-2 seeds 9 and 49, 4-2 seed 9) is not counted.
6. **Even with perfect perception, MP5's controller caps target found at 46%; perception errors can only lower it further.** For comparison, lfnav's rule controller C1, also with ground-truth perception, scored 10/10 SR-b on 1-3 and 1-4 easy under `main.yaml` ([`report_c1_main.md`](../lfnav_basline/report_c1_main.md), 2026-11-12, older commit). MP5 got 4/10 SR-a and 0/10 SR-b on the same cells.

## Start-up ablation: prediction

Written on 2026-12-21, before the look-around run; 1 of its 80 episodes had finished (1-3 seed 9, found at step 1). The run is `gt_stop` with `--startup lookaround`: no warmup turn, then four judged 90° turns before Find. Episodes with a summoned animal target (cow and pig tasks, 4-3 excluded) number 35:

- **Look-around: about 20–30/35 found.**
- Stock: 9/35 in this run (oracle_llm) and 11/35 in stock `gt_stop`, the paired reference. The two extra are the seed-19 pig frames at steps 502–514.

Once the run finishes, results are split by stop step (0 = start frame, 1–4 = look-around, > 4 = walking) and compared episode by episode with stock `gt_stop`.

## Caveats

- `start_state` is read from the observation `make_scene_env` returns, which comes **before** the turn. The per-step judge starts after the turn. In the 9 episodes where `start_state` says SR-a holds but the judge never does, the animal was in front of the agent and MP5 turned away from it.
- In 4-3, water is not placed by creative16-v3.
- **Desert:** all 15 desert start frames show a sand desert, which confirms biome id 2.
- **Night:** the judge counts any ray hit as in view, even at night. We checked whether that counts targets too dark to see. The 12 night stop frames (3-1, 3-4, 4-1) are dark: median luminance 31 of 255, against 109 for day stop frames. But the pig or tree is plainly visible in every distinct one we inspected (7 trajectories).

## Files and reproduction

- `episodes/<task>/<seed>.json`: one JSON per episode, with the per-step judge timeline, start state, spawn offsets and LLM call counts. `inspected_steps` (the perception-call steps) was added on 2026-12-21 from each episode's `mp5.events.jsonl`; the runner now records it. The `gt_stop` episodes are in [`../creative16_gt_stop/`](../creative16_gt_stop/).
- `creative16_report.md`, `creative16_episodes.csv`, `creative16_summary.json`: the tables, including the per-level bootstrap and the start-up turn table. Regenerate them with `python eval/creative16_report.py result/creative16_oracle_llm/episodes --out result/creative16_oracle_llm`.
- Launch scripts and the exact commands of every run: [`slurm/creative16/LAUNCH.md`](../../slurm/creative16/LAUNCH.md), with `run.sh` and the look-around job [`slurm/creative16_gt_ablation.sbatch`](../../slurm/creative16_gt_ablation.sbatch).
- Raw logs: frames, MP5 event logs and Minecraft logs (282 MB) are on the HPC at `/scratch/jl16678/mp5_runs/creative16/oracle_llm/`.
