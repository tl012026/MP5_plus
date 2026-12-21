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
| C | some frame met SR-a, but MP5 did not stop |
| D | timeout; no frame met SR-a |
| E | death |

The rates are:
- **Target found** = A / n.
- **Paper rule** = (A + D) / n. This is MP5 Sec. 4.1.3: only B and C fail.

A death counts as a failure in both rates.

**Unit of analysis.** Seed plus biome fixes the terrain. Within a world, MP5 follows nearly the same path for every task until it stops; for example, seven seed-29 plains tasks all have path length 202.62. So the sample is **15 worlds**, not 80 independent episodes, and the intervals below come from a bootstrap over worlds.

## Results

| Level | Target found | 95% CI (worlds) | Paper rule | SR-b | `gt_stop` target found |
|---|---|---|---|---|---|
| 1 | 14/20 | [0.58, 0.86] | 20/20 | 8/20 | 14/20 |
| 2 | 5/20 | [0.08, 0.50] | 16/20 | 3/20 | 7/20 |
| 3 | 11/20 | [0.32, 0.78] | 18/20 | 5/20 | 12/20 |
| 4 | 7/20 | [0.16, 0.58] | 16/20 | 4/20 | 9/20 |
| **All** | **37/80** | **[0.32, 0.64]** | **70/80** | **20/80** | **42/80** |

Categories: A 37, B 0, C 5, D 33, E 5.

`gt_stop` is a reference run of MP5's Find with no LLM that stops on the first frame meeting SR-a. It agrees with this run on 75 of 80 episodes. The oracle's 5 C episodes are A in `gt_stop`. The other 5 are desert episodes where D and E swap.

## Findings

1. **Most failures trace to MP5's start-up turn: Find never looks around.**
   - **The turn:** stock MP5 makes one camera move right after reset, `warmup_action: [0,0,0,12,6,0,0,0]`. That is yaw bin 6 against a neutral 12 at 15° per bin, so a 90° left turn. It is in the original code (`806ef30`).
   - **No look-around:** after the turn, `explore_above_ground` walks straight ahead and turns only when something blocks it.
   - **The data:** of the 55 episodes with a summoned mob, MP5 found 11 of the 14 whose mob was inside the view after the turn (bearing −138° to −42°). It found 1 of the other 41; `gt_stop`, which stops perfectly, found 6 of those 41. Every grass, cow or pig success met SR-a by step 6. In the 43 such episodes where nothing met SR-a by step 6, MP5 found the target 0 times.
   - **Caveat:** so far this is a correlation over 15 worlds. The causal test is next step 1.
2. **The level comparison is not meaningful here.**
   - Under the oracle, biome, time and weather are set by the scene and read exactly, so they never failed. The only conditions that ever failed were the target itself (59 episodes), `near` (21) and brightness (4, all 4-4, while the agent stood in dark spots for 254–1,188 steps).
   - The level differences are within the world-level intervals. They reflect where the mob landed and how the task is worded, not how many conditions there are.
   - Tree tasks score 20/20, but they are 5 trajectories; on seeds 9, 19 and 49 the four tree tasks are exact copies.
3. **Some results hold by construction.**
   - **B = 0:** the oracle reads the same rays as the judge.
   - **C = 5** is one trajectory: in the seed-19 plains world, a pig is in view only at steps 502–514. MP5 called the Percipient at steps 487 and 524, about once per ~37-step Find iteration.
4. **All deaths are from cactus** in the desert x-3 tasks (5). `/difficulty peaceful` does not prevent cactus damage.
5. **The paper rule (88%) is well above target found (46%)**, because 33 timeouts that never met SR-a pass under it.
6. **The controller, not perception, is the limit.** lfnav's rule controller C1, also with ground-truth perception, scored 10/10 SR-b on 1-3 and 1-4 easy under `main.yaml` ([`report_c1_main.md`](../lfnav_basline/report_c1_main.md), 2026-11-12). MP5 got 4/10 SR-a and 0/10 SR-b on the same cells. The perception, scenes, seeds and judge are the same; only the controller differs. The C1 run used an older commit.

## Caveats

- `start_state` is read from the observation `make_scene_env` returns, which comes **before** the turn. The per-step judge starts after the turn. In the 9 episodes where `start_state` says SR-a holds but the judge never does, the animal was in front of the agent and MP5 turned away from it.
- In 4-3, water is not placed by creative16-v3. Biome id 2 (desert) has not been checked against MineDojo's table.
- **For Track B:** the judge counts any ray hit as in view, even at night. On 2-4, 3-1, 3-4 and 4-1, a vision model that says "no pig" on a black frame would be scored as a perception error. Report the night tasks separately, or check the brightness of the target's pixels.

## Next steps (by value per cost)

1. **Test the cause of finding 1.** Run `gt_stop` twice, at no API cost: once with the warmup turn replaced by a no-op, and once with a 4 × 90° look-around at the start. If the explanation is right, animal success should follow what is in view at reset in the first run and approach 100% in the second.
2. **Run C1 on the same protocol.** Run C1 on all 29 cells at a commit matching this run. That isolates the controller.
3. **Do a paired analysis for Track B.** On the 37 oracle-A episodes, a vision model can fail only by missing the target. On the oracle-D episodes, it can fail only by a false stop, which measures hallucination. Add per-question accuracy from the `gt` field that every `perception_call` logs.
4. **`gt_stop` at 12,000 steps** is lower priority, because an agent that walks away from the target gains little from more steps.

Not planned: an approach step, medium or hard difficulty, a 12,000-step oracle_llm run, and oracle captions.

## Files and reproduction

- `episodes/<task>/<seed>.json`: one JSON per episode, with the per-step judge timeline, start state, spawn offsets and LLM call counts. The `gt_stop` episodes are in [`../creative16_gt_stop/`](../creative16_gt_stop/).
- `creative16_report.md`, `creative16_episodes.csv`, `creative16_summary.json`: the tables, including the per-level bootstrap and the start-up turn table. Regenerate them with `python eval/creative16_report.py result/creative16_oracle_llm/episodes --out result/creative16_oracle_llm`.
- Run command: `run.sh llm <out> 4 --answer-model oracle`. That starts 4 workers, each running `eval/run_creative16.py --mode llm --shard i/4 --skip-done`.
- Raw logs: frames, MP5 event logs and Minecraft logs (282 MB) are on the HPC at `/scratch/jl16678/mp5_runs/creative16/oracle_llm/`.
- How the work was done, where the agent failed, and how the results were verified: [`AGENT_LOG.md`](AGENT_LOG.md).
