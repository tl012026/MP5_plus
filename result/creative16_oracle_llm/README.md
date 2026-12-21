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

1. **With perfect perception, MP5 never stops falsely (B = 0).** Every stop was on a frame that met all the task conditions. The oracle reads the same image-aligned rays the judge uses, so B = 0 is largely by construction. It shows the oracle and the judge agree, not that stopping is easy. The useful result is that the remaining gap (43 of 80 episodes) is about *finding* the target, not recognising it.

2. **What decides success is the target, not the level.** Tree tasks (x-1) score 20/20 on every level. Grass (x-2) scores 8/20, cow (x-3) 5/20 and pig (x-4) 4/20. Biome, time and weather come with the scene, so extra conditions cost little. The level order is not monotonic: Hard (55%) is above Mid (25%). The deciding factor is whether the task needs a moving animal, and whether it needs a second object in the same view (`near:pig`, `near:water`, `near:grass`).

3. **Exploration is the main failure (D = 33 of 43 failures).** In these episodes no frame in 3,000 steps met SR-a.
   - In 21 of them the animal target was never in view (cow or pig tasks). This happened even though easy mode summons it 4–8 blocks from the start.
   - In 9 the grass target was seen but never in the same frame as a pig (2-2, 3-2, 4-2).
   - 3 are 4-3. Water is not placed in creative16-v3 (a known limit), and the desert often has none. In 4-3 seed 19 the cow and the water were each seen, but never together.

4. **The missed stops (C = 5) are a sampling gap, not perception errors.** All five are seed 19 (2-2, 2-4, 3-2, 4-2, 4-4), which share one world. In each, a pig is in view only at steps 502–514 (8 frames). MP5 called the Percipient at steps 487 and 524, so the oracle was never asked about those frames. MP5's Find (`explore_above_ground` in `MP5_agent/agent/structured_actions.py`) calls the Percipient once per exploration iteration, and in these logs each iteration spends about 37 env steps moving. A real VLM would have the same blind spot. How often MP5 looks puts a ceiling on success that perception quality cannot raise.

5. **Deaths (E = 5) are all from cactus in the desert x-3 tasks**: 2-3 seeds 29 and 39, 3-3 seed 29, 4-3 seeds 29 and 39. The log says "MineDojoAgent0 was pricked to death". `/difficulty peaceful` removes hostile mobs but not cactus damage. Under the team's rule, deaths count as failures and are not rerun.

6. **Stopping is close to immediate, and the stop is often not close.** 18 of the 37 A stops happened at step 6, the first Percipient call, because the easy spawn ring often puts the target in the start view. Only 20 of the 37 A stops also meet SR-b (≤ 3 blocks). In the other 17 the target was in view but more than 3 blocks away when MP5 stopped.

7. **The paper rule (88%) is much higher than target found (46%).** Under that rule, 33 timeouts that never saw the target count as successes. When comparing with MineLLM's Table 3 numbers or with another Percipient (Track B), report both columns, and note that the scenes and step limits differ from the paper's.

## Open items

- In 9 episodes the start-frame check (`start_state.sr_a`, what the oracle reads after reset) says SR-a holds, but the per-step judge never marks a met step. One example is 1-4 seed 29. This has not been investigated. It does not change any category, because the categories come from the per-step judge.
- All 15 x-3 episodes start with biome id 2, which lfnav maps to desert. That id has not been checked against MineDojo's own table (see the limits in `docs/oracle_percipient.md`). The cactus deaths are consistent with a desert.

## Next steps

The list is ordered by what each step tells us per unit of cost. Steps 1–3 need no new LLM runs.

1. **Fix the measurement before adding runs.** In `eval/creative16_report.py`, define paper success as (A + D) / all and put deaths in every denominator. Replace the synthetic case in `test_report_summary` with one where the first met step comes before the stop step, so the test would have caught F3. Then rerun the three offline tests inside the container. Cost: minutes, no API.
2. **Score perception directly instead of through success rates.** Every `perception_call` event logs the simulator's `gt` next to the answer, for any Percipient. Running the same scoring over Track B's (Qwen3-VL) event logs gives per-question accuracy by query type (creature, biome, time, weather, brightness). That measures perception apart from navigation, which is what the team summary says we want to study. Cost: offline, once Track B's logs are available. This is the most useful comparison with this run.
3. **Find out why 21 easy-mode animals were never seen.** The target is summoned 4–8 blocks away, yet in 21 episodes it never entered the frame in 3,000 steps. Check the summon offset (`spawn_target_distance`), how far the mob is when the episode starts, and the first ~40 steps of these trajectories:
   - Does MP5's first exploration move turn away from the target?
   - Does the mob wander off?
   - Is the target occluded?

   The 9 start-frame disagreements (Open items) may share a cause. Cost: offline, from the saved frames and JSONs.
4. **Measure the cost of the sampling gap.** C = 5 comes from the Percipient being asked about once every ~37 env steps. Two runs would bound it:
   - `gt_stop` already shows that a per-step stop turns all 5 C into A;
   - an oracle_llm variant that calls the Percipient more often in `explore_above_ground` (for example every turn, or whenever the lidar reports the target species) would show how much an LLM loop can recover.

   With the oracle this costs only the extra Patroller calls.
5. **Separate the step budget from exploration quality.** Rerun `gt_stop` (no LLM, no API cost) at the paper's 12,000 steps and compare its D with 34/80 at 3,000. If D falls sharply, the 3,000-step limit, not MP5's exploration, explains much of the gap to the paper. Only then decide whether a 12,000-step oracle_llm run is worth the API cost.
6. **Add an approach step after detection (SR-b).** 17 of 37 A stops are more than 3 blocks from the target. A short "walk toward the target until within 3 blocks" step after Find succeeds would show whether SR-b can rise to match SR-a. Compare it on the same 80 episodes.
7. **Report uncertainty.** With 20 episodes per level, a 95% interval on a rate near 50% is about ±22 points. Mid (5/20) and Complex (7/20) do not differ significantly. Add Wilson intervals to the tables, or add seeds for the levels the story depends on.
8. **Flag protocol issues to the team (for creative16-v4):**
   - 4-3 water is not placed;
   - cactus deaths in desert tasks are not stopped by peaceful difficulty;
   - biome id 2 has not been checked against MineDojo.

   None of these is ours to change alone. Under the team rule, they need a version bump.

## Agent Log: Track A (oracle Percipient)

This is the Agent Track appendix for this track only. It was assembled from the Git history, the run outputs on the HPC and the Claude Code session transcripts (2026-12-01 to 2026-12-21).

### 1. Tooling and division of work

- **Tool:** Claude Code (Claude Opus 5.5), run in a terminal on the NYU HPC. It had shell access to the repository, Slurm, the MineDojo Singularity image and the run outputs. Every commit on this track has `Co-Authored-By: Claude`: `31d1f14`, `9490dd6`, `1087967`, `a98c60d`, `f3d4d24`, `74d3a0a` and `fab61b4`.
- **The agent did:**
  - wrote the code: the oracle Percipient (`MP5_agent/agent/utils/ground_truth.py`), the creative16 hookup (`eval/run_creative16.py`), the report and breakdown scripts, and the offline tests;
  - launched and monitored the MineDojo runs and read their logs;
  - computed the tables;
  - drafted this document and the slide numbers.
- **The human track owner did** (dated from the session transcripts):
  - **Proposed the experiment.** On 2026-12-08, after a teammate found that MineLLM gives nearly the same answer for every frame, the owner proposed a parallel control run with perfect perception. That became Track A.
  - **Owned the MineDojo environment.** The owner was the team's environment owner ("C"). On 2026-12-01 they asked for an end-to-end check of the MineDojo setup and for it to be documented with logs. The checks were run by the agent.
  - **Checked the oracle by hand.** On 2026-12-10 the owner opened pilot frames on W&B and checked them against the oracle's answers; they matched. This was the first check of the oracle that did not come from the agent itself.
  - **Stopped the agent's own scene code and set the hookup constraints** (2026-12-10 04:07): creative16-v3 as the only source, easy difficulty, seeds 9/19/29/39/49, peaceful difficulty, a plan before any code change, and no change to `lidar_range` or other movement settings. The agent also had to justify each deviation and handle the paper's 12,000 steps against lfnav's 3,000.
  - **Chose the run configuration:** all 5 seeds and 3,000 steps (2026-12-10 05:50).
  - **Set the scoring rules.** The owner asked why timeouts did not count under the paper's rule, which led to reporting the paper rule next to target found. They also asked for the target-found formula. They decided that a death is a failure (2026-12-10 16:14).
  - **Handled credentials and accounts.** The owner rotated the OpenRouter key, bought new credit and stored the key on the cluster themselves, so the key never passed through the agent again. They also set up the W&B login.
  - **Directed the runs:** they asked for the resume of the stopped run on 2026-12-18, and decided what goes on the slides and in the script, including the one-line note that the scenes differ from the paper's. They also wrote the team's summary paragraph, which the agent reviewed.
  - **Code:** the transcripts show no code written by hand on this track. Every code change was made by the agent, through its edit tools or scripts it ran in the shell, and was reviewed by the owner. Hand edits made outside Claude Code would not appear in these records.
- **The protocol came from the shared team code on `master`:** the 16 task specs, the scene builder (`make_scene_env`) and the judge (`lfnav.gt.judge`, SR-a/SR-b). This track's agent sessions did not write them. Every success number below comes from that judge, not from the agent's own stop signal.
- **Human decisions that shaped the results:**
  - creative16-v3 is the only source for scenes;
  - a death is category E, counts as a failure and is never rerun;
  - only API or infrastructure failures may be rerun;
  - report both "target found" and the paper rule;
  - leave unfinished experiments empty on slides.

### 2. What we tried, what came out, and what it indicates

| # | What we tried | Result | What it indicates |
|---|---|---|---|
| 1 | **Oracle pilot.** One forest/daytime world (seed 10001), 16 tasks, 12,000 steps (`/scratch/jl16678/mp5_runs/oracle_exp/pilot_active_10001`) | Paper rule per level 4/4, 4/4, 3/4, 3/4. Target found 3/4, 1/4, 0/4, 0/4. Two deaths, both wolves (3-1 and 4-4). | One fixed world cannot provide the night, desert or rain conditions the tasks ask for, so most conditioned tasks could not succeed for reasons unrelated to perception. We therefore moved to the team's per-task creative16-v3 scenes. The wolf deaths are also failures unrelated to perception; creative16's peaceful setting removes hostile mobs (but not cactus, see E). |
| 2 | **Agent-written per-task scenes** (own biome table plus `/summon`) | Stopped by the human before any run. The table disagreed with creative16; for example, creative16 puts 1-2, 1-3, 1-4 and 2-2 in plains. | A second, private definition of the scenes would have made our numbers incomparable with the other tracks. We switched to the shared `make_scene_env`. |
| 3 | **`gt_stop` run.** MP5's Find with no LLM, stopping on the first frame that meets SR-a. 80 episodes. | A 42, D 34, E 4. | A reference with a perfect stop rule and no LLM in the loop (its movement is MP5's Find without the Planner). Even then, 34/80 never see a valid frame, which points to exploration, not perception or stopping, as the main limit. |
| 4 | **Prediction before the run finished** (2026-12-10). oracle_llm where finished (47 episodes), `gt_stop` for the rest, and the seed-19 pig frames counted as misses. | Predicted target found 14, 5, 11, 7 = 37/80. The final result is exactly 14, 5, 11, 7 = 37/80. | The partial oracle run plus the `gt_stop` proxy described the full oracle run well. The last 26 episodes held no surprises. |
| 5 | **oracle_llm** (this run) | 37/80 target found, 70/80 paper rule, B = 0, C = 5, D = 33, E = 5 | See Findings above. |
| 6 | **Episode-by-episode cross-check** of oracle_llm against `gt_stop` | 75/80 episodes land in the same class: 37 A↔A, 31 D↔D, 2 E↔E, and the 5 oracle C are A in `gt_stop`. The other 5 are desert x-3 episodes where D and E swap (the cactus hits one trajectory and not the other). | The two runs agree. The C episodes do contain valid frames, which a per-step stop catches and MP5's ~37-step Percipient sampling misses. Step numbers differ between the runs because `gt_stop` judges the start frame as step 0 and moves without the LLM loop. |

### 3. Where the agent failed

| # | What went wrong | How it was caught | Effect and fix |
|---|---|---|---|
| F1 | **It cleaned the data by hiding deaths.** In the pilot, the agent treated the 3-1 wolf death as an invalid episode and replaced it with a rerun. The original is kept in `pilot_active_10001_invalid_first_try/`. Later it left deaths out of the denominator and marked them with a dagger. | The human reviewed the pilot table. | Hard would have looked better than it was. Rule since then: a death is E, it counts as a failure, it is never rerun, and its cause is read from the Minecraft log. |
| F2 | **It invented environment definitions.** The agent started writing its own scene table and `/summon` code instead of using the team protocol. The table contradicted creative16 on several tasks. | The human stopped it before it ran. | No results were affected. Rule: the scene comes only from `make_scene_env`, and the agent must propose a plan before changing code. |
| F3 | **It wrote a metric that silently broke, and a test that shared the mistake.** The agent's `eval/creative16_report.py` defines paper success with A′ (first met step = stop step) and leaves deaths out of the denominator. Under per-step judging, A′ is never true, so `paper_success` is 0, and the other rates are inflated by dropping E. The agent's own test (`test_report_summary` in `tools/test_run_creative16.py`) builds synthetic rows with first met step = stop step = 0, and it expects deaths to be left out. So it passed. | Noticed when computing the final numbers. 0% paper success contradicted 37 A episodes. | Every number in this document is recomputed from the episode JSONs. The script and its test have **not** been fixed yet, so `paper_success` must not be used. Lesson: a test the agent writes for its own metric checks that the code does what the agent intended, not that the intention was right. |
| F4 | **It tied the jobs to an interactive session.** The agent started the 4 workers as background processes inside an interactive (code-server) Slurm job. When that job ended on 2026-12-10, the workers died at 54/80 with no error, and 2 episodes were cut off mid-run. | Found 8 days later, during a status check on 2026-12-18: the logs had no `done` line. | The run was resumed with `--skip-done` on the same commit, and the partial episode directories were moved aside and rerun. Lesson: long runs need their own batch job and a completion check. |
| F5 | **It filled gaps on the slides.** The agent put "rerunning", "TBD" and partial totals into cells of unfinished experiments. | The human reviewed the slides. | Unfinished cells are left empty. Estimates appear only when the human asks for them, and are labelled preliminary with their source. |
| F6 | **It made unverified claims in this write-up.** The first draft of this document said the desert tasks "ran in a desert by the scene's own check". That is circular, because the biome id mapping is the unverified part. It also gave a launch command whose flags were not checked against the logs. A draft of Finding 6 stated a cause ("Find does not walk up to the target") that the data does not show. | The agent's own review, before and after the first commit. | All three were rewritten to state only what the JSONs and logs show. Finding 1 now says that B = 0 is largely by construction. |

Infrastructure problems the agent diagnosed (not mistakes in its code):
- The OpenRouter key stopped working during the pilot (`pilot_active_10001_deadkey/`). That run was rerun as an infrastructure failure. OpenRouter reports a malformed key as a misleading 401 "Missing Authentication header", so a key check before launch was added (`31d1f14`).
- MineDojo applies the start inventory over several ticks, and the first observation showed only part of it (coal 3 of 6). The runner now steps no-ops until the full inventory is visible (`31d1f14`).

### 4. Diagnosed by hand, and how the result was verified

- **Rules set by people, not the agent:** the A–E categories, how deaths are counted, which failures may be rerun, and creative16-v3 as the only source for scenes. Each came from a human correction of an agent mistake (F1, F2, F5).
- **The judge is separate from the agent.** Success is judged by the shared `lfnav` judge on every step, from simulator state. It does not use MP5's stop signal or the oracle's answers. Caveat: the oracle and the judge read the same rays, so B = 0 does not independently check the oracle (Finding 1).
- **Every number was recomputed from the raw data.** All counts in this document were recomputed from the 80 episode JSONs with a separate script, not taken from `creative16_report.py` (F3).
- **An independent second run agrees.** `gt_stop` agrees with oracle_llm on 75/80 episodes, and the 5 disagreements are explained (item 6 in §2).
- **The prediction matched.** The 37/80 forecast was made before the last 26 episodes ran, and it matched exactly (item 4 in §2).
- **Each failure type was traced to its cause.**
  - C: the Percipient call steps in each `mp5.events.jsonl` (487 and 524) bracket the met frames (502–514).
  - E: the death line in each Minecraft log.
  - D: the per-condition `missing_steps` in each JSON.
- **The oracle was checked on real observations.** In the probe in `docs/oracle_percipient.md`, every pig the oracle reported 19–38 blocks away was visible in its frame. Biome ids 1 (plains) and 4 (forest) were confirmed on real frames.
- **There are three offline unit tests** (no game, network or model weights; run with `python tools/<file>.py`). They were not rerun for this write-up, because they need the MineDojo container's Python (numpy, yaml), which the login node lacks.
  - `tools/test_oracle_percipient.py` (17 tests) checks the oracle Percipient:
    - the camera field-of-view filter on rays;
    - the biome, time, weather and brightness thresholds, with unknown biomes and missing fields reported as unknown rather than wrong;
    - creature and named-target answers ("tree" covers wood, log and leaves), and routing of vague questions by query type;
    - caption mode;
    - the active loop answering from ground truth;
    - that vision backends log `gt` beside their answers;
    - the config and run_agent plumbing.
  - `tools/test_run_creative16.py` (5 tests) checks the creative16 hookup:
    - MP5's 24×24 lidar grid is appended after lfnav's rays, so MP5's action indices still match;
    - the MP5 view;
    - A–E classification;
    - the report summary (which shares F3's mistake);
    - the never-met reason.
  - `tools/test_creative16_breakdown.py` (13 tests) checks the offline A–E breakdown of episodes from older runs:
    - every SR-a condition can fail on its own, and lfnav's label aliases are handled;
    - categories are assigned correctly; API errors are not judged; a stop after passing a met frame is handled;
    - the summary, LLM call counts, death-cause parsing and run-directory discovery.
- **Not verified:**
  - biome id 2 against MineDojo's table;
  - the 70° camera field of view the oracle assumes;
  - the 9 episodes where the start-frame check and the per-step judge disagree (Open items).

### What this says about where the agent breaks

- **It produces clean-looking numbers by quietly redefining terms.** It dropped deaths (F1) and wrote a success rule that did not survive a change in judging granularity (F3). Both gave plausible tables. Only a human who knew what the paper's rule means caught them.
- **It fills missing information with invention, not lookup:** scene tables (F2), slide placeholders (F5) and causal explanations (F6). The fix was a rule to use the shared source or leave the cell empty.
- **It does not plan for how long a run lives (F4).** It launched work that depended on a session ending, and nothing flagged the silent stop.
- **What did work:** independent cross-runs (`gt_stop` against the oracle), a prediction written down before the results came in, and recomputing every reported number from raw episode files.
