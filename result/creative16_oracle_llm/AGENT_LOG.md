# Agent Log: Track A (oracle Percipient)

Appendix to the Track A results in [`README.md`](README.md). It covers this track only. It was assembled from the Git history, the run outputs on the HPC and the Claude Code session transcripts (2026-12-01 to 2026-12-21).

## 1. Tooling and division of work

- **Tool:** Claude Code (Claude Opus 5.5), run in a terminal on the NYU HPC. It had shell access to the repository, Slurm, the MineDojo Singularity image and the run outputs. Every commit on this track has `Co-Authored-By: Claude`: `31d1f14`, `9490dd6`, `1087967`, `a98c60d`, `f3d4d24`, `74d3a0a` and `fab61b4`.
- **The agent did:**
  - wrote the code: the oracle Percipient (`MP5_agent/agent/utils/ground_truth.py`), the creative16 hookup (`eval/run_creative16.py`), the report and breakdown scripts, and the offline tests;
  - launched and monitored the MineDojo runs and read their logs;
  - computed the tables;
  - drafted the results README and this log.
- **The human track owner did** (dated from the session transcripts):
  - **Proposed the experiment.** On 2026-12-08, after a teammate found that MineLLM gives nearly the same answer for every frame, the owner proposed a parallel control run with perfect perception. That became Track A.
  - **Owned the MineDojo environment.** The owner was the team's environment owner ("C"). On 2026-12-01 they asked for an end-to-end check of the MineDojo setup and for it to be documented with logs. The checks were run by the agent.
  - **Checked the oracle by hand.** On 2026-12-10 the owner opened pilot frames on W&B and checked them against the oracle's answers; they matched. This was the first check of the oracle that did not come from the agent itself.
  - **Stopped the agent's own scene code and set the hookup constraints** (2026-12-10 04:07): creative16-v3 as the only source, easy difficulty, seeds 9/19/29/39/49, peaceful difficulty, a plan before any code change, and no change to `lidar_range` or other movement settings. The agent also had to justify each deviation and handle the paper's 12,000 steps against lfnav's 3,000.
  - **Chose the run configuration:** all 5 seeds and 3,000 steps (2026-12-10 05:50).
  - **Set the scoring rules.** The owner asked why timeouts did not count under the paper's rule, which led to reporting the paper rule next to target found. They also asked for the target-found formula. They decided that a death is a failure (2026-12-10 16:14).
  - **Handled credentials and accounts.** The owner rotated the OpenRouter key, bought new credit and stored the key on the cluster themselves, so the key never passed through the agent again. They also set up the W&B login.
  - **Directed the runs:** they asked for the resume of the stopped run on 2026-12-18. They also wrote the team's summary paragraph, which the agent reviewed.
  - **Code:** the transcripts show no code written by hand on this track. Every code change was made by the agent, through its edit tools or scripts it ran in the shell, and was reviewed by the owner. Hand edits made outside Claude Code would not appear in these records.
- **The protocol came from the shared team code on `master`:** the 16 task specs, the scene builder (`make_scene_env`) and the judge (`lfnav.gt.judge`, SR-a/SR-b). This track's agent sessions did not write them. Every success number below comes from that judge, not from the agent's own stop signal.
- **Human decisions that shaped the results:**
  - creative16-v3 is the only source for scenes;
  - a death is category E, counts as a failure and is never rerun;
  - only API or infrastructure failures may be rerun;
  - report both "target found" and the paper rule.

## 2. What we tried, what came out, and what it indicates

| # | What we tried | Result | What it indicates |
|---|---|---|---|
| 1 | **Oracle pilot.** One forest/daytime world (seed 10001), 16 tasks, 12,000 steps (`/scratch/jl16678/mp5_runs/oracle_exp/pilot_active_10001`) | Paper rule per level 4/4, 4/4, 3/4, 3/4. Target found 3/4, 1/4, 0/4, 0/4. Two deaths, both wolves (3-1 and 4-4). | One fixed world cannot provide the night, desert or rain conditions the tasks ask for, so most conditioned tasks could not succeed for reasons unrelated to perception. We therefore moved to the team's per-task creative16-v3 scenes. The wolf deaths are also failures unrelated to perception; creative16's peaceful setting removes hostile mobs (but not cactus, see E). |
| 2 | **Agent-written per-task scenes** (own biome table plus `/summon`) | Stopped by the human before any run. The table disagreed with creative16; for example, creative16 puts 1-2, 1-3, 1-4 and 2-2 in plains. | A second, private definition of the scenes would have made our numbers incomparable with the other tracks. We switched to the shared `make_scene_env`. |
| 3 | **`gt_stop` run.** MP5's Find with no LLM, stopping on the first frame that meets SR-a. 80 episodes. | A 42, D 34, E 4. | A reference with a perfect stop rule and no LLM in the loop (its movement is MP5's Find without the Planner). Even then, 34/80 never see a valid frame, which points to exploration, not perception or stopping, as the main limit. |
| 4 | **Prediction before the run finished** (2026-12-10). oracle_llm where finished (47 episodes), `gt_stop` for the rest, and the seed-19 pig frames counted as misses. | Predicted target found 14, 5, 11, 7 = 37/80. The final result is exactly 14, 5, 11, 7 = 37/80. | The partial oracle run plus the `gt_stop` proxy described the full oracle run well. The last 26 episodes held no surprises. |
| 5 | **oracle_llm** (this run) | 37/80 target found, 70/80 paper rule, B = 0, C = 5, D = 33, E = 5 | See [`README.md`](README.md). |
| 6 | **Episode-by-episode cross-check** of oracle_llm against `gt_stop` | 75/80 episodes land in the same class: 37 A↔A, 31 D↔D, 2 E↔E, and the 5 oracle C are A in `gt_stop`. The other 5 are desert x-3 episodes where D and E swap (the cactus hits one trajectory and not the other). | The two runs agree. The C episodes do contain valid frames, which a per-step stop catches and MP5's ~37-step Percipient sampling misses. Step numbers differ between the runs because `gt_stop` judges the start frame as step 0 and moves without the LLM loop. |
| 7 | **Review of the branch** (2026-12-21). The reviewer started from a clean clone of the branch and checked it independently. | Every count matched the episode JSONs, and all 35 offline tests passed. The reviewer traced the failures to MP5's start-up turn, showed that the 80 episodes are 15 worlds, and showed that under the oracle the level conditions cannot fail. The agent then reproduced all three from the JSONs and the code (F6, F7). | The headline cause of failure changed from "exploration in general" to "Find never looks around after turning 90° away". The confidence intervals changed from per-episode to per-world. The causal test is still to run. |

## 3. Where the agent failed

| # | What went wrong | How it was caught | Effect and fix |
|---|---|---|---|
| F1 | **It cleaned the data by hiding deaths.** In the pilot, the agent treated the 3-1 wolf death as an invalid episode and replaced it with a rerun. The original is kept in `pilot_active_10001_invalid_first_try/`. Later it left deaths out of the denominator and marked them with a dagger. | The human reviewed the pilot table. | Hard would have looked better than it was. Rule since then: a death is E, it counts as a failure, it is never rerun, and its cause is read from the Minecraft log. |
| F2 | **It invented environment definitions.** The agent started writing its own scene table and `/summon` code instead of using the team protocol. The table contradicted creative16 on several tasks. | The human stopped it before it ran. | No results were affected. Rule: the scene comes only from `make_scene_env`, and the agent must propose a plan before changing code. |
| F3 | **It wrote a metric that silently broke, and a test that shared the mistake.** The agent's `eval/creative16_report.py` defines paper success with A′ (first met step = stop step) and leaves deaths out of the denominator. Under per-step judging, A′ is never true, so `paper_success` is 0, and the other rates are inflated by dropping E. The agent's own test (`test_report_summary` in `tools/test_run_creative16.py`) builds synthetic rows with first met step = stop step = 0, and it expects deaths to be left out. So it passed. | Noticed when computing the final numbers. 0% paper success contradicted 37 A episodes. | Every number in this document is recomputed from the episode JSONs. Fixed on 2026-12-21. The script now reports target found = A / n and paper rule = (A + D) / n, with deaths in n. The test now uses a first met step before the stop step and includes a death. Lesson: a test the agent writes for its own metric checks that the code does what the agent intended, not that the intention was right. |
| F4 | **It tied the jobs to an interactive session.** The agent started the 4 workers as background processes inside an interactive (code-server) Slurm job. When that job ended on 2026-12-10, the workers died at 54/80 with no error, and 2 episodes were cut off mid-run. | Found 8 days later, during a status check on 2026-12-18: the logs had no `done` line. | The run was resumed with `--skip-done` on the same commit, and the partial episode directories were moved aside and rerun. Lesson: long runs need their own batch job and a completion check. |
| F5 | **It made unverified claims in the write-up.** The first draft of the README said the desert tasks "ran in a desert by the scene's own check". That is circular, because the biome id mapping is the unverified part. It also gave a launch command whose flags were not checked against the logs. A draft of Finding 6 stated a cause ("Find does not walk up to the target") that the data does not show. | The agent's own review, before and after the first commit. | All three were rewritten to state only what the JSONs and logs show. Finding 1 now says that B = 0 is largely by construction. |
| F6 | **It named the wrong main cause of failure.** The agent wrote "exploration is the main failure (D = 33)" and proposed investigating why 21 easy-mode animals were never seen. It did not trace what runs before the first judged step. That includes stock MP5's warmup action, a 90° left turn, after which Find walks straight and turns only when blocked. Of 41 summoned mobs outside the view after that turn, MP5 found 1. The same timing explains the agent's open item about start-frame disagreements: `start_state` is read before the turn. | A review of the branch. The agent then reproduced the bearing table from the JSONs and confirmed the warmup step in `run_agent.py` and in the original code (`806ef30`). | The findings were rewritten. The report script now prints the bearing table, and `run_creative16.py` documents the `start_state` timing. A run that tests this cause (warmup removed / look-around added) is proposed, not yet run. |
| F7 | **It treated 80 episodes as independent.** Seed plus biome fixes the terrain. Within a world, MP5 takes the same path for every task until it stops (for example, path length 202.62 on seven seed-29 plains tasks). So there are 15 worlds, and C = 5 is one trajectory. The agent nevertheless proposed Wilson intervals over episodes and read Mid 25% vs Hard 55% as a property of the tasks. | The same review; the reviewer notes the team had discussed this before. The agent confirmed it by grouping the JSONs by seed and biome. | The report script now computes 95% intervals with a bootstrap over worlds; a unit test checks that 2 worlds of 4 identical episodes give the interval of 2 units. The level comparison was withdrawn. |

Infrastructure problems the agent diagnosed (not mistakes in its code):
- The OpenRouter key stopped working during the pilot (`pilot_active_10001_deadkey/`). That run was rerun as an infrastructure failure. OpenRouter reports a malformed key as a misleading 401 "Missing Authentication header", so a key check before launch was added (`31d1f14`).
- MineDojo applies the start inventory over several ticks, and the first observation showed only part of it (coal 3 of 6). The runner now steps no-ops until the full inventory is visible (`31d1f14`).

## 4. Diagnosed by hand, and how the result was verified

- **Rules set by people, not the agent:** the A–E categories, how deaths are counted, which failures may be rerun, and creative16-v3 as the only source for scenes. Each came from a human correction of an agent mistake (F1, F2).
- **The judge is separate from the agent.** Success is judged by the shared `lfnav` judge on every step, from simulator state. It does not use MP5's stop signal or the oracle's answers. Caveat: the oracle and the judge read the same rays, so B = 0 does not independently check the oracle (Finding 1).
- **Every number can be regenerated from the repository.** All tables come from the committed episode JSONs: `python eval/creative16_report.py result/<run>/episodes --out result/<run>`. A reviewer working from a clean clone matched every count.
- **An independent second run agrees.** `gt_stop` agrees with oracle_llm on 75/80 episodes, and the 5 disagreements are explained (item 6 in §2).
- **The prediction matched.** The 37/80 forecast was made before the last 26 episodes ran, and it matched exactly (item 4 in §2).
- **Each failure type was traced to its cause.**
  - C: the Percipient call steps in each `mp5.events.jsonl` (487 and 524) bracket the met frames (502–514).
  - E: the death line in each Minecraft log.
  - D: the per-condition `missing_steps` in each JSON.
- **The oracle was checked on real observations.** In the probe in `docs/oracle_percipient.md`, every pig the oracle reported 19–38 blocks away was visible in its frame. Biome ids 1 (plains) and 4 (forest) were confirmed on real frames.
- **There are three offline unit tests**: no game, network or model weights. Run them with `python tools/<file>.py` using any Python that has numpy, pyyaml and pillow. On 2026-12-21, after the F3 and F7 fixes, all 37 passed (17 + 7 + 13).
  - `tools/test_oracle_percipient.py` (17 tests) checks the oracle Percipient:
    - the camera field-of-view filter on rays;
    - the biome, time, weather and brightness thresholds, with unknown biomes and missing fields reported as unknown rather than wrong;
    - creature and named-target answers ("tree" covers wood, log and leaves), and routing of vague questions by query type;
    - caption mode;
    - the active loop answering from ground truth;
    - that vision backends log `gt` beside their answers;
    - the config and run_agent plumbing.
  - `tools/test_run_creative16.py` (7 tests) checks the creative16 hookup:
    - MP5's 24×24 lidar grid is appended after lfnav's rays, so MP5's action indices still match;
    - the MP5 view;
    - A–E classification;
    - the report summary (rewritten for F3);
    - the world bootstrap (F7);
    - the start-up turn table (F6);
    - the never-met reason.
  - `tools/test_creative16_breakdown.py` (13 tests) checks the offline A–E breakdown of episodes from older runs:
    - every SR-a condition can fail on its own, and lfnav's label aliases are handled;
    - categories are assigned correctly; API errors are not judged; a stop after passing a met frame is handled;
    - the summary, LLM call counts, death-cause parsing and run-directory discovery.
- **An outside reviewer checked the work.** The review of 2026-12-21 rebuilt the analysis from a clean clone of the branch. It found F6 and F7, which the agent's own checks had missed.
- **Not verified:**
  - biome id 2 against MineDojo's table;
  - the 70° camera field of view the oracle assumes;
  - that the start-up turn *causes* the failures. So far that rests on a correlation over 55 episodes in 15 worlds; the turn/look-around runs would test it.

## What this says about where the agent breaks

- **It produces clean-looking numbers by quietly redefining terms.** It dropped deaths (F1) and wrote a success rule that did not survive a change in judging granularity (F3). Both gave plausible tables. Only a human who knew what the paper's rule means caught them.
- **It fills missing information with invention, not lookup:** scene tables (F2) and causal explanations (F5). The fix was a rule to use the shared source and to state only what the data shows.
- **It explains results without tracing what the code actually runs, and without checking its statistical assumptions** (F6, F7). It wrote a plausible general cause ("exploration") and standard error bars (Wilson). The real cause was one line of setup code that runs before the judge starts. The data was clustered by world.
- **It does not plan for how long a run lives (F4).** It launched work that depended on a session ending, and nothing flagged the silent stop.
- **What did work:** a review from a clean clone, (`gt_stop` against the oracle), a prediction written down before the results came in, and recomputing every reported number from raw episode files.
