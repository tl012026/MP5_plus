# Agent Log: Track A (oracle Percipient)

Appendix to the Track A results in [`README.md`](README.md). It covers this track only and was assembled from the Git history, the run outputs on the HPC and the agent session transcripts.

## 1. Tooling and division of work

**Tools**
- **Claude Code (Claude Opus 5.5)** in a terminal on the NYU HPC, with shell access to the repository, Slurm, the MineDojo Singularity image and the run outputs. It wrote the code, ran and monitored the jobs, and drafted the write-ups. Every commit it co-authored carries `Co-Authored-By: Claude`.
- **A second Claude session (claude.ai chat)** with read-only access to the repository and none of the first agent's context. The owner used it to plan instructions for the coding agent and to review the finished branch from a clean clone.
- **Weights & Biases**, to inspect the frames each episode saw.

**Who did what**

| Part | Human (track owner) | Agent |
|---|---|---|
| Question | Proposed running MP5 with perfect perception after a teammate found that MineLLM answers almost the same for every frame. | — |
| Design | Set the protocol: creative16-v3 scenes only; easy difficulty; seeds 9/19/29/39/49; peaceful difficulty; 3,000 steps; no change to movement settings. Planned the A–E categories and the no-LLM `gt_stop` reference with the chat session. Required a written plan before any code change. Kept MP5's stock start-up turn in the main runs and tested it in a separate run instead of changing it. Dropped the no-turn arm and kept only the 4 × 90° look-around. Moved that run out of the interactive job into its own Slurm job (6 shards, 90 s apart, `--skip-done`, fixed time limit). Required the prediction (about 20–30/35 animal episodes) to be written into the README before results, and the analysis to split stops by step (0, 1–4, > 4) and pair episodes with stock `gt_stop`. Left teammates' unfinished results as empty cells. | Proposed the hookup plan and the per-step judge for approval. |
| Scoring | Decided that a death is a failure (E) and is never rerun, and that only API or infrastructure failures may be rerun. Asked why timeouts pass under the paper's rule, which led to reporting "target found" alongside it. | Implemented the scoring. |
| Code | Reviewed every change before it was kept, and made small edits by hand: run flags and settings in the launch commands (tasks, seeds, step limit, worker count, `--skip-done` resumes), the OpenRouter key file on the cluster, and the wording of the write-up (Finding 6 is the owner's sentence). | Wrote the oracle Percipient, the creative16 hookup, the report scripts, the start-up ablation and the 40 offline tests. |
| Runs | Chose the run configuration. Rotated the OpenRouter key and stored it on the cluster themselves. Decided how to resume the interrupted run. | Launched and monitored the jobs and read their logs. |
| Analysis | Had the branch reviewed by the context-free session. Decided which review findings to accept. Withdrew the level comparison. Asked for the start-up ablation. | Computed the tables and ran the checks in §3. Drafted the README and this log. |

The task specs, the scene builder (`make_scene_env`) and the judge (`lfnav.gt.judge`) are shared team code; this track did not write them. Every success number comes from that judge, not from the agent's own stop signal.

## 2. Where the agent failed, and how it was caught

| # | What went wrong | Signal that caught it | Effect |
|---|---|---|---|
| F1 | **Hid deaths.** It replaced a pilot wolf death with a rerun, then dropped deaths from the denominator. | The owner checked the pilot table against the paper's rule: a Hard row with no deaths looked too good. | Rule adopted: a death is E, counts as a failure and is never rerun. |
| F2 | **Invented the environment.** It wrote its own biome table and `/summon` code. The table contradicted creative16 (for example, 1-2/1-3/1-4/2-2 are plains). | The owner compared the plan with the shared specs before anything ran. | Stopped; no results affected. Scenes come only from `make_scene_env`. |
| F3 | **A metric that silently broke, with a test that shared the mistake.** `paper_success` required first met step = stop step, which is never true when every step is judged, so the script reported 0%. Deaths were also excluded. The agent's test used first met = stop = 0 and expected deaths excluded, so it passed. | 0% paper success contradicted 37 A episodes. The context-free review the owner commissioned listed it as a required fix. | Fixed: target found = A/n and paper rule = (A+D)/n, with deaths in n. The test now has a met step before the stop and a death. |
| F4 | **Tied long runs to its own session.** On 2026-12-10 the workers died at 54/80 when the code-server job ended; the logs had no error. It happened again on 2026-12-21: the ablation runs started from the agent's shell died with the agent session at 1/80. | A status check found logs with no `done` line, and later no live processes. | Resumed with `--skip-done`. A detached relaunch then failed on Gradle cache lock timeouts at Minecraft launch, so the ablation was stopped and moved into its own Slurm job (`slurm/creative16_gt_ablation.sbatch`), with one Gradle cache copy per worker. |
| F5 | **Confident claims without support.** It wrote that the desert tasks "ran in a desert by the scene's own check" (circular), gave launch flags it had not checked, and claimed a cause the data did not show. | The agent's own review of its draft. | Rewritten to state only what the JSONs and logs show. The desert claim is now checked against frames (§3). |
| F6 | **Wrong main cause of failure.** It wrote "exploration is the main failure" without tracing what runs before the first judged step: stock MP5's 90° warmup turn (also in the original code, `806ef30`), after which Find walks straight. Mobs inside the post-turn view were found 11/14 times; mobs elsewhere 1/41. | The context-free review compared spawn bearings with outcomes. The agent reproduced the table from the JSONs and located the warmup step before the write-up changed. | Findings rewritten; the report prints the bearing table. The cause is tested with a `gt_stop` look-around run (no turn; four judged 90° turns), against a prediction written before it ran. |
| F7 | **Treated 80 episodes as independent.** Seed plus biome fixes the terrain, and MP5 takes the same path in a world until it stops. So there are 15 worlds, and the 5 every-frame misses are one trajectory. It still proposed per-episode Wilson intervals and compared levels. | The same review. The agent confirmed it by grouping the JSONs by world. | Intervals now bootstrap over worlds (with a unit test). The level comparison was withdrawn. |
| F8 | **Overclaimed what an oracle shows.** Finding 6 read "the controller, not perception, is the limit". An oracle only sets a ceiling: with perfect perception, target found is at most 46%. It cannot show that real perception would not lower it further. MineLLM answers almost the same for every frame, so real perception would likely add many false stops (B). | The owner read the finding against what the experiment can show. | Rewritten: "Even with perfect perception, MP5's controller caps target found at 46%; perception errors can only lower it further." |
| F9 | **Called a stricter rule the paper's.** The "paper rule" judged every frame, so a target in view only between two perception calls failed. MP5 Sec. 4.1 checks "each observation of active perception": those 5 episodes pass, and the oracle's paper rule is 75/80, not 70/80. | Merging the team's report draft, which defines misses on the frames the Percipient was asked about; the agent then checked the paper's wording. | The runner records the perception-call steps (`inspected_steps`, backfilled for the 80 episodes from the event logs). The report computes the paper rule on them and keeps the every-frame variant; unit test. |

Infrastructure problems the agent diagnosed correctly:
- OpenRouter reports a malformed key as 401 "Missing Authentication header"; a key check before launch was added (`31d1f14`).
- MineDojo applies the start inventory over several ticks; the runner now waits until it is visible (`31d1f14`).

## 3. What was diagnosed or checked by hand, and how the result was verified

**By the owner**
- Checked the oracle's answers against pilot frames on W&B; they matched.
- Caught F1 and F2 by comparing with the paper's rule and the shared specs.
- Defined "target found", the paper rule, and how deaths count.
- Adjudicated the review, and required each finding to be reproduced from raw data before the write-up changed.
- Asked whether "70/80" meant unfinished episodes. The answer (a success count, not a completion count) led to labelling every count with what it measures.
- Checked Finding 6 against what an oracle can show (F8) and supplied the replacement sentence.
- While merging the team's report draft, asked whether a timeout is a success or a failure. That led to checking the paper's exact wording and to F9.
- Stopped the no-turn shards and required the remaining run to be reproducible: launch scripts, exact commands and the stock `gt_stop` episodes committed.

**Checks run, and how strong each is**
1. **An independent judge.** The shared judge scores every step from simulator state. *Limit:* the oracle reads the same rays, so B = 0 is not an independent check of the oracle.
2. **The no-LLM `gt_stop` run** matches oracle_llm on 75/80 episodes. *Limit:* it uses the same worlds and the same Find, so it shows that the LLM loop changed little. It is not a second measurement.
3. **A prediction written down before the run finished** (37/80) matched exactly. *Limit:* episodes still running shared worlds with finished ones (F7).
4. **Regeneration from raw files.** `python eval/creative16_report.py result/creative16_oracle_llm/episodes --out <dir>` reproduces every table. A clean clone matched every count.
5. **Each failure type traced to evidence.** For the every-frame misses, the Percipient calls at steps 487 and 524 bracket the met frames 502–514. For E, the death line in each Minecraft log. For D, `missing_steps` in each JSON.
6. **The start-up turn, from data.** The bearing table was recomputed from `spawn_offsets`. A left turn fits: mobs in the mirrored window to the right were found 0/20 times. In all 9 start-frame disagreements, the animal was ahead of the agent at reset (bearing −32° to +48°) and the turn moved it out of view.
7. **The desert.** All 15 x-3 start frames show a sand desert, which confirms biome id 2.
8. **Night frames.** The 12 night stop frames are dark (median luminance 31/255, against 109 for day stop frames). The pig or tree is plainly visible in every distinct one inspected (7 trajectories).
9. **The oracle on real frames** (probe in `docs/oracle_percipient.md`). Pigs reported 19–38 blocks away were visible; biome ids 1 and 4 were confirmed.
10. **Unit tests.** 40 offline tests pass (17 oracle, 10 hookup, ablation and paper rule, 13 breakdown). *Limit:* the agent wrote them, so they show that the code does what the agent intended, not that the intention is right (F3).
11. **The independent review** found F6 and F7, which every earlier check had missed.

**Not verified:** whether the start-up turn *causes* the failures (the look-around run tests this), and the 70° field of view the oracle assumes.

## 4. How we judged the agent's work

| How the agent fails | The check a person had to apply | Caught |
|---|---|---|
| Makes tables look clean by quietly redefining terms | Ask for the formula, not the number; compare with a count you already know | F1, F3 |
| Fills gaps by inventing, not by looking things up | Ask where it is defined; keep one shared source; plan before code | F2, F5, F9 |
| States conclusions beyond what the design can show | Ask what the experiment could not rule out (an oracle gives a ceiling, not a cause) | F8 |
| Explains results without tracing the code that produced them | Ask what runs before measurement starts | F6 |
| Does not question its statistical assumptions | Ask what the independent unit is before trusting an error bar | F7 |
| Writes tests that confirm its own intention | Test against an outside spec or a case worked out by hand | F3 |
| Does not plan for how long a run lives | Check that each run finished, not only that it started | F4 |
| Self-review misses what it never looked at | Review with a session that shares no context, then reproduce that reviewer's claims too | F6, F7 |

None of these failures raised an error. Each output looked clean and plausible. Each was caught only when a person, or a separate check, compared it with something the agent had not produced itself.
