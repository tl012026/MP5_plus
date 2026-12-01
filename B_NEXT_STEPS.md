# B integration status

## Completed
- Fixed bounded Patroller retries and caller-relative task paths.
- Configured OpenRouter chat and embeddings.
- Added a process-task Parser with external structured knowledge, dependency/material validation, and at most one feedback repair.
- Parser knowledge currently covers the wood crafting chain; it is not the original paper's Knowledge Memory RAG.
- Original HPC working copy passed real chat, embeddings, and Chroma smoke tests.
- Original HPC working copy passed online Parser generation followed by live-model execution in a simulated game: 5 subgoals, 13 simulated actions, final wooden pickaxe obtained.
- After migration onto the team's reproduce_MP5 branch: 17 Parser tests, 5 Patroller tests, simulator self-test, and offline B pipeline tests passed.

## Test boundaries
- Offline pipeline tests use mocked model replies and vector storage.
- test_live_b.py uses real model/embedding calls but simulated game and perception.
- Real MineLLM, MineDojo execution, and real failure recovery have not yet been verified by B.
- API smoke tests and live-model tests were not rerun after migration.
- API keys must be supplied through environment variables, never committed.

## Next integration steps
1. A: provide the MineLLM startup command, reachable endpoint, and a successful image-question-response example.
2. C: provide the validated MineDojo environment/container, launch commands, observation format, and action test results. (See "C: MineDojo environment" below, 2026-12-01.)
3. Verify real screenshot -> MineLLM inference.
4. Run a real wooden-pickaxe episode with the existing pre-decomposed JSON.
5. Repeat with Parser-generated JSON.
6. Extend knowledge, task coverage, failure recovery, and independent success evaluation.

## C: MineDojo environment (checked 2026-12-01)

**Real game with scripted models: passes end to end.** `craft_wooden_pickaxe.json`, seed 10001, `configs/openrouter.yaml` game settings, inside `minedojo.sif` under `xvfb-run`: `outcome=success`, wooden pickaxe in the final inventory, 1120 steps, about 2 minutes including the Minecraft launch. Two runs gave the same result.
- Real: MineDojo (Minecraft 1.11.2), `run_agent.run_episode`, `EnvWrapper`, the Planner/Patroller/Percipient/Memory/Performer code, `structured_actions` (`find`, `move_to`, `mine`, `craft`), and the MineLLM HTTP client (4 frames posted per run).
- Scripted by the harness (`minedojo_dryrun.py`): the replies of the three chat models (planner: `find`/`move_to`/`mine` or `craft`; patroller: inventory count; `find`: lidar oracle), the embeddings, and Chroma. MineLLM is `tools/fake_minellm_server.py`, and its answers are not used.

**Live models: not passed yet.** The only live attempt (2026-12-01 19:46) started MineDojo, then failed at the first planner call with OpenRouter 401 `Missing Authentication header`. OpenRouter sends that message when the key does not start with `sk-` (quotes, a leading space, `OPENAI_API_KEY=...`, a placeholder). Export the bare `sk-or-...` value. Real MineLLM has not run against MineDojo yet (A).

**Observation and actions** (smoke test through the agent's own env factory):
- Action space `MultiDiscrete([3, 3, 4, 25, 25, 8, 244, 36])`, no-op `[0, 0, 0, 12, 12, 0, 0, 0]`. One camera bin is 15°; pitch bin +1 looks 15° further down. Forward moves the agent, jump peaks at +1.25 blocks, and looking down + attack dug from y 70 to 63 and added dirt. Crafting planks, sticks, a crafting table, and a wooden pickaxe works in the episodes above.
- `rgb` uint8 (3, 512, 820); `inventory` (36 slots) and `equipment` (6) with name, quantity, variant, durability; `life_stats`; `location_stats` (pos, yaw, pitch, biome_id, ...); `voxels` 11×11×11; `rays` 576 lidar rays with block and entity names and distances; also `masks`, `delta_inv`, `nearby_tools`, `damage_source`.
- Names: tree blocks are `wood` and `leaves`, but the inventory item is `log`. Ground blocks are `grass block`, `dirt`, `stone`.
- Reset takes 82 s, including the Gradle build of Minecraft. No-op stepping runs at 19 steps/s on a CPU node.

**Changes (2026-12-01)**
- `run_agent.py`: MineDojo applies `set_inventory` over several ticks, so the first observation could show part of the start inventory (coal 3 of 6, which reached the first planner prompt). The episode now steps no-ops (at most 40, not counted in `max_steps`) until the configured start inventory is visible.
- `slurm/integration_episode.sh`: checks the key's shape and calls `GET /api/v1/key` before launching Minecraft, so a bad key fails in seconds.
- `tools/test_task_parser.py`: the unknown-item test used `diamond`, which `6cee72d` added to `knowledge/process.json`; it now uses `elytra`.
- In a long-lived interactive session, set `GRADLE_OPTS="-Dorg.gradle.daemon=false"`; see Troubleshooting in `Minedojo environment/SETUP_MINEDOJO.md`.
- Passing: `validate_tasks` (23 files), `test_offline`, `test_task_parser` (17; needs the MineDojo image for `langchain`), `test_patroller` (5), `test_b_pipeline`, `lfnav`, `minedreamer_bridge` (15).
- `minedreamer_bridge` stays off the integration path; the reasons are in its README.

**Evidence (HPC, not in Git; `/scratch/jl16678` is readable only by its owner)**
- Episode with the fixes: `/scratch/jl16678/mp5_runs/minedojo_check/dryrun_20261201_212232/`: `agent_stdout.log`, `dryrun_result.json`, `episode.events.jsonl`, `episode/logs/agent.log`, `episode/images/`, `fake_minellm_frames/`. Same result in `dryrun_20261201_210522/`.
- Smoke test: `/scratch/jl16678/mp5_runs/minedojo_check/smoke_20261201_193902/`: `obs_format.json`, `action_tests.json`, `smoke.log`, frames.
- Live attempt (401): `/scratch/jl16678/mp5_runs/integration_test/summary_local_20261201_194600.md`.
- Minecraft's own log: `MP5_agent/agent/logs/mc_<n>.log`.
- Rerun with scripted models: `bash /scratch/jl16678/mp5_runs/minedojo_check/run_dryrun.sh`. Live: export the key, then `bash /scratch/jl16678/run_integration_local.sh` (OOD session; it sets `MP5_ROOT`, `SIF`, `ENV_FILE`, and `RESULTS_ROOT` for this account). The batch version, `slurm/integration_rehearsal_cpu.sbatch`, has A's `#SBATCH` log paths and an `MP5_ROOT` default of `$HOME/MP5_plus`, so override those when submitting from another account.

## Historical HPC evidence (not included in Git)
- Parser: logs/parser/20261114-232737-039097/
- Live B: logs/live_b/20261114-232941-444214/
