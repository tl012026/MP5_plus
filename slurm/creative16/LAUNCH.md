# creative16 launches (as run)

Every command below ran from `/scratch/jl16678/mp5_runs/creative16`, on branch `feat/mp5-creative16-hookup`. The commands are copied from the session transcripts.
- [`run.sh`](run.sh) starts one Singularity worker per shard, and each worker runs `eval/run_creative16.py --skip-done`.
- [`mp5_env.sh`](mp5_env.sh) is the environment file `run.sh` sources inside the container, a copy of `/scratch/jl16678/mp5_env.sh`. The API key stays outside the repo, in `~/.mp5_openai.env`.
- [`chain_llm.sh`](chain_llm.sh) and [`supervise_ablation.sh`](supervise_ablation.sh) are the helper scripts exactly as they ran.
- The first two runs ran as background processes inside an interactive code-server Slurm job.

## Stock `gt_stop` (no LLM), 2026-12-10, code `a98c60d`–`74d3a0a`

```bash
nohup bash run.sh gt gt_stop 3 --max-steps 3000 > gt_stop.launch.log 2>&1 &                      # 06:07, replaced by:
SHARD_IDS="0 1" nohup bash run.sh gt gt_stop 4 --max-steps 3000 > gt_stop.launch01.log 2>&1 &     # 06:14
SHARD_IDS="2 3" nohup bash run.sh gt gt_stop 4 --max-steps 3000 > gt_stop.launch23.log 2>&1 &     # 14:41
```

## `oracle_llm`, code `74d3a0a`

```bash
# 2026-12-10 14:46-14:47 (shards 1-3 waited for free MineDojo slots via chain_llm.sh)
SHARD_IDS="0" nohup bash run.sh llm oracle_llm 4 --max-steps 3000 --answer-model oracle --answer-method active > oracle_llm.launch0.log 2>&1 &
nohup bash chain_llm.sh > chain_llm.log 2>&1 &
# 2026-12-18 23:40, resume after the code-server job ended at 54/80 (the 26 missing x-3/x-4 episodes)
bash run.sh llm oracle_llm 4 --max-steps 3000 --answer-model oracle --answer-method active \
  --tasks 1-3 1-4 2-3 2-4 3-3 3-4 4-3 4-4 > oracle_llm.resume1218.log 2>&1
```

## Start-up ablation (`gt` mode), 2026-12-21, code `0a9a4f5`

Three attempts inside the code-server job. None finished, and all were stopped. Only `gt_lookaround/1-3/9.json` and `gt_noturn/1-2/9.json` were written.

```bash
nohup bash run.sh gt gt_lookaround 3 --startup lookaround > gt_lookaround.launch.log 2>&1 &   # 20:52, died with the agent session
nohup bash run.sh gt gt_noturn 3 --startup noturn > gt_noturn.launch.log 2>&1 &               # 20:52, died with the agent session
setsid nohup bash run.sh gt gt_lookaround 3 --startup lookaround > gt_lookaround.launch.log 2>&1 < /dev/null & disown  # 21:08
setsid nohup bash run.sh gt gt_noturn 3 --startup noturn > gt_noturn.launch.log 2>&1 < /dev/null & disown              # 21:08
setsid nohup ./supervise_ablation.sh > supervise_ablation.log 2>&1 < /dev/null & disown                                # 21:09
```

Every shard of the 21:08 launch died on Minecraft start-up. Concurrent launches timed out on the shared Gradle cache lock (`$SCR/.gradle/caches/4.10.2/fileHashes`). The supervisor's restarts hit the same lock, and it was stopped at 21:14.

The no-turn run was dropped. The look-around run moves to its own batch job: [`../creative16_gt_ablation.sbatch`](../creative16_gt_ablation.sbatch). That job runs 6 shards started 90 s apart, each with its own Gradle home (`lfnav/env/gradle_home.sh`, `GRADLE_WORKER_COPIES=1`), and restarts any shard that exits before all its episodes have a JSON.

```bash
sbatch --account=csci_ga_2271-2026fa --partition=n2c48m24 \
  --export=ALL,STARTUP=lookaround,WORKERS=6,GAP=90 \
  /scratch/jl16678/cv_project_2026/MP5_plus-wt/hookup/slurm/creative16_gt_ablation.sbatch
```
