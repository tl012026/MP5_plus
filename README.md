# MP5_plus: Revisiting MP5 for Object Search in Minecraft and AI2-THOR

This repository holds the code, configurations and frozen results for our Computer Vision course project (Agent Track). We start from [MP5](https://arxiv.org/abs/2312.07472) (Qin et al., CVPR 2024), a Minecraft agent that checks its progress by asking a visual model a sequence of questions, and study how this active perception transfers to object search.

The project has three parts:

1. **Minecraft.** We rerun MP5's 16 context-dependent tasks on shared scripted scenes and replace the visual answerer with an oracle that reads the simulator state. Even with perfect answers, the agent times out in 38 of 80 episodes without ever submitting a qualifying view.
2. **Preliminary observations in AI2-THOR.** On 33 recorded routes, we compare a fixed checklist with MP5-style active questioning, add a visual gate, test a depth check based on predicted 3D boxes, and compare vision-language models.
3. **Indoor navigation (Cautious Approach, internally H2).** Coverage-based exploration (Frontier Gain), a visual gate, multi-turn verification, Target Memory, a short local approach and one recovery. On 300 AI2-THOR tasks it succeeds in **190 (63.3%)**, against 45 (15.0%) for a single-pass visual judge with the same model and exploration.

[Indoor evaluation](thor_planner/experiments/indoor_300/) · [Main results](thor_planner/experiments/indoor_300/summary.csv) · [Component ablations](thor_planner/experiments/indoor_300/comparisons.csv) · [Run the policies](thor_planner/experiments/indoor_300/scripts/)

![Cautious Approach. Frontier Gain explores the room. The Percipient verifies a candidate and the planner uses two accepted observations to guide the final approach.](thor_planner/experiments/indoor_300/assets/framework.svg)

## Branches

Each part of the project was developed on its own branch. `master` is the integration branch.

| Branch | Report section | What it contains |
| --- | --- | --- |
| `master` | All | Integration branch for the Minecraft oracle study, Cautious Approach, and the 300-task comparison with the direct baseline and six ablations. The 33-route replay code is on `feat/thor-planner`. |
| `reproduce_MP5` | Background | Reproduction setup for the original MP5 loop: MineDojo environment, MineLLM service helpers and pinned weights (`models.lock.json`), OpenRouter clients, a process-task Parser, and an experimental MineDreamer performer bridge (`minedreamer_bridge/`, kept off the main path). |
| `integration/b-parser-memory` | Background | Built on `reproduce_MP5`. Adds a batch Parser runner and report, and a multi-episode integration job that starts one MineLLM server per job. |
| `context-tasks` | III | Built on `integration/b-parser-memory`. Runs MP5's Table 3 context-dependent tasks through the original pipeline: task settings (`configs/context_tasks.json`), a pinned MineLLM caption checkpoint, peaceful difficulty, environment checks, a judging page, and report and rerun tools (`slurm/submit_table3.sh`, `tools/table3_report.py`). |
| `feat/mp5-creative16-hookup` | III | MP5 on the shared `creative16-v3` scenes: scene hookup, the oracle Percipient, a per-step judge, a no-LLM `gt_stop` reference, the start-up turn ablation, launch scripts, and results (`result/creative16_oracle_llm/`, `result/creative16_gt_stop/`). The report cites revision `7acd4e4`. |
| `feat/thor-gated-boundary-reset` | IV | AI2-THOR task construction and the first online controller. `thor_mp5/` holds the conditional task generator, scene building, the fixed-checklist (B) and active-questioning (C) verifiers, and a gated verifier with a boundary approach and batch evaluation. |
| `feat/thor-planner` | IV-C | The preliminary observations. `thor_planner/` records frontier routes once and judges the same frames offline, with the gate, B and C, red-box localization, the 3D-box depth check, run comparisons, and an OpenAI-compatible endpoint for GPT-6 Sol. It also keeps an earlier text-only planner experiment that was later removed. |
| `freeze/h2-300` | V, VI | Cautious Approach and Frontier Gain, frozen at revision `794fee0` with 300 matched task states, per-task outcomes, ablation data and an offline verification script. |

Lineage, oldest first:

```
reproduce_MP5 ── integration/b-parser-memory ── context-tasks

thor_mp5 task construction ── feat/thor-gated-boundary-reset
        │                        (its tree is copied into thor_planner/)
        └── feat/thor-planner ──(PR #2, 2026-12-05)── freeze/h2-300 ──(PR #3)──┐
                                                                               ├── feat/mp5-creative16-hookup ── master
                                     MP5 creative16 oracle work ───────────────┘
```

`feat/thor-planner` kept going after PR #2. Its offline study commits (2026-12-06 to 2026-12-10) are only on that branch.

New experiments should start a new branch and a new result directory, so the frozen snapshots stay comparable.

## Repository structure (`master`)

```
MP5_agent/agent/              original MP5 loop: Planner, Patroller, Percipient, Performer, memory
  tasks/{creative,process}/   pre-decomposed task files
  utils/ground_truth.py       oracle answers read from simulator rays and stats
Minedojo environment/         MineDojo image setup and smoke test (SETUP_MINEDOJO.md)
configs/                      run configs (code_default.yaml, strict.yaml, openrouter.yaml, seeds)
benchmark/creative16/         shared protocol for the 16 creative find-tasks: manifest, result schema
eval/                         batch runners, creative16 runner, report, breakdown, ablation, W&B upload
result/
  creative16_oracle_llm/      oracle Percipient run: 80 episodes, summary, report
  creative16_gt_stop/         no-LLM reference run that stops at the first qualifying frame
slurm/                        job templates; slurm/creative16/ holds the creative16 launch scripts
docs/oracle_percipient.md     what the oracle reports and how to run it
tools/                        task validation and offline tests
thor_mp5/                     AI2-THOR task construction and verifiers
thor_planner/                 AI2-THOR navigation
  construct/                  Cautious Approach, Frontier Gain, verifiers, single-task entry point
  prompts/                    gate, active questioning and checklist prompts
  make_construct_pkg/         conditional task generator and its environment notes
  experiments/h2_300/         300 task definitions, initial states, full model and earlier experiments
  experiments/indoor_300/     direct baseline, six ablations, paired estimates and policy runners
  CAUTIOUS_APPROACH.md        controller description and run instructions
Image/                        figures from the original MP5 project
```

On `feat/thor-planner`, `thor_planner/construct/` additionally holds the offline study scripts: `record_trajectories.py`, `infer_offline.py`, `judge_offline.py`, `localize_recall.py`, `analyse_boxes.py`, `render_masks.py`, `depth_filter.py` and `compare_runs.py`.

## Report sections and code

| Report section | Branch | Where to look |
| --- | --- | --- |
| III. Minecraft with an oracle Percipient | `feat/mp5-creative16-hookup` | `eval/run_creative16.py`, `MP5_agent/agent/utils/ground_truth.py`, `result/creative16_*` |
| III. MP5 Table 3 context tasks | `context-tasks` | `configs/context_tasks.json`, `slurm/submit_table3.sh`, `tools/table3_report.py` |
| IV-A, IV-B. Task design and scoring | `feat/thor-gated-boundary-reset` | `thor_mp5/make_construct_pkg/`, `thor_mp5/construct/` |
| IV-C. Preliminary observations | `feat/thor-planner` | `thor_planner/construct/judge_offline.py`, `depth_filter.py`, `compare_runs.py`, `thor_planner/prompts/` |
| V. Method | `freeze/h2-300` | `thor_planner/construct/cautious_approach.py`, `frontier_gain.py`, `approach_vision.py`, `verifiers.py` |
| VI. Indoor evaluation | `master` | [Baseline, full model and ablations](thor_planner/experiments/indoor_300/) · [Task states and full model records](thor_planner/experiments/h2_300/) |

## Quick start

### Verify the indoor evaluation offline

Run these commands from the repository root with Python 3.10 or later. Both use only the standard library.

```bash
python3 thor_planner/experiments/indoor_300/verify.py
```

This checks all 300 baseline decisions and 1,781 available task–ablation pairs, then recomputes the main results and paired comparisons. The full model scores **63.3%** and the baseline **15.0%**. They average 246.1 and 64.6 model requests per task, respectively, including cache hits. See [evaluation details](thor_planner/experiments/indoor_300/) for the denominators and confidence intervals.

To check the original task and controller archive separately, run

```bash
python3 thor_planner/experiments/h2_300/verify.py
```

This second check covers the original file digests, protocol, task manifest, initial states and full-model stop records.

### Run one AI2-THOR task

To run a specific task from the 300-task manifest, follow the [policy runner instructions](thor_planner/experiments/indoor_300/scripts/). The example below generates a task from a seed.

Set up the simulator as described in `thor_planner/make_construct_pkg/README.md` (on a headless GPU server, set `THOR_PLATFORM=CloudRendering`), then set `DASHSCOPE_API_KEY` in your environment. This calls Qwen3-VL-Plus and is billed.

```bash
python -m pip install -r thor_planner/make_construct_pkg/requirements.txt openai
python thor_planner/construct/run_cautious_approach.py \
  --room bathroom --level 1 --seed 4000000 \
  --policy cautious --output /tmp/mp5-cautious-4000000
```

Each run writes `trace.jsonl` (one decision per frame), `decision.json` (stop step, stop reason, local actions) and `result.json` (task, start pose and score). A task succeeds when the agent stops with at least 100 pixels of the target in view and within 1.5 m of it.

### Run MP5 with the oracle Percipient (no MineLLM, no GPU)

```bash
python3 eval/run_batch.py --config configs/openrouter.yaml \
  --tasks MP5_agent/agent/tasks/creative --seeds configs/seeds_example.txt \
  --out <output_dir> --answer-model oracle --answer-method active
```

`--answer-method caption` gives the caption-based baseline instead of active questioning. The creative16 runs in the report used `eval/run_creative16.py` through `slurm/creative16/run.sh`, as recorded in `slurm/creative16/LAUNCH.md`.

### Offline tests

```bash
python3 tools/validate_tasks.py && python3 tools/test_offline.py
```

## Environment and external assets

- **Minecraft:** Python 3.9 or later, JDK 8, Xvfb, [MineDojo](https://docs.minedojo.org/), and `MP5_agent/requirements.txt`. See `Minedojo environment/SETUP_MINEDOJO.md`.
- **MineLLM** (only for the original Percipient): code from [IranQin/LAMM](https://github.com/IranQin/LAMM), weights from [IranQin/MineLLM](https://huggingface.co/IranQin/MineLLM), Vicuna-13B-v1.5 and the MineCLIP image encoder. The server listens on port 25541.
- **AI2-THOR:** version 5.0. The first run downloads the Unity build (about 1 GB).
- **API keys** are read from environment variables (`OPENAI_API_KEY`, `OPENAI_BASE_URL`, `DASHSCOPE_API_KEY`, `VLM_API_KEY`, `VLM_BASE_URL`). Keys, weights, container images and cluster accounts are never committed. Fill in Slurm account and partition locally.

## Team

Yuxin He, Siyuan Liu, Wenjie Zhou, Junzhuo Lu and Yuchen Le, New York University.

## Citation

```bibtex
@inproceedings{qin2024mp5,
  title={MP5: A Multi-modal Open-ended Embodied System in Minecraft via Active Perception},
  author={Qin, Yiran and Zhou, Enshen and Liu, Qichang and Yin, Zhenfei and Sheng, Lu and Zhang, Ruimao and Qiao, Yu and Shao, Jing},
  booktitle={CVPR}, pages={16307--16316}, year={2024}
}
```
