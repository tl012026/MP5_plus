# Fresh AI2-THOR runs

These scripts adapt the Direct and ablation policies to the public [Cautious Approach controller](../../../construct/cautious_approach.py). They use the same [300 task definitions](../../h2_300/manifest.json) and [saved states](../../h2_300/states.jsonl). Run the examples from the repository root with Python 3.10 or later.

## Offline checks

Both commands run without a model, a simulator or third-party packages. The first checks the two input files and all 300 task identities. The second exercises the eight policy settings with scripted responses.

```bash
scripts=thor_planner/experiments/indoor_300/scripts
python3 -B "$scripts/run.py" --check
python3 -B "$scripts/test_policies.py"
```

## Simulate one task

Follow the [simulator setup](../../../make_construct_pkg/README.md). Set `DASHSCOPE_API_KEY` in the environment. The default endpoint is DashScope in mainland China. Set `DASHSCOPE_BASE_URL` for a different compatible endpoint. Live runs send RGB images and text to the provider and incur charges.

```bash
python3 -m pip install -r thor_planner/make_construct_pkg/requirements.txt openai
python3 "$scripts/run.py" --index 0 --arm direct full --output ../indoor-task-000
```

`--index` is the zero-based row in the manifest (0–299). Each command needs a new output directory. Pass one or more policy names after `--arm`. The program reconstructs the same task for each policy, checks the saved initial state before evaluation and exits on a mismatch. If objects settled differently, it first tries restoring their saved poses. A failed reconstruction has no score.

| Name | Policy |
| --- | --- |
| `direct` | Baseline. Judge the full instruction and current RGB image in one request. Stop on two positive votes within ten observations. |
| `full` | Frontier Gain, gate, active questioning, two-vote confirmation, local approach and one recovery opportunity. |
| `frontier` | Replace Frontier Gain with the original nearest-unseen exploration policy. |
| `noqa` | Keep the gate and replace active questioning with the Direct prompt. Retain local approach and recovery. |
| `one` | Trigger on the first verified view. Turn 12° for the second alignment image without asking for another vote. |
| `noapproach` | Stop on confirmation, retaining the single recovery opportunity for depth above 2.25 m. No forward step can be blocked. |
| `norecovery` | Keep local approach and disable both recovery triggers. |
| `stop` | Keep the gate, active questioning and two-vote rule. Stop immediately on confirmation with both approach and recovery disabled. |

Each run uses Qwen3-VL-Plus at temperature zero with thinking disabled. The 300-observation budget counts the first view and local actions. Scoring uses the target mask and distance at the final stop. Success requires at least 100 visible target pixels and a distance of at most 1.5 m.

Each policy directory contains numbered JPEGs, a per-observation `trace.jsonl` and a `result.json` with the decision, score and request counts. `calls` includes repeated requests. `new_calls` counts newly cached responses for this policy. Identical requests share an in-memory cache across policies in one invocation for a single task. Provider retries can affect billing.

## Reproduction limits

The original evaluation reused recorded images and model replies when possible and resumed simulation for divergent actions. This portable runner renders every observation afresh and uses the public controller and [question prompts](../../../prompts/). It needs no private trajectories or scheduler. Even after state checks, rendered pixels and hosted model replies can change. Use the [published results](../) for the paper's exact counts, and keep fresh runs separate.
