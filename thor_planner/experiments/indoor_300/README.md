# Indoor object search in AI2-THOR

[Main results](summary.csv) · [Ablations and confidence intervals](comparisons.csv) · [Task manifest](../h2_300/manifest.json) · [Run a policy](scripts/) · [Controller](../../construct/cautious_approach.py)

Cautious Approach succeeded on **190 of 300 tasks (63.3%)**. The direct baseline succeeded on **45 (15.0%)**. Both use Qwen3-VL-Plus at temperature zero, Frontier Gain and a budget of 300 observations. The full system averaged 3.8 times as many model requests. The 48.3 percentage point difference measures the combined change in verification and navigation.

![The gate screens the current view. Two accepted observations trigger alignment and a short approach. Excess distance or a blocked first step can send the agent back to exploration once.](assets/framework.svg)

## Verify the published numbers

From the repository root, run the following with Python 3.10 or later. Verification uses the standard library, requires no simulator or API key and makes no network requests.

```bash
python3 thor_planner/experiments/indoor_300/verify.py
```

The script checks task identities and recorded endpoints, reconstructs the baseline's first qualifying pair of votes, and compares the two regenerated tables with the published CSVs. Add `--write` to regenerate those two files. The [runner](scripts/) supports fresh simulations separately.

## Main comparison

| Policy | Success | Far | Other | Empty | No stop | Mean views | Mean requests |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct baseline | 45 (15.0%) | 139 | 64 | 21 | 31 | 64.6 | 64.6 |
| Cautious Approach | 190 (63.3%) | 20 | 17 | 17 | 56 | 107.4 | 246.1 |

The baseline receives the original instruction and current RGB image. Two positive votes within ten observations cause an immediate stop. The full model uses a visual gate and multi-turn questions. Two accepted observations trigger local planning. The agent can take up to two 0.25 m steps and resume exploration once. Of the 139 tasks where the baseline stopped too far away, the full model succeeded on 103.

[Scoring](../../construct/run_live.py) requires a stop within 1.5 m of the target with at least 100 target pixels visible. For an unsuccessful stop, the nearest annotated object with at least 100 visible pixels determines the label. **Far** indicates the target, **Other** a distractor and **Empty** no qualifying object. **No stop** includes reaching the budget or exhausting the search locations. Views include the initial observation and local actions. Request counts include cache hits and do not measure billing.

## Component ablations

Each row changes the indicated part of the full policy. The last column compares success on the same tasks. A gain means only the full model succeeded, and a loss means only the variant succeeded.

| Change | Arm | Variant | Full on matched tasks | Gains / losses | Paired gain in pp (95% CI) |
| --- | --- | ---: | ---: | ---: | ---: |
| Original nearest-unseen planner | `frontier` | 133/295 (45.1%) | 186/295 | 75 / 22 | 18.0 (11.9–23.9) |
| Single judgment after the gate | `noqa` | 124/295 (42.0%) | 187/295 | 90 / 27 | 21.4 (14.0–28.7) |
| One vote, then a 12° turn for alignment | `one` | 150/291 (51.5%) | 183/291 | 63 / 30 | 11.3 (4.0–18.5) |
| Without local approach | `noapproach` | 123/300 (41.0%) | 190/300 | 76 / 9 | 22.3 (16.0–28.8) |
| Without recovery | `norecovery` | 170/300 (56.7%) | 190/300 | 27 / 7 | 6.7 (2.6–10.7) |
| Without local approach or recovery | `stop` | 109/300 (36.3%) | 190/300 | 91 / 10 | 27.0 (19.8–34.3) |

Of 1,800 possible task–variant pairs, 1,781 have valid records. The three incomplete rows lack 5, 5 and 9 records across 13 distinct tasks. Each comparison excludes only its own missing records. The [verifier](verify.py) lists their indices. Confidence intervals come from 10,000 paired bootstrap draws over scenes, retaining all matched tasks in each sampled scene.

In [comparisons.csv](comparisons.csv), `paired_delta_pp` uses unrounded rates over matched tasks. For readers comparing the displayed rates, `display_drop_pp` subtracts each displayed variant rate from 63.3%. For example, the single-judgment row gives 21.3 points by subtraction and 21.4 points on its 295 matched tasks.

**Local motion.** With recovery disabled, `stop` and `norecovery` have identical confirmation steps on 250 tasks. Neither confirms a target on the other 50. The approach turns 40 distant stops and 25 distractor stops into successes and loses four previous successes, for a net gain of 61.

**Recovery.** Comparing `norecovery` with the full model gives 20 additional successes overall. Restarts after a depth estimate above 2.25 m contribute 21 gains and two losses. Restarts after a blocked first step contribute six gains and five losses. The `noapproach` policy retains the depth trigger.

## Data and scope

- [Task definitions](../h2_300/manifest.json), [initial states](../h2_300/states.jsonl) and [full results](../h2_300/final.json) share a zero-based row index. The full policy is stored as `H2` in the original archive. Each task has a distinct seed and starting-state digest. The 300 tasks span 111 scenes. The first 163 informed design choices and 137 were added later. The combined evaluation includes both groups.
- [Baseline records](data/direct_300.csv) contain task identity, the indices of positive votes, the first triggering pair and the final outcome. The source field distinguishes archived images, image hashes, trajectory continuations and re-rendered observations.
- [Ablation records](data/ablations.csv) contain one row per available `(index, arm)`. Join with the manifest by `index` and verify the `initial` digest. `elapsed` counts observations, `stop` is blank for no stop, and `pair` lists the final confirmation steps, numbered from one. Branch `S` means no restart, `F` means a depth-triggered restart and `R` means a restart after a blocked step.
- The evaluation reused identical requests within a task. `derived` marks 880 endpoints scored from recorded trajectories. The other 901 are labeled `executed` and can include replay or simulation. A changed action can change subsequent images. The offline check verifies saved decisions and counts. Re-rendering images and querying a hosted model can produce different results.

The [earlier archive](../h2_300/) preserves the original model evaluation and exploratory ablations. Use the files in this directory for the final baseline and component comparisons.
