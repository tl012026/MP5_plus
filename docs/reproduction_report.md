# MP5 reproduction: context-dependent tasks

Team report draft (Introduction, Setup, Evaluation, Deviations), merged on 2026-12-21 with the Track A oracle results. Paper facts were checked against arXiv 2312.07472v4, and setup facts against the code. The changes to the draft are listed at the end.

## Introduction of MP5

**System overview.** MP5 [Qin et al., 2024] is an embodied agent for Minecraft that solves long-horizon, open-ended tasks by splitting the work across five cooperating modules. The Parser uses GPT-4 and an external knowledge memory (built from the Minecraft wiki, MineDojo crafting recipes and Reddit tips) to break a task into a sequence of sub-objectives. The Planner, also GPT-4, turns each sub-objective into an action sequence and re-plans when execution fails. The Performer is not a language model but an interface that converts planned actions into executable game commands. The Percipient is the system's eyes: it answers questions about the current first-person frame. The Patroller, a third GPT-4 instance, checks the outputs of the other modules and drives perception. The Planner also has an external memory (Performer Memory). It stores the sub-objective action sequences that succeeded, together with the situation in which they were planned, so they can be reused. Figure X summarizes how the modules interact.

The Percipient is built on MineLLM, a multimodal LLM trained by the authors for Minecraft. It pairs a frozen MineCLIP vision encoder with Vicuna-13B-v1.5, connected by a two-layer MLP alignment network and adapted with LoRA. It is trained on 50K Minecraft images, which ChatGPT turned into 500K image–text instruction-following examples.

**Active perception vs. global perception.** The key idea of MP5 is active perception. When the Performer reaches a point where the environment matters (for example, "is there a cow on grass in daylight?"), the Patroller does not ask for a full description of the scene. Instead, it asks the Percipient targeted questions one at a time, each conditioned on the answers so far, until every required element has been confirmed or ruled out. If something is still missing, it tells the Performer what is missing so exploration continues. The paper compares this with Fine-Grained Global Perception (G), a caption baseline. There, the vision model is prompted to describe the whole scene as comprehensively as possible, and the language model must decide from that caption alone. Active perception therefore focuses only on information relevant to the current goal, while the caption approach depends on the description happening to mention the right details.

**Context-dependent tasks and reported results.** To test perception, the paper defines 16 context-dependent tasks in four difficulty levels. The tasks are built from six kinds of information: objects, mobs, ecology (biome), time, weather and brightness. Difficulty grows with the number of elements that must be perceived at once, from a single element (Easy) to four to six elements (Complex). Each task is run for 50 episodes with a limit of 12,000 steps (10 minutes of game time), and episodes are judged manually. Table X reproduces the paper's main perception results. With MineLLM, active perception reaches 98.5 / 94.5 / 93.0 / 91.0% success on Easy / Mid / Hard / Complex tasks, while global perception drops to 90.0 / 82.5 / 77.5 / 67.5%. The same pattern holds when GPT-4V is the Percipient: 100.0 / 94.5 / 92.5 / 87.5% active vs. 97.5 / 85.0 / 75.0 / 60.0% global. The gap widens as tasks require more elements. The authors take this as evidence that goal-directed questioning matters most when the scene must satisfy many conditions at once.

## Reproduction of context-dependent tasks

**Setup.** We reproduce the context-dependent experiment of MP5 (Table 3) using the official MP5 code base on MineDojo. We extend it with a scripted scene protocol (creative16-v3), so that all conditions run on the same scenes and are judged the same way.
- MineDojo generates each world with the task's biome, start time and weather.
- After reset, the mobs the task names are summoned 4–8 blocks from the agent. Trees, grass and water are not placed; they come from the biome itself.
- The world difficulty is set to peaceful, so that hostile mobs cannot end an episode early for reasons unrelated to perception. Cactus damage still can.
- Each task is run with five seeds (9, 19, 29, 39, 49), giving 80 episodes per condition, and each episode is capped at 3,000 steps.
- A seed and a biome fix the terrain, so the 80 episodes come from 15 worlds, and the intervals below are bootstrapped over worlds.

All language-model roles (the Planner, the Patroller, and the question generator used in active perception) use GPT-4.1-mini at temperature 0, accessed through OpenRouter. There is no Parser: the released code does not include one, and its task files give the sub-objective directly, for example "Find a pig during the night time". We compare three Percipients, keeping everything else fixed:

- **Oracle (active):** answers each Patroller question from the simulator instead of the image, reading what the judge reads:
  - the creatures and blocks hit by rays cast through the frame (a 3×3 bundle per 14-pixel patch, 70° vertical field of view, up to 16 blocks, HUD excluded);
  - the biome id;
  - day or night from the sun brightness;
  - rain from the weather flag;
  - brightness from the light level.

  This gives an upper bound that isolates planning and questioning from visual errors.
- **Qwen3-VL Active:** Qwen3-VL-235B-A22B-Instruct answers the Patroller's targeted questions about the current frame, following MP5's active perception loop.
- **Qwen3-VL Caption:** the same model is asked once to describe the frame ("Could you describe this Minecraft image?", the released code's caption prompt). The Patroller must decide from this caption alone, corresponding to the paper's global perception baseline.

We use Qwen3-VL instead of MineLLM because the released MineLLM weights could not recognize basic scene properties in our tests (Section 3.2, Replacing MineLLM).

**Evaluation.** Instead of the manual judgment used in the paper, we judge every episode automatically from the simulator's state. A frame satisfies the task when the target, and any object it must be near, are in view, and the biome, time, weather and brightness conditions hold. Each episode falls into one of five categories:
- (A) stopped on a frame that satisfies the task;
- (B) stopped on a frame that does not;
- (C) timed out after a frame the Percipient was asked about satisfied the task;
- (D) timed out, and no frame the Percipient was asked about satisfied the task;
- (E) died.

Episodes with runtime or API errors were rerun; deaths were not. Our main metric is **target found** = A / N, where N includes all five categories.

To compare with the paper, we also report a **paper-rule** success rate. Sec. 4.1 of the paper counts exactly two cases as failures: "1) There is an observation that meets all the conditions, but the agent does not end the task; 2) The last observation does not meet all the conditions, yet the agent ends the task". Every other episode is a success. The paper checks "each observation of active perception", so the observations are the frames the Percipient was queried on: one round of questions roughly every 37 steps during Find. The paper rule is therefore (A + D) / N. A timeout counts as a success unless a frame the Percipient was asked about already satisfied the task. The paper's rule for these tasks does not mention deaths. We count them as failures, as the paper does for its process-dependent tasks.

**Deviations from the paper.**

| | MP5 paper | Ours |
|---|---|---|
| Percipient | MineLLM, GPT-4V, LLaVA-1.5 | Oracle, Qwen3-VL-235B |
| Planner / Patroller | GPT-4 | GPT-4.1-mini, temperature 0 |
| Parser | GPT-4 | none in the released code; the task file gives the sub-objective |
| Episodes per task | 50 | 5 (80 episodes from 15 worlds) |
| Step limit | 12,000 | 3,000 |
| Scene | predetermined (details not released) | creative16-v3: MineDojo biome, time and weather; task mobs summoned 4–8 blocks away; peaceful |
| Judging | manual | automatic, from simulator state |
| Metric | success rate (two failure cases) | target found, plus the paper rule |
| Deaths | not addressed for these tasks | failure |

**Results.**

Table X. Success on the 16 context-dependent tasks, in % (episodes in brackets). Paper rows: MP5 Table 3.

| Percipient | Metric | Easy | Mid | Hard | Complex | All |
|---|---|---|---|---|---|---|
| MineLLM, active (paper) | paper rule | 98.5 | 94.5 | 93.0 | 91.0 | |
| MineLLM, global (paper) | paper rule | 90.0 | 82.5 | 77.5 | 67.5 | |
| GPT-4V, active (paper) | paper rule | 100.0 | 94.5 | 92.5 | 87.5 | |
| GPT-4V, global (paper) | paper rule | 97.5 | 85.0 | 75.0 | 60.0 | |
| Oracle, active | paper rule | 100.0 (20/20) | 90.0 (18/20) | 95.0 (19/20) | 90.0 (18/20) | 93.8 (75/80) |
| Oracle, active | target found | 70.0 (14/20) | 25.0 (5/20) | 55.0 (11/20) | 35.0 (7/20) | 46.3 (37/80) |
| Qwen3-VL, active | paper rule | | | | | |
| Qwen3-VL, active | target found | | | | | |
| Qwen3-VL, caption | paper rule | | | | | |
| Qwen3-VL, caption | target found | | | | | |

Oracle categories: A 37, B 0, C 0, D 38, E 5. The 95% intervals for target found, bootstrapped over worlds, are: Easy 58–86%, Mid 8–50%, Hard 32–78%, Complex 16–58%, all 32–64%.

*Oracle.*
- **Paper rule vs. target found.** Under the paper's rule the oracle scores 93.8%, within the range the paper reports for MineLLM (91.0–98.5% per level). Yet it reaches the target in only 46.3% of episodes.
- **Why the gap.** The oracle makes neither of the paper's two errors (B = 0, C = 0). Its only failures under the paper's rule are five deaths from cactus in the desert tasks, and all 38 timeouts count as successes.
- **Every frame vs. inspected frames.** Judging every frame instead of the inspected ones fails five more episodes (70/80). In the seed-19 plains world the pig was in view only at steps 502–514, between perception calls at steps 487 and 524.
- **Where the failures to find concentrate.** The released code turns the agent 90° left before Find starts. Find then walks straight ahead, turning only when blocked. Of the 55 episodes with a summoned mob, the oracle found 11 of the 14 whose mob was inside the view after the turn, and 1 of the other 41.
- **Levels.** The levels do not order difficulty under the oracle (70, 25, 55 and 35% target found). Biome, time and weather are read exactly and never failed. The only conditions ever unmet were the target itself (59 episodes), the object it must be near (21) and brightness (4). The level differences lie within the world-level intervals.

**Conclusions.**
- Even with perfect perception, MP5's controller caps target found at 46%; perception errors can only lower it further.
- The paper's rule does not measure finding. Its two failures are a wrong stop and a missed inspected frame, so a timeout in which the target never came into an inspected view passes. A perfect Percipient therefore scores 93.8% under it while finding the target in 46.3% of episodes.

## Changes from the team's draft

- **Scene.**
  - Biome, time and weather are MineDojo world settings, not commands (`lfnav/env/minedojo_env.py`).
  - Only the task's mobs are summoned: 4–8 blocks away at the `easy` difficulty in `configs/lfnav/difficulty.yaml`.
  - Trees, grass and water are the biome's own.
  - Peaceful difficulty does not stop cactus deaths.
- **Oracle.** It reads the judge's image-aligned rays (16 blocks, 70° vertical field of view). "Radius 5" and "±60°, 10 blocks" are MP5's voxels and lidar, which the creative16 oracle does not use (`MP5_agent/agent/utils/ground_truth.py`, `docs/oracle_percipient.md`).
- **Parser.** The released code (`806ef30`) has no Parser; its creative task files give the sub-objective. A row was added to the deviations table.
- **Evaluation.**
  - The paper's two failure cases are now quoted from Sec. 4.1, and the observations are those of active perception.
  - The draft's wording ("fails only if ...") would have counted deaths as successes. Here E is a failure in both metrics.
- **Paper facts.**
  - The paper names five modules; Memory is the external memory of the Parser and the Planner.
  - "Fine-Grained Global Perception" is the paper's name for the caption baseline. The paper describes a special prompt for comprehensive captions; the released code asks "Could you describe this Minecraft image?".
  - MineLLM's training data is 50K images and 500K instruction examples.
  - The Table 3 numbers match the paper.
- **Results and Conclusions.** The oracle rows and findings were added. The numbers come from `result/creative16_oracle_llm/` (`creative16_report.md`, regenerated by `eval/creative16_report.py`).
