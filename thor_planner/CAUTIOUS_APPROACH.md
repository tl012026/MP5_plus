# Cautious Approach · 谨慎靠近

Cautious Approach（早期实验名 H2）保留 Gate、多轮 Active Q&A 和换视角复核。两次跨视角匹配都无法确认同一目标时，智能体在复核位置停下，避免继续前进让目标移出画面。停下仍有可能失败，尤其是目标还在 1.5 米以外时。

新入口是 [run_cautious_approach.py](construct/run_cautious_approach.py)。它与仓库原有入口独立，支持 `--policy cautious` 和 `--policy G` 两种策略。

[H2 冻结评测](experiments/h2_300/README.md) 收录全部 300 题的配置、初态、逐题结果和复核方法。历史 163 题成功 112 题，新增 137 题成功 78 题，合计 190/300（63.3%）。

## 运行一题

在仓库根目录执行。先按 [AI2-THOR 环境说明](make_construct_pkg/README.md) 准备模拟器，安装 OpenAI 兼容客户端。使用 Python 3.10 或更高版本。

```bash
python -m pip install -r thor_planner/make_construct_pkg/requirements.txt openai
python thor_planner/construct/run_cautious_approach.py --help
```

运行前在环境中设置 `DASHSCOPE_API_KEY`。如需其他百炼区域，请设置相应的 `DASHSCOPE_BASE_URL`。项目已有的 `VLM_API_KEY` 和 `VLM_BASE_URL` 优先。以下命令会发送模拟器图像与任务文本，并产生模型调用费用。请将输出写入全新目录。

```bash
python thor_planner/construct/run_cautious_approach.py \
  --room bathroom --level 1 --seed 4000000 \
  --policy cautious --output /tmp/mp5-cautious-4000000
```

运行 G 对照时保持房间、难度和种子不变，将策略改为 `--policy G`，另选输出目录。构造失败时程序会退出，保留原种子供排查。比较两次运行前应核对实际场景、指令、起点和物体状态。这个命令用于单题在线运行，复现历史批次还需要原始任务清单、环境快照和模型记录。

- `trace.jsonl` 逐帧记录动作决策、触发票和对应图片。每行的动作是读取该帧后作出的决定。
- `decision.json` 包含策略、停止步、停止原因和局部动作。局部动作的数值为转角，正数向右，负数向左，`null` 为前进 0.25 米。
- `result.json` 另含任务、起点和环境评分。成功要求停止时目标至少可见 100 像素，且真实距离不超过 1.5 米。控制器只访问画面、指令、位姿、动作反馈和可达位置。

## 三个模块

1. **感知**　[Percipient](construct/approach_vision.py) 调用已有的 [verify_gated_active](construct/verifiers.py)。Gate 初筛类别和大致距离。通过后，提问器依据完整指令和已收集的回答继续提问，视觉模型逐轮看图作答。未改变原问答提示词。模型为 Qwen3-VL-Plus，温度为 0，关闭思考模式。
2. **记忆**　[TargetMemory](construct/cautious_approach.py) 保存最近一次通过核验的帧。两帧编号相差小于 10 才满足 2/10。双票触发局部决策，恢复探索后清空旧票。两票本身不保证同一实例。
3. **规划**　[Planner](construct/cautious_approach.py) 在探索、靠近和停止之间切换。首次双票时，若最近的有效类别深度估计超过 2.25 米，会放弃该次靠近。距离筛选与首次前进受阻共用一次恢复机会。2.25 米只控制重试，成功线仍为 1.5 米。

### Frontier Gain 如何选位置

[Frontier Gain](construct/frontier_gain.py) 在 0.25 米可达网格上搜索路径。候选扫描点的得分为新增覆盖权重除以移动、转向和扫描的总动作数。边界格权重为 2，其他格为 1。每次扫描包括 9 次 36° 转向。先考虑三格内连通的未覆盖区域，再补扫两格内的边界空缺。移动受阻时封闭相应边并重新选路。

### 何时靠近，何时停止

- 两帧水平位移小于 0.08 米且朝向差小于 60° 时，转到两帧朝向的中点。
- 其他情况下匹配两张图中的同一目标，并结合位姿检查目标方位是否一致。第一次匹配失败时，先小幅转向，再比较触发帧与转向后的新图。两种策略都执行这次复核。
- **唯一策略差异**　第二次匹配仍不可靠时，G 转回原朝向并尝试前进。Cautious Approach 在复核位置停止，原因记录为 `conflict`。缺框、格式异常、身份不确定或几何不一致都可能触发此分支。
- 可靠对齐后最多前进两步。第一步后用前后画面检查目标框外移趋势，必要时提前制动。探索和局部动作共享 300 步预算，起始画面计作第 1 步。

## 历史配对结果

每个对照使用相同的模型回答与实际动作前缀。提前停止的策略只计分到自身停止位置。表中为历史回放结果。

| 任务集 | G | Cautious Approach | 救回 | 损失 |
| --- | ---: | ---: | ---: | ---: |
| D99 | 67/99 | 66/99 | 0 | 1 |
| V33 可配对部分 | 22/31 | 23/31 | 1 | 0 |
| W33 | 21/33 | 23/33 | 2 | 0 |
| 合计 | 110/163 | 112/163 | 3 | 1 |

V33 缺少编号 13 和 28 的历史分支。W33 的错误案例参与了策略设计。合计净增 2 题，尚不能据此断言在新场景中稳定提升。W33 的同批消融中，多轮问答双票原地停成功 13 题，加入局部靠近成功 19 题，再加入受阻和距离恢复成功 21 题。

## 离线测试

下面的测试使用模拟客户端和模拟场景，无需 API 密钥或 AI2-THOR。

```bash
python -m pytest -q thor_planner/construct/tests/test_cautious_approach.py \
  thor_planner/construct/tests/test_frontier_gain.py
```
