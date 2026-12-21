# H2 历史对照

这些表来自不同阶段。用种子、场景与指令核对任务身份。W33 与初期重建 33 题是不同样本。历史结果包括真实轨迹前缀的截断回放和恢复场景后执行的新动作。

| 数据 | 比较范围 |
| --- | --- |
| [core_per_task.csv](core_per_task.csv) | 163 道配对题，G、H0、H1、H2 依次成功 110、107、106、112 题。H2 对 G 救回 3 题、损失 1 题 |
| [trio_w33.csv](trio_w33.csv) | W33 上 Gate 双票 3/33、完整多轮双票原地停 13/33、最多两步并在首步后复查的 S 19/33、G 21/33。H2 为 23/33，见上表。Gate 与完整核验的差异还包括指令信息 |
| [MP5_recovery.csv](MP5_recovery.csv) | S、R、F、RF 与 G 各阶段。R 允许首次受阻后恢复，F 允许距离过远后恢复，RF 合并，G 将 2 米阈值改为 2.25 米。只在双方都有结果的行内比较 |
| [MP5_Simple1.csv](MP5_Simple1.csv) | 去除目标框匹配与换视角复核等逻辑。历史配对 139 题、同设备补充 22 题、缺测 2 题，按 cohort 分开统计 |
| [MP5_Frontier_99.csv](MP5_Frontier_99.csv) | 99 题的路线覆盖，原 Frontier、Grid、Gain 的双视角覆盖为 83、94、95 题。覆盖指标不等于 SR |
| [MP5_C99.csv](MP5_C99.csv) 与 [MP5_D99_V33.csv](MP5_D99_V33.csv) | C99 与 D99 共用同一批 99 题。C1 为原 Frontier，C2 换 Gain，C3 加跨帧补票。D0 沿用 C2，D8 选择性补票。完整 V33 与后续可复原的 31 题需分开 |
| [trio_early.csv](trio_early.csv) 与 [MP5_decisions.csv](MP5_decisions.csv) | 重建 33 题。2/10 下 Sol 单帧直判 3/33、Sol 加多轮核验原地停 5/33、Plus 加多轮核验原地停 8/33 |
| [MP5_window_center.csv](MP5_window_center.csv)、[MP5_33_paired.csv](MP5_33_paired.csv)、[MP5_direction_33.csv](MP5_direction_33.csv) | 早期窗口、靠近时机和朝向对照。B5、B6 为同批探索性回放。44.8% 对应早期 2/4 的 29 题子集 |
| [route_coverage.csv](route_coverage.csv) | 仅保留参考批次与重建批次的轨迹覆盖合计，未发布他人的逐题记录 |

历史样本参与过策略选择。跨批次的 SR 差值不能用来证明某个模块的独立贡献。
