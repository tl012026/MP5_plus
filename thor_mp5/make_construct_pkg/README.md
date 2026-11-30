# 条件式目标任务生成器

## 文件
- `make_construct.py`：生成任务（必需）
- `requirements.txt`：Python 依赖（必需）
- `run_api.py`、`score_construct.py`：可选，用 OpenRouter 上的 Qwen3-VL-8B 答题并打分（需自备 OpenRouter key）

## 环境
- Python 3.10（3.10–3.12 应该都可以），`pip install -r requirements.txt`
- 第一次运行会自动下载 AI2-THOR 的 Unity 程序，约 1 GB，放在 `~/.ai2thor/`
- **Mac**：直接能跑。Apple Silicon（M 系列）上用的是 Intel 版程序，需要已装 Rosetta
- **有显示器的 Linux / Windows**：直接能跑
- **没有显示器的 Linux 服务器（要有 GPU）**：运行前设 `export THOR_PLATFORM=CloudRendering`

## 运行
```
python make_construct.py <每档任务数> <输出目录> <随机种子>
# 例：python make_construct.py 30 construct_seed202 202
```
- **每批必须用不同的随机种子**。种子相同会生成完全相同的任务；默认种子 20261130 已经用过了。
- 每档任务数 30 大约要跑几个小时，L4 最慢，可能做不满（上限是每档任务数 × 40 次尝试）。
- Unity 偶尔会超时，程序会自动重启并继续，不用管。如果中途被打断，重新运行会从头生成，所以最好换一个输出目录。

## 输出
- `<输出目录>/images/`：原图、目标被隐藏的图、关灯图，以及 F1（编号框）和 F2（单框）的标注图
- `<输出目录>/questions.jsonl`：每行一道题，字段有 `id`、`task`（F1_select / F2_verify / F3_exist）、`image`、`question`、`answer`、`meta`（档位、条件、目标类型、编号顺序等）
- `<输出目录>/tasks.jsonl`：每行一个任务，记录场景、各物体的位置和状态、相机视角，可用来复现场景

## 可选：用 Qwen 答题
```
export OPENROUTER_API_KEY=...
python run_api.py --questions <输出目录>/questions.jsonl --out results/preds.jsonl
python score_construct.py <输出目录>/questions.jsonl results/preds.jsonl
```
