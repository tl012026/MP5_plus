"""Sequential paired evaluation on Torch. Run as python -m construct.run_batch_eval."""

import argparse
import csv
import fcntl
import io
import json
import math
import os
import time
import traceback
from collections import Counter
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile, TemporaryDirectory
from types import SimpleNamespace

CONFIGS = {
    "gt": ("gt", 0), "fixed": ("fixed", 0), "active": ("active", 0),
    "gated_only": ("gated_active", 0), "gated_approach": ("gated_active", 1),
}
OUTCOMES = {"success", "false_stop", "no_stop", "stop_empty", "stop_far"}


def atomic_write(path, text):
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def save(path, record):
    atomic_write(path, json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def read(path):
    try:
        record = json.loads(path.read_text())
        return record if isinstance(record, dict) else {}
    except (FileNotFoundError, ValueError):
        return {}


def raw(root, seed, cfg):
    return root / "raw" / f"seed{seed}_{cfg}.json"


def valid(row, seed, cfg):
    return (isinstance(row.get("outcome"), str) and row["outcome"] in OUTCOMES and row.get("seed", seed) == seed
            and row.get("config", cfg) == cfg and row.get("status", "complete") == "complete")


def describe(sim, task, attempts):
    agent = sim.c.last_event.metadata["agent"]
    pose = dict(position=agent["position"], rotation=agent["rotation"],
                horizon=agent["cameraHorizon"], standing=agent.get("isStanding", True))
    ids = set(task["roles"].values())
    relevant = {}
    for obj in sim.objs:
        if obj["objectId"] in ids or obj["objectType"] == task["anchor"]:
            state = {k: obj.get(k) for k in ("position", "rotation", "isDirty", "isFilledWithLiquid",
                                              "fillLiquid", "isOpen", "isToggled")}
            state["parents"] = sorted(obj.get("parentReceptacles") or [])
            relevant[obj["objectId"]] = state
    return dict(scene=task["scene"], level=task["level"], task=task["task_text"], object_type=task["type"],
                kinds=task["kinds"], req=task["req"], anchor=task["anchor"], roles=task["roles"],
                spec=task["spec"], disabled=sorted(task["disabled"]), lights=task["lights"],
                start=pose, objects=relevant, generation_attempts=attempts)


def equivalent(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equivalent(a[k], b[k]) for k in a)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, abs_tol=0.005, rel_tol=0)
    return a == b


class TaskMismatch(RuntimeError):
    pass


class MeteredClient:
    """Forward requests and save the provider's reported usage, including before a later error."""
    def __init__(self, client, checkpoint):
        self.chat = SimpleNamespace(completions=self)
        self.remote_create = client.chat.completions.create
        self.checkpoint = checkpoint
        self.calls = self.failed = self.consecutive = 0
        self.prompt = self.completion = 0
        self.known = True

    def usage(self):
        return dict(completed_api_calls=self.calls, failed_sdk_calls=self.failed,
                    known_prompt_tokens=self.prompt, known_completion_tokens=self.completion,
                    response_usage_complete=self.known)

    def create(self, **kwargs):
        try:
            response = self.remote_create(**kwargs)
        except Exception as exc:
            self.failed += 1
            self.consecutive += 1
            self.checkpoint(self.usage())
            # complete() normally turns eight consecutive retryable failures into an empty answer.
            # Mark this episode as an API error and let the batch continue instead.
            if self.consecutive >= 8:
                raise RuntimeError("VLM retries exhausted") from exc
            raise
        self.consecutive = 0
        self.calls += 1
        usage = getattr(response, "usage", None)
        for field, dest in (("prompt_tokens", "prompt"), ("completion_tokens", "completion")):
            value = usage.get(field) if isinstance(usage, dict) else getattr(usage, field, None)
            if value is None:
                self.known = False
            else:
                setattr(self, dest, getattr(self, dest) + value)
        self.checkpoint(self.usage())
        return response


def close_sim(sim):
    if sim is not None:
        try:
            sim.c.stop()
        except Exception as exc:
            print("Controller cleanup:", type(exc).__name__, flush=True)


def generate(sim, seed, runner, mc):
    mc.rng.seed(seed)
    return runner.prepare(sim, mc, 2)


def run_seed(root, seeds, seed, model, runner, mc):
    pending = [cfg for cfg in CONFIGS if not valid(read(raw(root, seed, cfg)), seed, cfg)]
    if not pending:
        print(f"seed={seed} cached 5/5", flush=True)
        return
    task_path = root / "tasks" / f"seed{seed}.json"
    expected = read(task_path)
    sim = task = reach = attempts = None
    try:
        for cfg in pending:
            path = raw(root, seed, cfg)
            old = read(path)
            history = list(old.get("prior_attempts", []))
            if old:
                history.append({k: old.get(k) for k in ("status", "job_id", "attempt_usage", "error")})
            verifier, approach = CONFIGS[cfg]
            base = dict(seed=seed, config=cfg, verifier=verifier, approach_steps_cfg=approach,
                        job_id=os.getenv("SLURM_JOB_ID"), model=model if verifier != "gt" else None,
                        prior_attempts=history)
            started = time.monotonic()
            meter = None

            def checkpoint(usage):
                save(path, dict(base, status="running", attempt_usage=usage))

            try:
                checkpoint({})
                if sim is None:
                    sim = mc.Sim()
                if task is None:
                    task, reach, attempts = generate(sim, seed, runner, mc)
                    current = describe(sim, task, attempts)
                    if not expected:
                        expected = current
                        save(task_path, expected)
                else:
                    sim.step("Teleport", **expected["start"], raise_for_failure=True)
                    current = describe(sim, task, attempts)
                if not equivalent(current, expected):
                    task, reach, attempts = generate(sim, seed, runner, mc)
                    current = describe(sim, task, attempts)
                    if not equivalent(current, expected):
                        fields = [k for k in expected if not equivalent(current.get(k), expected[k])]
                        raise TaskMismatch("Initial task mismatch: " + ", ".join(fields))
                for key in ("task", "scene", "level", "object_type", "kinds", "generation_attempts"):
                    base[key] = expected[key]
                stats = dict(approach_moves=0, approach_attempts=0)
                args = SimpleNamespace(verifier=verifier, model=model, approach_steps=approach,
                                       confirm_k=2, confirm_window=4, max_steps=300)
                if verifier != "gt":
                    meter = MeteredClient(runner.dashscope_client(), checkpoint)
                events = (runner.approach_observations(sim.c, reach, stats) if approach
                          else runner.observations(sim.c, reach))
                with TemporaryDirectory(prefix="thor-batch-") as tmp:
                    result = runner.evaluate(events, task, args, Path(tmp) / "frame.jpg", meter)
                usage = meter.usage() if meter else dict(completed_api_calls=0, failed_sdk_calls=0,
                    known_prompt_tokens=0, known_completion_tokens=0, response_usage_complete=True)
                if result["api_calls"] != usage["completed_api_calls"]:
                    raise RuntimeError("Incomplete VLM response accounting")
                total = usage["known_prompt_tokens"] + usage["known_completion_tokens"]
                if usage["response_usage_complete"] and result["total_tokens"] != total:
                    raise RuntimeError("Inconsistent token accounting")
                record = {**base, **result, **stats, "status": "complete", "attempt_usage": usage,
                          "confirm_k": 2, "confirm_window": 4}
            except Exception as exc:
                cause = exc.__cause__ or exc
                error = dict(error_type=type(exc).__name__, cause_type=type(cause).__name__,
                             http_status=getattr(cause, "status_code", None))
                error["stack"] = [f"{Path(f.filename).name}:{f.lineno} in {f.name}"
                                  for f in traceback.extract_tb(exc.__traceback__)[-5:]]
                if isinstance(exc, TaskMismatch):
                    error["detail"] = str(exc)
                record = dict(base, status="error", outcome=None, error=error,
                              attempt_usage=meter.usage() if meter else {})
                close_sim(sim)
                sim = task = None
            record["elapsed_s"] = round(time.monotonic() - started, 2)
            save(path, record)
            print(seed, cfg, record["status"], record.get("scene"), record.get("outcome"),
                  record.get("steps"), record.get("total_tokens"), record.get("error"), flush=True)
            summarize(root, seeds)
    finally:
        close_sim(sim)

def mean_field(records, key):
    values = [row[key] for row in records if row.get(key) is not None]
    return mean(values) if values else None


def format_metric(value, percent=False):
    if value is None:
        return "—"
    return f"{value:.1%}" if percent else f"{value:.2f}"


def config_metrics(config, rows):
    data = {}
    errors = incomplete = 0
    for seed, group in rows.items():
        row = group[config]
        if valid(row, seed, config):
            data[seed] = row
        elif row.get("status") == "error":
            errors += 1
        else:
            incomplete += 1
    outcomes = Counter(row["outcome"] for row in data.values())
    conditions = Counter(row.get("violated_condition") or f"unattributed/{row['outcome']}"
                         for row in data.values() if row["outcome"] != "success")
    pairs = [(row["total_tokens"], rows[seed]["active"]["total_tokens"])
             for seed, row in data.items() if row.get("total_tokens") is not None
             and valid(rows[seed]["active"], seed, "active")
             and rows[seed]["active"].get("total_tokens") is not None]
    active_cost = sum(active for cost, active in pairs)
    return dict(config=config, completed=len(data), errors=errors, incomplete=incomplete,
                scene_counts=dict(Counter(row.get("scene", "unknown") for row in data.values())),
                sr=outcomes["success"]/len(data) if data else None,
                false_stop_rate=outcomes["false_stop"]/len(data) if data else None,
                no_stop_rate=outcomes["no_stop"]/len(data) if data else None,
                mean_steps=mean_field(data.values(), "steps"),
                mean_api_calls=mean_field(data.values(), "api_calls"),
                mean_tokens=mean_field(data.values(), "total_tokens"),
                token_saving_vs_active=(1 - sum(cost for cost, active in pairs)/active_cost
                                        if active_cost else None),
                token_known=sum(row.get("total_tokens") is not None for row in data.values()),
                paired_token_seeds=len(pairs), outcomes=dict(outcomes), failed_conditions=dict(conditions))


def frequencies(counts):
    return "、".join(f"{key} × {n}" for key, n in sorted(counts.items())) or "—"


def summarize(root, seeds):
    rows = {s: {cfg: read(raw(root, s, cfg)) for cfg in CONFIGS} for s in seeds}
    tasks = {s: read(root / "tasks" / f"seed{s}.json") for s in seeds}
    metrics = [config_metrics(cfg, rows) for cfg in CONFIGS]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=metrics[0].keys())
    writer.writeheader()
    for entry in metrics:
        writer.writerow({k: json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, dict) else v
                         for k, v in entry.items()})
    atomic_write(root / "summary.csv", buf.getvalue())
    total = sum(m["completed"] for m in metrics)
    lines = ["# 批量消融结果", "",
             f"有效回合 {total}/{len(seeds)*len(CONFIGS)}，错误 {sum(m['errors'] for m in metrics)}，"
             f"待完成 {sum(m['incomplete'] for m in metrics)}。比例以各组有效回合为分母。", "",
             "| 配置 | 有效 | 错误 | SR | false_stop | no_stop | 平均步数 | 平均 API | 平均 Token | 相对 active 节省 | 配对种子数 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in metrics:
        vals = [m["config"], m["completed"], m["errors"]]
        vals += [format_metric(m[k], True) for k in ("sr", "false_stop_rate", "no_stop_rate")]
        vals += [format_metric(m[k]) for k in ("mean_steps", "mean_api_calls", "mean_tokens")]
        vals += [format_metric(m["token_saving_vs_active"], True), m["paired_token_seeds"]]
        lines.append("| " + " | ".join(map(str, vals)) + " |")
    lines += ["", "Token 节省按两组都有完整用量的同一种子配对，以 active 的合计为分母。"
              "平均用量仅含当前有效回合。中断或异常尝试已知用量保存在 raw JSON 的 attempt_usage / prior_attempts 中。", "",
              "| 配置 | 房间与回合数 | 各结果计数 | 失败条件计数 | 已知 Token 回合数 |",
              "|---|---|---|---|---:|"]
    for m in metrics:
        lines.append(f"| {m['config']} | {frequencies(m['scene_counts'])} | {frequencies(m['outcomes'])}"
                     f" | {frequencies(m['failed_conditions'])} | {m['token_known']} |")
    scenes, kinds, objects = Counter(), Counter(), Counter()
    lines += ["", "## 逐种子结果", "", "| seed | 房间 | 条件 | " + " | ".join(CONFIGS) + " | 对比 active |",
              "|---:|---|---|" + "---|" * (len(CONFIGS)+1)]
    for seed, group in rows.items():
        task = tasks[seed] or next((r for r in group.values() if r.get("scene")), {})
        scene = task.get("scene")
        kind = "+".join(task.get("kinds") or []) or "—"
        if scene:
            scenes[scene] += 1
            kinds[kind] += 1
            objects[task.get("object_type", "unknown")] += 1
        cells = [str(seed), scene or "—", kind]
        for cfg, row in group.items():
            if valid(row, seed, cfg):
                extra = f" ({row['violated_condition']})" if row.get("violated_condition") else ""
                cells.append(f"{row['outcome']}{extra} / {row.get('steps', '—')} 步")
            else:
                cells.append(row.get("status", "pending"))
        a, g = group["active"], group["gated_approach"]
        flip = "待配对"
        if valid(a, seed, "active") and valid(g, seed, "gated_approach"):
            if a["outcome"] == g["outcome"] == "success":
                flip = "均成功"
            elif g["outcome"] == "success":
                flip = "**翻盘成功**"
            elif a["outcome"] == "success":
                flip = "**新增失败**"
            else:
                flip = "均失败"
        lines.append("| " + " | ".join(cells + [flip]) + " |")
    lines += ["", f"按种子计，覆盖 {len(scenes)} 个房间。{frequencies(scenes)}。",
              f"任务条件分布为 {frequencies(kinds)}。目标物体分布为 {frequencies(objects)}。", ""]
    atomic_write(root / "summary.md", "\n".join(lines))
    return total


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--model", default=os.getenv("VLM_MODEL") or "qwen/qwen3-vl-8b-instruct")
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds):
        p.error("seeds must be unique")
    root = args.out_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    for name in ("raw", "tasks"):
        (root / name).mkdir(exist_ok=True)
    with (root / ".batch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.exit(2, "A batch is already running in this output directory.\n")
        expected_count = len(args.seeds)*len(CONFIGS)
        if not args.summarize_only:
            for seed in args.seeds:
                for cfg in CONFIGS:
                    rec = read(raw(root, seed, cfg))
                    if cfg != "gt" and rec.get("model") and rec["model"] != args.model:
                        p.error(f"seed {seed}/{cfg} belongs to a different model in this directory")
            if summarize(root, args.seeds) < expected_count:
                from . import run_min_integrated as runner
                from generate import mc
                for seed in args.seeds:
                    run_seed(root, args.seeds, seed, args.model, runner, mc)
        total = summarize(root, args.seeds)
        print(f"Valid episodes: {total}/{expected_count}. Summary: {root / 'summary.md'}", flush=True)
        return 0 if args.summarize_only or total == expected_count else 1


if __name__ == "__main__":
    raise SystemExit(main())
