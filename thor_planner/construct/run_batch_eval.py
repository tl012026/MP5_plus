"""Sequential paired evaluation. Run as python -m construct.run_batch_eval."""

import argparse
import csv
import fcntl
import io
import json
import math
import os
import random
import sys
import threading
import time
import traceback
from collections import Counter
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile, TemporaryDirectory
from types import SimpleNamespace

import build_general as bg
import run_live as live

ALL_CONFIGS = {
    "gt": ("gt", 0),
    "fixed": ("fixed", 0),
    "active": ("active", 0),
    "gated_only": ("gated_active", 0),
    "gated_approach": ("gated_active", 1),
    "active_approach": ("active", 1),
}
CONFIGS = dict(ALL_CONFIGS)
NO_THINKING = {"enable_thinking": False}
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
                spec=task.get("spec") or {}, disabled=sorted(task.get("disabled") or []),
                lights=task.get("lights"),
                start=pose, objects=relevant, generation_attempts=attempts)


def equivalent(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equivalent(a[k], b[k]) for k in a)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, abs_tol=0.005, rel_tol=0)
    return a == b


class TaskMismatch(RuntimeError):
    pass


def place_saved_start(sim, task, attempts, expected):
    """Stand on the saved start pose. The rebuilt scene must match the saved task."""
    sim.step("Teleport", **expected["start"], raise_for_failure=True)
    current = describe(sim, task, attempts)
    if not equivalent(current, expected):
        fields = [k for k in expected if not equivalent(current.get(k), expected[k])]
        raise TaskMismatch("Initial task mismatch: " + ", ".join(fields))
    return current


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


def start_simulator(mc, timeout=300):
    """Start THOR. Exit if the controller has not answered within timeout seconds."""
    finished = threading.Event()

    def watch():
        if finished.wait(timeout):
            return
        print("THOR controller did not answer within 5 minutes", file=sys.stderr, flush=True)
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()
    try:
        return mc.Sim()
    finally:
        finished.set()


def close_sim(sim):
    if sim is not None:
        try:
            sim.c.stop()
        except Exception as exc:
            print("Controller cleanup:", type(exc).__name__, flush=True)


def cell_seed(index, attempt):
    return 1000 * index + attempt


def task_cells_from_episodes(path):
    """One cell per kept episode, grouped by room then level."""
    groups = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["room"], int(row["level"]))
            groups[key] = groups.get(key, 0) + 1
    counts = [{"room": room, "level": level, "n": groups[(room, level)]}
              for room, level in sorted(groups)]
    cells = []
    for room, level, count in ((item["room"], item["level"], item["n"]) for item in counts):
        cells.extend({"room": room, "level": level} for _ in range(count))
    return {"counts": counts, "cells": cells, "total": len(cells)}


def build_attempt(sim, room, level, seed):
    """One draw in the same order as run_live.run. The seed is 1000 * cell + attempt."""
    bg.load_package()
    rng = random.Random(seed)
    scene = rng.choice(bg.SCENES[room])
    task, why = bg.build(sim, room, scene, level, rng)
    if task is None:
        return None, None, why
    if bg.find_view(sim, task, rng) is None:
        return None, None, "no_view"
    reach = sim.step("GetReachablePositions").metadata.get("actionReturn") or []
    if live.pick_start(sim, reach, task, rng) is None:
        return None, None, "no_start"
    return task, reach, "ok"


def generate(sim, seed, runner, mc):
    mc.rng.seed(seed)
    return runner.prepare(sim, mc, 2)


def run_seed(root, seeds, seed, model, runner, mc, cell=None, cell_index=None, attempt=None,
             no_thinking=False):
    pending = [cfg for cfg in CONFIGS if not valid(read(raw(root, seed, cfg)), seed, cfg)]
    if not pending:
        print(f"seed={seed} cached {len(CONFIGS)}/{len(CONFIGS)}", flush=True)
        return
    task_path = root / "tasks" / f"seed{seed}.json"
    expected = read(task_path)
    sim = task = reach = attempts = None
    try:
        for cfg in pending:
            verifier, approach = CONFIGS[cfg]
            if "gt" in CONFIGS and cfg != "gt":
                gt_row = read(raw(root, seed, "gt"))
                if not (valid(gt_row, seed, "gt") and gt_row.get("outcome") == "success"):
                    continue
            path = raw(root, seed, cfg)
            old = read(path)
            history = list(old.get("prior_attempts", []))
            if old:
                history.append({k: old.get(k) for k in ("status", "job_id", "attempt_usage", "error")})
            body = NO_THINKING if no_thinking else None
            base = dict(seed=seed, config=cfg, verifier=verifier, approach_steps_cfg=approach,
                        job_id=os.getenv("SLURM_JOB_ID"), model=model if verifier != "gt" else None,
                        extra_body=body, cell=cell_index, attempt=attempt,
                        prior_attempts=history)
            started = time.monotonic()
            meter = None

            def checkpoint(usage):
                save(path, dict(base, status="running", attempt_usage=usage))

            try:
                checkpoint({})
                if sim is None:
                    sim = start_simulator(mc)
                if task is None:
                    if cell is None:
                        task, reach, attempts = generate(sim, seed, runner, mc)
                    else:
                        task, reach, why = build_attempt(sim, cell["room"], cell["level"], seed)
                        attempts = (attempt or 0) + 1
                        if task is None:
                            raise RuntimeError("task build failed: " + str(why))
                    if expected:
                        current = place_saved_start(sim, task, attempts, expected)
                    else:
                        current = describe(sim, task, attempts)
                        expected = current
                        save(task_path, expected)
                else:
                    sim.step("Teleport", **expected["start"], raise_for_failure=True)
                    current = describe(sim, task, attempts)
                if not equivalent(current, expected):
                    if cell is None:
                        task, reach, attempts = generate(sim, seed, runner, mc)
                    else:
                        task, reach, why = build_attempt(sim, cell["room"], cell["level"], seed)
                        attempts = (attempt or 0) + 1
                        if task is None:
                            raise RuntimeError("task build failed: " + str(why))
                    current = describe(sim, task, attempts)
                    if not equivalent(current, expected):
                        fields = [k for k in expected if not equivalent(current.get(k), expected[k])]
                        raise TaskMismatch("Initial task mismatch: " + ", ".join(fields))
                for key in ("task", "scene", "level", "object_type", "kinds", "generation_attempts"):
                    base[key] = expected[key]
                stats = dict(approach_moves=0, approach_attempts=0)
                log_path = root / "steps" / f"seed{seed}_{cfg}.jsonl"
                frame_dir = None if verifier == "gt" else root / "frames" / f"seed{seed}_{cfg}"
                trace_path = None if verifier == "gt" else root / "trace" / f"seed{seed}_{cfg}.jsonl"
                args = SimpleNamespace(verifier=verifier, model=model, approach_steps=approach,
                                       confirm_k=2, confirm_window=4, max_steps=300,
                                       no_thinking=no_thinking, step_log=None if verifier == "gt" else log_path,
                                       frame_dir=frame_dir, trace_path=trace_path)
                if verifier != "gt":
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    trace_path.parent.mkdir(parents=True, exist_ok=True)
                    meter = MeteredClient(runner.dashscope_client(), checkpoint)
                if approach:
                    events = runner.approach_observations(sim.c, reach, stats)
                else:
                    events = runner.observations(sim.c, reach)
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
                             http_status=getattr(cause, "status_code", None), message=str(exc))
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
        return "-"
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
    pairs = []
    for seed, row in data.items():
        active = rows[seed].get("active")
        if active is None or row.get("total_tokens") is None:
            continue
        if not valid(active, seed, "active") or active.get("total_tokens") is None:
            continue
        pairs.append((row["total_tokens"], active["total_tokens"]))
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
    return ", ".join(f"{key} x {n}" for key, n in sorted(counts.items())) or "-"


def successful_gt_seeds(root):
    """Seeds whose saved gt row is a completed success. One cell can have only one."""
    found = []
    raw_dir = root / "raw"
    if not raw_dir.is_dir():
        return found
    for path in sorted(raw_dir.glob("seed*_gt.json")):
        stem = path.name.split("_", 1)[0]
        if not stem.startswith("seed"):
            continue
        seed = int(stem[4:])
        row = read(path)
        if valid(row, seed, "gt") and row.get("outcome") == "success":
            found.append(seed)
    return found


def seeds_for_summary(root, seeds):
    """Keep every gt success already stored, plus the seeds this process is reporting."""
    merged = successful_gt_seeds(root)
    seen = set(merged)
    for seed in seeds:
        if seed not in seen:
            merged.append(seed)
            seen.add(seed)
    return sorted(merged)


def summary_configs(root, seeds):
    """Columns for the configs in this run and any config already stored for these seeds."""
    names = []
    for name in ALL_CONFIGS:
        stored = any((root / "raw" / f"seed{seed}_{name}.json").exists() for seed in seeds)
        if name in CONFIGS or stored:
            names.append(name)
    return names


def summarize(root, seeds):
    with (root / ".summary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        seeds = seeds_for_summary(root, seeds)
        return write_summary(root, seeds)


def write_summary(root, seeds):
    configs = summary_configs(root, seeds)
    rows = {s: {cfg: read(raw(root, s, cfg)) for cfg in configs} for s in seeds}
    tasks = {s: read(root / "tasks" / f"seed{s}.json") for s in seeds}
    metrics = [config_metrics(cfg, rows) for cfg in configs]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=metrics[0].keys())
    writer.writeheader()
    for entry in metrics:
        writer.writerow({k: json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, dict) else v
                         for k, v in entry.items()})
    atomic_write(root / "summary.csv", buf.getvalue())
    total = sum(m["completed"] for m in metrics)
    lines = ["# Batch ablation", "",
             f"Valid episodes {total}/{len(seeds)*len(configs)}, errors {sum(m['errors'] for m in metrics)}, "
             f"incomplete {sum(m['incomplete'] for m in metrics)}. Rates use each config's valid episodes as the denominator.", "",
             "| config | valid | errors | SR | false_stop | no_stop | mean steps | mean API | mean tokens | saving vs active | paired seeds |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in metrics:
        vals = [m["config"], m["completed"], m["errors"]]
        vals += [format_metric(m[k], True) for k in ("sr", "false_stop_rate", "no_stop_rate")]
        vals += [format_metric(m[k]) for k in ("mean_steps", "mean_api_calls", "mean_tokens")]
        vals += [format_metric(m["token_saving_vs_active"], True), m["paired_token_seeds"]]
        lines.append("| " + " | ".join(map(str, vals)) + " |")
    lines += ["", "Token saving pairs seeds that have complete usage in both configs, with active's total as the denominator. "
              "Means include only the current valid episodes. Known usage from interrupted or failed attempts stays in attempt_usage / prior_attempts in the raw JSON.", "",
              "| config | scenes | outcomes | failed conditions | episodes with tokens |",
              "|---|---|---|---|---:|"]
    for m in metrics:
        lines.append(f"| {m['config']} | {frequencies(m['scene_counts'])} | {frequencies(m['outcomes'])}"
                     f" | {frequencies(m['failed_conditions'])} | {m['token_known']} |")
    scenes, kinds, objects = Counter(), Counter(), Counter()
    compare_active = "active" in CONFIGS and "gated_approach" in CONFIGS
    header = "| seed | room | condition | " + " | ".join(configs)
    rule = "|---:|---|---|" + "---|" * len(configs)
    if compare_active:
        header += " | active comparison"
        rule += "---|"
    lines += ["", "## Per-seed results", "", header + " |", rule]
    for seed, group in rows.items():
        task = tasks[seed] or next((r for r in group.values() if r.get("scene")), {})
        scene = task.get("scene")
        kind = "+".join(task.get("kinds") or []) or "-"
        if scene:
            scenes[scene] += 1
            kinds[kind] += 1
            objects[task.get("object_type", "unknown")] += 1
        cells = [str(seed), scene or "-", kind]
        for cfg, row in group.items():
            if valid(row, seed, cfg):
                extra = f" ({row['violated_condition']})" if row.get("violated_condition") else ""
                cells.append(f"{row['outcome']}{extra} / {row.get('steps', '-')} steps")
            else:
                cells.append(row.get("status", "pending"))
        if compare_active:
            a, g = group["active"], group["gated_approach"]
            flip = "unpaired"
            if valid(a, seed, "active") and valid(g, seed, "gated_approach"):
                if a["outcome"] == g["outcome"] == "success":
                    flip = "both succeeded"
                elif g["outcome"] == "success":
                    flip = "**recovered**"
                elif a["outcome"] == "success":
                    flip = "**new failure**"
                else:
                    flip = "both failed"
            cells.append(flip)
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", f"Across seeds, {len(scenes)} scenes. {frequencies(scenes)}.",
              f"Condition counts: {frequencies(kinds)}. Object counts: {frequencies(objects)}.", ""]
    atomic_write(root / "summary.md", "\n".join(lines))
    return total


def is_build_failure(row):
    error = row.get("error") or {}
    message = error.get("message") if isinstance(error, dict) else None
    return isinstance(message, str) and message.startswith("task build failed")


def seed_build_failed(root, seed):
    return any(is_build_failure(read(raw(root, seed, cfg))) for cfg in CONFIGS)


def gt_succeeded(row, seed):
    return valid(row, seed, "gt") and row.get("outcome") == "success"


def record_unreachable(root, index, cell):
    """The cell had no gt success in 20 attempts, so later configs are not run."""
    path = root / "unreachable" / f"cell{index:02d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    save(path, dict(cell=index, room=cell.get("room"), level=cell.get("level"),
                    attempts=20, status="unreachable"))


def acquire_cell(root, index):
    """One worker per cell. Shared output files are already named by cell and seed."""
    directory = root / "locks"
    directory.mkdir(parents=True, exist_ok=True)
    handle = (directory / f"cell{index:02d}.lock").open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def run_cell(root, index, cell, model, runner, mc, seeds, no_thinking=False, only_attempt=None):
    """At most 20 attempts. Without gt, the next attempt runs only when the build fails.
    Any other error stops the cell. With gt, gt runs first. A failed build or a gt result
    other than success tries the next attempt. A later config runs only on the attempt
    where gt succeeded, from that attempt's start pose. If none succeeds, the cell is
    recorded as unreachable and skipped. only_attempt runs that one saved attempt.
    """
    needs_gt = "gt" in CONFIGS
    span = (only_attempt,) if only_attempt is not None else range(20)
    for attempt in span:
        seed = cell_seed(index, attempt)
        if needs_gt:
            gt_row = read(raw(root, seed, "gt"))
            if gt_row.get("status") == "error" or (
                    valid(gt_row, seed, "gt") and gt_row.get("outcome") != "success"):
                continue
        trial = list(seeds) + [seed]
        run_seed(root, trial, seed, model, runner, mc, cell=cell, cell_index=index, attempt=attempt,
                 no_thinking=no_thinking)
        if needs_gt:
            gt_row = read(raw(root, seed, "gt"))
            if gt_succeeded(gt_row, seed):
                seeds.append(seed)
                return seed
            continue
        if (root / "tasks" / f"seed{seed}.json").exists():
            seeds.append(seed)
            return seed
        if seed_build_failed(root, seed):
            continue
        return None
    if needs_gt and only_attempt is None:
        record_unreachable(root, index, cell)
    return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--cells", type=Path, help="task_cells.json; each cell uses seeds 1000*i+attempt")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--model", default=os.getenv("VLM_MODEL") or "qwen/qwen3-vl-8b-instruct")
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--configs", nargs="+")
    args = p.parse_args(argv)
    if args.configs:
        missing = [name for name in args.configs if name not in ALL_CONFIGS]
        if missing:
            p.error("unknown config: " + ", ".join(missing))
        chosen = {name: ALL_CONFIGS[name] for name in args.configs}
        CONFIGS.clear()
        CONFIGS.update(chosen)
    if args.cells is None and not args.seeds:
        p.error("pass --cells or --seeds")
    if args.seeds and len(set(args.seeds)) != len(args.seeds):
        p.error("seeds must be unique")
    root = args.out_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    for name in ("raw", "tasks"):
        (root / name).mkdir(exist_ok=True)
    if args.cells is not None:
        document = json.loads(Path(args.cells).read_text(encoding="utf-8"))
        cells = document["cells"]
        origin = int(document.get("cell_index", 0))
        listed = document.get("cell_indices")
        listed_attempts = document.get("attempts")
        if listed_attempts is not None and len(listed_attempts) != len(cells):
            p.error("attempts must align with cells")
        winning = []
        kept = unreachable = 0
        if not args.summarize_only:
            from . import run_min_integrated as runner
            from generate import mc
            for offset, cell in enumerate(cells):
                index = int(listed[offset]) if listed is not None else origin + offset
                only_attempt = int(listed_attempts[offset]) if listed_attempts is not None else None
                handle = acquire_cell(root, index)
                if handle is None:
                    print(f"cell {index} already running", flush=True)
                    continue
                try:
                    found = run_cell(root, index, cell, args.model, runner, mc, winning,
                                     no_thinking=args.no_thinking, only_attempt=only_attempt)
                finally:
                    handle.close()
                print(f"cell {index} seed {found}", flush=True)
                if found is not None:
                    kept += 1
                elif (root / "unreachable" / f"cell{index:02d}.json").exists():
                    unreachable += 1
        else:
            winning = sorted(int(path.name.split("_")[0][4:])
                             for path in (root / "raw").glob("seed*_gt.json"))
        seeds = winning
        expected_count = len(cells) * len(CONFIGS)
        cell_batch = True
    else:
        seeds = list(args.seeds)
        expected_count = len(seeds) * len(CONFIGS)
        kept = unreachable = 0
        cell_batch = False
        if not args.summarize_only:
            for seed in seeds:
                for cfg in CONFIGS:
                    rec = read(raw(root, seed, cfg))
                    if cfg != "gt" and rec.get("model") and rec["model"] != args.model:
                        p.error(f"seed {seed}/{cfg} belongs to a different model in this directory")
            if summarize(root, seeds) < expected_count:
                from . import run_min_integrated as runner
                from generate import mc
                for seed in seeds:
                    run_seed(root, seeds, seed, args.model, runner, mc, no_thinking=args.no_thinking)
    total = summarize(root, seeds)
    print(f"Valid episodes: {total}/{expected_count}. Summary: {root / 'summary.md'}", flush=True)
    if cell_batch and not args.summarize_only:
        if "gt" in CONFIGS:
            print(f"Cells kept {kept}, unreachable {unreachable}, of {len(cells)}.", flush=True)
            return 0 if kept + unreachable == len(cells) else 1
        ready = sum(1 for seed in winning if all(
            valid(read(raw(root, seed, cfg)), seed, cfg) for cfg in CONFIGS))
        return 0 if ready == len(cells) else 1
    return 0 if args.summarize_only or total == expected_count else 1


if __name__ == "__main__":
    raise SystemExit(main())
