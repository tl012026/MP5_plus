#!/usr/bin/env python3
"""A-E breakdown of MP5 creative-task episodes, judged per frame with creative16-v3 SR-a.

Offline: reads an eval/run_batch.py run directory and calls no environment and no model.

  <run>/<task>/<seed>.json            episode result (outcome, steps, task_file)
  <run>/<task>/<seed>.events.jsonl    perception_call events with a `gt` field
  <run>/<task>/<seed>/logs/agent.log  LLM calls (cost) and the Minecraft log name (death)

`gt` is written by the oracle Percipient (MP5_agent/agent/utils/ground_truth.py on branch
feat/oracle-percipient) for every frame the Percipient is asked about. Each such frame is
judged with lfnav.gt.judge.judge_stop, so the condition logic, the label aliases, the biome id
table and the time / brightness thresholds are the ones configs/lfnav/main.yaml loads. The
object part of the SceneState is rebuilt from `gt`, which comes from MP5's own lidar, not
from lfnav's aligned rays; see APPROXIMATIONS.

Categories
  A  stopped on a frame that meets SR-a
  B  stopped on a frame that does not meet SR-a (false stop)
  C  some frame met SR-a, never stopped, timed out (missed stop)
  D  no frame met SR-a, timed out
  E  died (cause read from the Minecraft log)
  X  not judged: run error, API key / credit error, or no ground truth logged

Summary (valid = A+B+C+D; E and X are left out)
  paper success  (A' + D) / valid      MP5 rule: a stop on an unmet frame fails, and so does
                                       passing a met frame; A' = A with no met frame before
                                       the stop frame
  strict success A / (A + B + C)
  coverage       (A + B + C) / valid   some frame met SR-a
  false stops    B / (A + B)           share of the agent's stops that were wrong

stop_target_dist is the nearest logged distance to the target on the stop frame; creative16's
SR-b also needs it within judge.radius (3 blocks), measured on lfnav's aligned rays.

Only frames the Percipient was asked about carry `gt` (one every ~35 steps in active mode),
so C and met_before_stop are lower bounds and first_met_frame is an upper bound.

API cost per episode is an estimate: logged LLM calls are converted to characters, then to
dollars, then scaled so each --spend group sums to the spend OpenRouter reported for its key.

  python eval/creative16_breakdown.py RUN_DIR [--pool OTHER_RUN_DIR] \\
      [--spend USD@START/END ...] [--mc-logs DIR] [--out DIR]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from lfnav.config import load_config  # noqa: E402
from lfnav.gt.judge import judge_stop  # noqa: E402
from lfnav.gt.scene_state import _one_hot, mapped_biome, resolve_label  # noqa: E402
from lfnav.types import ObjectBelief, SceneState, TaskSpec  # noqa: E402

PROTOCOL_CONFIG = REPO / "configs" / "lfnav" / "main.yaml"
SPECS = REPO / "lfnav" / "tasks" / "specs"
PROMPTS = REPO / "MP5_agent" / "agent" / "prompts"

APPROXIMATIONS = [
    "objects: MP5 lidar (24x24 rays 5 deg apart, ~237 inside the frame) instead of lfnav aligned "
    "rays (16x26 patches x 3x3 subrays); far, small animals fall between MP5 rays more often",
    "objects: block hits end at MP5 lidar_range 10 (lfnav aligned_ray_range is 16); entity hits "
    "are not cut in either",
    "objects: in-frame test is a 70 deg pinhole, not lfnav camera_calib; HUD/hand patches are "
    "not ignored",
    "objects: `gt` keeps names per frame, not the first hit per ray; an animal behind tall grass "
    "counts as seen (lfnav: occluded), and blocks behind an animal still count",
    "biome / time / weather / brightness: same inputs, table and thresholds as SR-a "
    "(biome_id, sun_brightness, is_raining, light_level)",
    "frames: only frames the Percipient was asked about carry `gt`; the step of each frame "
    "is not logged",
]

FATAL_LLM = re.compile(r"error_code=(401|402|403)|User not found|Insufficient credits|Key limit exceeded")
MC_LOG = re.compile(r"Logging output of Minecraft to \./logs/(mc_\d+\.log)")
DEATH = re.compile(r"\[(\d\d):(\d\d):(\d\d)\] \[Server thread/INFO\]: MineDojoAgent0 (.+)$")
NOT_DEATH = ("joined the game", "left the game", "lost connection")
LLM_REPLY = ("GPT Question:", "Active Perception Success", "************Active Perception Failure")


# ---------------------------------------------------------------- SR-a on a logged frame

def protocol_config():
    return load_config(PROTOCOL_CONFIG)


def load_spec(task_id):
    return TaskSpec.from_dict(json.loads((SPECS / f"{task_id}.json").read_text()))


def scene_from_gt(gt, cfg):
    """SceneState for lfnav.gt.judge from one perception_call `gt` dict."""
    labels = cfg.get("labels") or {}
    objects = list(labels.get("objects") or [])
    aliases = labels.get("aliases") or {}
    seen = {}
    for item in list(gt.get("entities") or []) + list(gt.get("blocks") or []):
        name = resolve_label(item.get("name"), aliases, objects)
        if name is not None:
            seen[name] = ObjectBelief(present=1.0)
    unknown = []
    biome = mapped_biome(gt.get("biome_id"), (cfg.get("obs_keys") or {}).get("biome_id_to_name"))
    if biome is None:
        unknown.append("biome")
    sun = gt.get("sun_brightness")
    time = None if sun is None else ("day" if float(sun) >= float(cfg["time_day_min"]) else "night")
    if time is None:
        unknown.append("time")
    weather = gt.get("weather")
    if weather not in ("rain", "clear"):
        weather = None
        unknown.append("weather")
    light = gt.get("light_level")
    bright = None if light is None else (
        "sufficient" if float(light) >= float(cfg["brightness_min_light"]) else "insufficient")
    if bright is None:
        unknown.append("brightness")
    return SceneState(
        objects=seen,
        biome=_one_hot(biome, list(labels.get("biomes") or [])),
        time=_one_hot(time, list(labels.get("time") or ["day", "night"])),
        weather=_one_hot(weather, list(labels.get("weather") or ["clear", "rain"])),
        brightness=_one_hot(bright, list(labels.get("brightness") or [])),
        unknown=unknown,
    )


def class_distance(name, gt, cfg):
    """Nearest logged distance of one lfnav class in a frame, or None when it is not there."""
    labels = cfg.get("labels") or {}
    objects = list(labels.get("objects") or [])
    aliases = labels.get("aliases") or {}
    dists = [float(item["distance"]) for item in list(gt.get("entities") or []) + list(gt.get("blocks") or [])
             if item.get("distance") is not None and resolve_label(item.get("name"), aliases, objects) == name]
    return min(dists) if dists else None


def sr_a(spec, gt, cfg):
    verdict = judge_stop(spec, scene_from_gt(gt, cfg), distance_blocks=None)
    return bool(verdict["sr_a"]), list(verdict["missing"])


# ---------------------------------------------------------------- episode files

def read_events(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def frames_of(events):
    """[(frame number, gt)] for each frame the Percipient was asked about, in order."""
    out, seen = [], set()
    for ev in events:
        if ev.get("event") != "perception_call":
            continue
        key = ev.get("image_path")
        gt = ev.get("gt")
        if key in seen or not isinstance(gt, dict) or "error" in gt:
            continue
        seen.add(key)
        stem = Path(str(key)).stem
        out.append((int(stem) if stem.isdigit() else len(out), gt))
    return out


def episodes_in(run_dir):
    for res in sorted(Path(run_dir).glob("*/*.json")):
        result = json.loads(res.read_text())
        if isinstance(result, dict) and "outcome" in result:
            yield res, result


def agent_dir_of(task_file):
    """MP5_agent/agent of the checkout that ran the episode (its cwd, where ./logs is)."""
    if not task_file:
        return None
    for parent in Path(task_file).resolve().parents:
        if parent.name == "agent" and parent.parent.name == "MP5_agent":
            return parent
    return None


# ---------------------------------------------------------------- API cost from agent.log

def prompt_chars(name):
    p = PROMPTS / f"{name}.txt"
    return len(p.read_text()) if p.exists() else 0


def llm_calls(log_text, events, chars_per_token=4.0):
    """Billed LLM calls in one episode, with estimated input and output tokens.

    The Patroller logs "Current Environment Information:" before every question-writing call,
    then the call's result: a question, a success, a failure, or "Error arises in" when the
    call itself failed (not billed).
    """
    sys_ap = prompt_chars("active_perception_system") + prompt_chars("active_perception_query") + 300
    sys_plan = prompt_chars("structured_action_system") + prompt_chars("structured_action_query") + 800
    sys_check = prompt_chars("check_system") + prompt_chars("check_query") + 600
    calls = {"perception": 0, "planner": 0, "patroller": 0, "failed": 0}
    tin = tout = 0.0
    lines = log_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("Current Environment Information:"):
            j, info = i + 1, 0
            while j < len(lines) and lines[j].startswith("- "):
                info += len(lines[j]) + 1
                j += 1
            reply = None
            for k in range(j, min(j + 400, len(lines))):
                text = lines[k]
                if text.startswith("Error arises in") or text.startswith("Current Environment Information:"):
                    reply = text
                    break
                if text.startswith(LLM_REPLY):
                    reply = text
                    break
            if reply is None or not reply.startswith(LLM_REPLY):
                calls["failed"] += 1
            else:
                calls["perception"] += 1
                tin += sys_ap + info
                tout += len(reply) + 150
            i = j
            continue
        if line.startswith("Check Result:"):
            calls["patroller"] += 1
            tin += sys_check
            tout += len(line) + 100
        i += 1
    for ev in events:
        if ev.get("event") == "planner_call":
            calls["planner"] += 1
            tin += sys_plan
            tout += len(str(ev.get("raw_output") or "")) + 50
    return calls, tin / chars_per_token, tout / chars_per_token


# ---------------------------------------------------------------- death cause

def death_cause(log_text, mc_dir, end_ts):
    """Death message from the Minecraft log that agent.log names, checked against the end time.

    Minecraft stamps lines with the machine's local time, so end_ts is compared in local time.
    """
    m = MC_LOG.search(log_text)
    if not m:
        return "unknown: agent.log names no Minecraft log"
    path = Path(mc_dir) / m.group(1) if mc_dir else None
    if path is None or not path.exists():
        return f"unknown: {m.group(1)} not found"
    hits = []
    for line in path.read_text(errors="replace").splitlines():
        d = DEATH.search(line)
        if d and not any(s in d.group(4) for s in NOT_DEATH):
            hits.append((int(d.group(1)) * 3600 + int(d.group(2)) * 60 + int(d.group(3)), d.group(4).strip()))
    if not hits:
        return f"unknown: no death message in {m.group(1)}"
    if end_ts is not None:
        end = datetime.fromtimestamp(end_ts)
        end_s = end.hour * 3600 + end.minute * 60 + end.second
        near = [h for h in hits if min(abs(h[0] - end_s), 86400 - abs(h[0] - end_s)) <= 300]
        if not near:
            return f"unknown: the death message in {m.group(1)} is not at the episode end"
        hits = near
    t, msg = hits[-1]
    return f"{msg} ({m.group(1)} {t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d})"


# ---------------------------------------------------------------- classification

def classify(result, frames, spec, cfg, log_text):
    judged = [(n, *sr_a(spec, gt, cfg)) for n, gt in frames]
    met = [n for n, ok, _ in judged if ok]
    row = {
        "frames": len(frames),
        "met_frames": len(met),
        "first_met_frame": met[0] if met else None,
        "stop_frame": None,
        "stop_target_dist": None,
        "met_before_stop": None,
        "unmet_at_stop": "",
        "never_met": "",
        "biome_ids": ",".join(str(b) for b in sorted({gt.get("biome_id") for _, gt in frames},
                                                       key=lambda b: (b is None, b))),
        "note": "",
    }
    outcome = result.get("outcome")
    if FATAL_LLM.search(log_text):
        row["category"], row["note"] = "X", "API key or credit error"
    elif outcome == "death":
        row["category"] = "E"
    elif outcome == "error":
        row["category"], row["note"] = "X", f"run error: {result.get('error', '')}"[:120]
    elif not frames:
        row["category"], row["note"] = "X", "no ground truth logged"
    elif outcome == "self_reported":
        n, ok, missing = judged[-1]
        row["stop_frame"] = n
        row["stop_target_dist"] = class_distance(spec.target, frames[-1][1], cfg)
        row["met_before_stop"] = sum(1 for m_ in met if m_ < n)
        row["category"] = "A" if ok else "B"
        if not ok:
            row["unmet_at_stop"] = ";".join(missing)
    else:
        row["category"] = "C" if met else "D"
        if outcome != "timeout":
            row["note"] = f"ended as {outcome}"
    if not met and judged:
        # Conditions missing on every logged frame: what kept the episode out of reach.
        always = set(judged[0][2])
        for _, _, missing in judged[1:]:
            always &= set(missing)
        row["never_met"] = ";".join(sorted(always))
    return row


def summarize(rows):
    count = {c: sum(r["category"] == c for r in rows) for c in "ABCDEX"}
    a, b, c, d = (count[k] for k in "ABCD")
    valid = a + b + c + d
    a_first = sum(1 for r in rows if r["category"] == "A" and not r["met_before_stop"])

    def ratio(num, den):
        return None if den == 0 else num / den

    return {
        "counts": count,
        "valid": valid,
        "paper_success": ratio(a_first + d, valid),
        "a_passed_a_met_frame_first": a - a_first,
        "strict_success": ratio(a, a + b + c),
        "coverage": ratio(a + b + c, valid),
        "false_stop_rate": ratio(b, a + b),
        "false_stops_per_valid": ratio(b, valid),
        "api_cost_usd": round(sum(r.get("api_cost_usd") or 0.0 for r in rows), 4),
    }


# ---------------------------------------------------------------- spend groups

def parse_spend(text):
    usd, window = text.split("@", 1)
    start, end = window.split("/", 1)

    def ts(value):
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()

    return {"usd": float(usd), "start": ts(start), "end": ts(end), "text": text}


def apportion(episodes, spends):
    """Scale estimated dollars so each spend group adds up to the reported spend.

    An episode belongs to the group whose UTC window holds its first event.
    """
    for ep in episodes:
        ep["spend_group"] = None
        for k, sp in enumerate(spends):
            if ep["start_ts"] is not None and sp["start"] <= ep["start_ts"] <= sp["end"]:
                ep["spend_group"] = k
    groups = []
    for k, sp in enumerate(spends):
        members = [ep for ep in episodes if ep["spend_group"] == k]
        est = sum(ep["est_usd"] for ep in members)
        scale = sp["usd"] / est if est > 0 else None
        for ep in members:
            ep["api_cost_usd"] = ep["est_usd"] * scale if scale else None
        groups.append({"spend": sp["text"], "episodes": len(members), "estimated_usd": round(est, 4),
                       "scale": None if scale is None else round(scale, 3)})
    for ep in episodes:
        if ep["spend_group"] is None:
            ep["api_cost_usd"] = ep["est_usd"]
    return groups


# ---------------------------------------------------------------- main

def load_episode(res, result, cfg, price_in, price_out, mc_logs=None):
    events = read_events(res.with_suffix(".events.jsonl"))
    log_path = res.with_suffix("") / "logs" / "agent.log"
    log_text = log_path.read_text(errors="replace") if log_path.exists() else ""
    task_id = Path(result.get("task_file") or res.parent.name).stem
    spec = load_spec(task_id)
    row = {"task": task_id, "seed": result.get("seed"), "outcome": result.get("outcome"),
           "steps": result.get("steps"), "run": res.parent.parent.name}
    row.update(classify(result, frames_of(events), spec, cfg, log_text))
    row["perception_calls"] = sum(ev.get("event") == "perception_call" for ev in events)
    calls, tin, tout = llm_calls(log_text, events)
    row["llm_calls"] = calls["perception"] + calls["planner"] + calls["patroller"]
    row["llm_failed_calls"] = calls["failed"]
    row["est_usd"] = (tin * price_in + tout * price_out) / 1e6
    ts = [ev["ts"] for ev in events if "ts" in ev]
    row["start_ts"] = min(ts) if ts else None
    end = [ev["ts"] for ev in events if ev.get("event") == "episode_end"]
    if row["category"] == "E":
        agent = agent_dir_of(result.get("task_file"))
        mc_dir = mc_logs or (agent / "logs" if agent else None)
        row["death_cause"] = death_cause(log_text, mc_dir, end[-1] if end else None)
    else:
        row["death_cause"] = ""
    return row


COLUMNS = ["task", "seed", "category", "stop_frame", "stop_target_dist", "first_met_frame", "met_before_stop", "frames",
           "met_frames", "perception_calls", "llm_calls", "api_cost_usd", "outcome", "steps",
           "unmet_at_stop", "never_met", "biome_ids", "death_cause", "note"]


def fmt(value):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def print_table(rows, columns):
    print("| " + " | ".join(columns) + " |")
    print("|" + "---|" * len(columns))
    for r in rows:
        print("| " + " | ".join(fmt(r.get(c)) for c in columns) + " |")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--pool", action="append", default=[],
                    help="run dir whose episodes shared a --spend key; used to split cost, reported apart")
    ap.add_argument("--spend", action="append", default=[],
                    help="USD@START/END: OpenRouter usage of one key and the UTC window its episodes started in")
    ap.add_argument("--price-in", type=float, default=0.40, help="USD per million input tokens")
    ap.add_argument("--price-out", type=float, default=1.60, help="USD per million output tokens")
    ap.add_argument("--mc-logs", default=None,
                    help="Minecraft log dir (default: MP5_agent/agent/logs of the checkout in task_file)")
    ap.add_argument("--out", default=None, help="directory for creative16_breakdown.{csv,json}")
    args = ap.parse_args(argv)

    # The judge warns once per frame whose biome id has no name; biome_ids shows those ids.
    logging.getLogger("lfnav.gt.judge").setLevel(logging.ERROR)
    cfg = protocol_config()
    run_dir = Path(args.run_dir)

    def load(d):
        return [load_episode(res, result, cfg, args.price_in, args.price_out, args.mc_logs)
                for res, result in episodes_in(d)]

    rows = load(run_dir)
    pool = [row for d in args.pool for row in load(d)]
    groups = apportion(rows + pool, [parse_spend(s) for s in args.spend])
    summary = summarize(rows)

    print_table(rows, COLUMNS)
    if pool:
        print("\nother episodes billed to the same keys (cost split only, not in the summary)")
        print_table(pool, ["run"] + COLUMNS)
    print()
    print(json.dumps({"summary": summary, "spend_groups": groups}, indent=2))

    out = Path(args.out) if args.out else run_dir
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "creative16_breakdown.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (out / "creative16_breakdown.json").write_text(json.dumps({
        "protocol": "creative16-v3 SR-a (lfnav.gt.judge.judge_stop) on logged gt",
        "config": str(PROTOCOL_CONFIG.relative_to(REPO)),
        "approximations": APPROXIMATIONS,
        "summary": summary,
        "spend_groups": groups,
        "episodes": rows,
        "pool": pool,
    }, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
