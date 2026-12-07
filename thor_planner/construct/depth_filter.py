"""Gate plus C, then drop an accepted frame whose nearest category depth is too far.

The gate decision is reused from a finished gated run when that run already judged
the frame. Depth is cached by task and step and shared across thresholds.
A threshold of "none" applies no depth test.
"""

import argparse
import fcntl
import json
import math
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from build_general import type_word
from compare_runs import mcnemar_exact
from infer_offline import confirm_stop
from judge_offline import is_positive, nearest_visible
from run_live import judge
from verifiers import complete, dashscope_client, verify_gated_active

OUTCOMES = ("success", "false_stop", "stop_far", "stop_empty", "no_stop", "capped")
DEPTH_REASK = (
    "Your reply has no 9-number box. Reply again with only the JSON list. "
    "Each entry has bbox_3d of nine numbers "
    "[x_center, y_center, z_center, x_size, y_size, z_size, roll, pitch, yaw] and label."
)


def depth_prompt(category):
    """The depth request. The category word is the only substitution."""
    return (
        "Locate every " + category + " in the image. Output a JSON list with one entry per instance: "
        + '[{"bbox_3d": [x_center, y_center, z_center, x_size, y_size, z_size, roll, pitch, yaw], "label": "'
        + category
        + '"}]. Units are meters in the camera frame. Output only the JSON.'
    )


def _strip_fences(raw):
    return re.sub(r"```(?:json|JSON)?", "", raw or "").strip()


def _nine(value):
    if not isinstance(value, (list, tuple)) or len(value) != 9:
        return None
    try:
        coords = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(item) for item in coords):
        return None
    return coords


def parse_depth_boxes(raw):
    """9-number boxes from bbox_3d or bbox_2d. An empty list means none were found."""
    text = _strip_fences(raw)
    starts = [index for index in (text.find("{"), text.find("[")) if index >= 0]
    if not starts:
        return []
    try:
        data, _end = json.JSONDecoder().raw_decode(text[min(starts):])
    except json.JSONDecodeError:
        return []
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict) and isinstance(data.get("objects"), list):
        items = data["objects"]
    elif isinstance(data, dict):
        items = [data]
    else:
        return []
    boxes = []
    for item in items:
        if not isinstance(item, dict):
            continue
        coords = _nine(item.get("bbox_3d"))
        if coords is None:
            coords = _nine(item.get("bbox_2d"))
        if coords is not None:
            boxes.append(coords)
    return boxes


def ask_depth(client, model, frame, category, extra_body=None):
    """Up to one reply and two re-asks. no_depth keeps the frame accepted."""
    messages = [{"role": "user", "content": [
        {"type": "image_path", "path": str(frame)},
        {"type": "text", "text": depth_prompt(category)},
    ]}]
    replies = []
    boxes = []
    calls = 0
    for turn in range(3):
        reply = complete(client, model, messages, "depth", extra_body=extra_body)
        calls += 1
        raw = reply.get("raw") or ""
        replies.append(raw)
        boxes = [] if reply.get("error") else parse_depth_boxes(raw)
        if boxes or turn == 2:
            break
        messages = messages + [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": DEPTH_REASK},
        ]
    return {
        "raw": replies[-1] if replies else "",
        "boxes": boxes,
        "depth": None if not boxes else min(box[2] for box in boxes),
        "status": "depth" if boxes else "no_depth",
        "calls": calls,
    }


class JsonlCache:
    """Append-only rows keyed by task id and step."""

    def __init__(self, path):
        self.path = Path(path)
        self.rows = {}
        self.lock = threading.Lock()
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.rows[(row["id"], row["step"])] = row

    def get(self, episode_id, step):
        return self.rows.get((episode_id, step))

    def add(self, row):
        with self.lock:
            self.rows[(row["id"], row["step"])] = row
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX)
                handle.write(json.dumps(row) + "\n")
                handle.flush()


class ClientHolder:
    def __init__(self):
        self.lock = threading.Lock()
        self.client = None

    def get(self):
        with self.lock:
            if self.client is None:
                self.client = dashscope_client()
            return self.client


def load_episodes(paths):
    loaded = []
    for path in paths:
        root = Path(path).resolve().parent
        for line in Path(path).read_text().splitlines():
            if line.strip():
                episode = json.loads(line)
                loaded.append((episode, root))
    return loaded


def load_gated(root):
    root = Path(root)
    accepted = {}
    outcomes = {}
    trace = root / "trace"
    if trace.is_dir():
        for path in sorted(trace.glob("*_gated.jsonl")):
            by_step = {}
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                by_step[row["step"]] = bool(row.get("accepted"))
            episode_id = path.name[: -len("_gated.jsonl")]
            accepted[episode_id] = by_step
    results = root / "results"
    if results.is_dir():
        for path in sorted(results.glob("*_gated.json")):
            row = json.loads(path.read_text())
            outcomes[row["id"]] = row
    return accepted, outcomes


def parse_threshold(token):
    if token == "none":
        return "none", None
    return format(float(token), ".1f"), float(token)


def _gate_decision(episode, item, root, gated_steps, gate_cache, client, model, extra_body):
    step = item["step"]
    episode_id = episode["id"]
    known = gated_steps.get(episode_id) or {}
    if step in known:
        return known[step], 0
    cached = gate_cache.get(episode_id, step)
    if cached is not None:
        return bool(cached["accepted"]), 0
    try:
        result = verify_gated_active(
            episode, root / item["frame"], client=client.get(), model=model,
            extra_body=extra_body, step=item,
        )
    except Exception as exc:
        print(episode_id, "step", step, "gate error", repr(exc)[:300], flush=True)
        return False, 0
    log = result.get("log") or {}
    calls = log.get("calls") or []
    failed = any(call.get("error") for call in calls)
    accepted = bool(result.get("accept")) and not failed
    gate_cache.add({
        "id": episode_id,
        "step": step,
        "accepted": accepted,
        "calls": len(calls),
    })
    return accepted, len(calls)


def _depth_for(episode, item, root, depth_cache, client, model, extra_body):
    episode_id = episode["id"]
    step = item["step"]
    cached = depth_cache.get(episode_id, step)
    if cached is not None:
        return cached, 0
    row = ask_depth(
        client.get(), model, root / item["frame"], type_word(episode["type"]), extra_body,
    )
    stored = {
        "id": episode_id,
        "step": step,
        "raw": row["raw"],
        "boxes": row["boxes"],
        "depth": row["depth"],
        "status": row["status"],
        "calls": row["calls"],
    }
    depth_cache.add(stored)
    return stored, row["calls"]


def _filtered(accepted, depth_row, limit):
    if limit is None:
        return bool(accepted)
    if not accepted:
        return False
    if depth_row is None or depth_row.get("status") == "no_depth":
        return True
    depth = depth_row.get("depth")
    return depth is not None and float(depth) <= limit


def _finish(episode, stop_step, roles, exhausted_early):
    if stop_step is None and exhausted_early:
        return "capped"
    outcome, _kind = judge(roles, episode.get("violates"), stop_step)
    return outcome


def score_thresholds(episode, root, thresholds, gated_steps, gate_cache, depth_cache,
                     client, model, extra_body, confirm_k, confirm_window, max_frames):
    steps = list(episode.get("steps") or [])
    limited = steps if max_frames is None else steps[:max_frames]
    names = [name for name, _limit in thresholds]
    accepted_steps = {name: [] for name in names}
    traces = {name: [] for name in names}
    done = {name: False for name in names}
    stop_step = {name: None for name in names}
    stop_roles = {name: None for name in names}
    depth_calls = {name: 0 for name in names}
    gate_calls = {name: 0 for name in names}
    no_depth = {name: 0 for name in names}
    for item in limited:
        if all(done.values()):
            break
        accepted, new_gate = _gate_decision(
            episode, item, root, gated_steps, gate_cache, client, model, extra_body,
        )
        need_depth = accepted and any(
            limit is not None and not done[name] for name, limit in thresholds
        )
        depth_row = None
        new_depth = 0
        if need_depth:
            depth_row, new_depth = _depth_for(
                episode, item, root, depth_cache, client, model, extra_body,
            )
        target = ((item.get("roles") or {}).get("target") or {})
        nearest = nearest_visible(item.get("roles"))
        for name, limit in thresholds:
            if done[name]:
                continue
            gate_calls[name] += new_gate
            use_depth = limit is not None
            status = depth_row.get("status") if use_depth and depth_row else None
            depth = depth_row.get("depth") if use_depth and depth_row else None
            if use_depth and accepted:
                depth_calls[name] += new_depth
                if status == "no_depth":
                    no_depth[name] += 1
            filtered = _filtered(accepted, depth_row if use_depth else None, limit)
            traces[name].append({
                "step": item["step"],
                "accepted": bool(accepted),
                "depth": depth,
                "status": status,
                "filtered_accepted": bool(filtered),
                "positive": bool(is_positive(item)),
                "nearest_role": None if nearest is None else nearest[0],
                "target_dist": target.get("dist"),
            })
            if filtered:
                accepted_steps[name].append(item["step"])
                if confirm_stop(accepted_steps[name], confirm_k, confirm_window) == item["step"]:
                    done[name] = True
                    stop_step[name] = item["step"]
                    stop_roles[name] = item.get("roles")
    exhausted_early = max_frames is not None and len(steps) > len(limited)
    results = {}
    for name, _limit in thresholds:
        results[name] = {
            "id": episode["id"],
            "outcome": _finish(episode, stop_step[name], stop_roles[name], exhausted_early and not done[name]),
            "stop_step": stop_step[name],
            "trace": traces[name],
            "depth_calls": depth_calls[name],
            "gate_calls": gate_calls[name],
            "no_depth": no_depth[name],
        }
    return results


def _write_episode(out_dir, scored):
    for name, row in scored.items():
        result_dir = out_dir / name / "results"
        trace_dir = out_dir / name / "trace"
        result_dir.mkdir(parents=True, exist_ok=True)
        trace_dir.mkdir(parents=True, exist_ok=True)
        payload = {"id": row["id"], "outcome": row["outcome"], "stop_step": row["stop_step"]}
        (result_dir / (row["id"] + ".json")).write_text(json.dumps(payload, indent=2) + "\n")
        text = "".join(json.dumps(frame) + "\n" for frame in row["trace"])
        (trace_dir / (row["id"] + ".jsonl")).write_text(text)


def _summary_counts(rows):
    counts = {name: 0 for name in OUTCOMES}
    for row in rows:
        outcome = row["outcome"]
        if outcome not in counts:
            counts[outcome] = 0
        counts[outcome] += 1
    return counts


def write_summary(out_dir, thresholds, by_name, gated_outcomes):
    lines = []
    for name, _limit in thresholds:
        rows = by_name[name]
        counts = _summary_counts(rows.values())
        gated_only, filtered_only, _discordant, p_value, _num, _den = mcnemar_exact(
            gated_outcomes, rows,
        )
        changed = []
        for episode_id in sorted(rows):
            old = (gated_outcomes.get(episode_id) or {}).get("outcome")
            new = rows[episode_id]["outcome"]
            if old != new:
                changed.append(episode_id + " " + str(old) + " -> " + str(new))
        depth_calls = sum(row["depth_calls"] for row in rows.values())
        no_depth = sum(row["no_depth"] for row in rows.values())
        gate_calls = sum(row["gate_calls"] for row in rows.values())
        lines.append("threshold " + name)
        lines.append("success " + str(counts.get("success", 0)))
        lines.append("false_stop " + str(counts.get("false_stop", 0)))
        lines.append("stop_far " + str(counts.get("stop_far", 0)))
        lines.append("stop_empty " + str(counts.get("stop_empty", 0)))
        lines.append("miss " + str(counts.get("no_stop", 0) + counts.get("miss", 0)))
        lines.append("capped " + str(counts.get("capped", 0)))
        lines.append(
            "paired success vs gated: only gated " + str(gated_only)
            + ", only filtered " + str(filtered_only)
            + ", McNemar p " + format(p_value, ".6g")
        )
        lines.append("changed:")
        lines.extend(changed)
        lines.append("depth calls " + str(depth_calls))
        lines.append("no_depth frames " + str(no_depth))
        lines.append("new gate + C calls " + str(gate_calls))
        lines.append("")
    path = Path(out_dir) / "summary.txt"
    path.write_text("\n".join(lines))
    return path


def mismatch_line(gated_outcomes, rows):
    bad = []
    for episode_id in sorted(set(gated_outcomes) | set(rows)):
        old = gated_outcomes.get(episode_id) or {}
        got = rows.get(episode_id) or {}
        if old.get("outcome") != got.get("outcome") or old.get("stop_step") != got.get("stop_step"):
            bad.append(
                episode_id + " " + str(old.get("outcome")) + "->" + str(got.get("outcome"))
            )
    if not bad:
        return "none mismatches: 0"
    return "none mismatches: " + str(len(bad)) + " " + "; ".join(bad)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, nargs="+", required=True)
    parser.add_argument("--gated", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--thresholds", nargs="+", default=["2.0", "1.5", "none"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--extra-body", default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--confirm-k", type=int, default=2)
    parser.add_argument("--confirm-window", type=int, default=10)
    parser.add_argument("--max-frames", type=int, default=300)
    args = parser.parse_args(argv)
    extra_body = json.loads(args.extra_body) if args.extra_body else None
    thresholds = [parse_threshold(token) for token in args.thresholds]
    episodes = load_episodes(args.episodes)
    gated_steps, gated_outcomes = load_gated(args.gated)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    gate_cache = JsonlCache(out_dir / "gate_cache.jsonl")
    depth_cache = JsonlCache(out_dir / "depth_cache.jsonl")
    client = ClientHolder()

    def run(pair):
        episode, root = pair
        print(episode["id"], flush=True)
        scored = score_thresholds(
            episode, root, thresholds, gated_steps, gate_cache, depth_cache,
            client, args.model, extra_body, args.confirm_k, args.confirm_window, args.max_frames,
        )
        _write_episode(out_dir, scored)
        return scored

    if args.workers > 1:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            scored_rows = list(pool.map(run, episodes))
    else:
        scored_rows = [run(pair) for pair in episodes]
    by_name = {name: {} for name, _limit in thresholds}
    for scored in scored_rows:
        for name, row in scored.items():
            by_name[name][row["id"]] = row
    summary = write_summary(out_dir, thresholds, by_name, gated_outcomes)
    print("summary " + str(summary), flush=True)
    if any(name == "none" for name, _limit in thresholds):
        print(mismatch_line(gated_outcomes, by_name["none"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
