"""Score saved episodes with a verifier. Does not start the simulator."""

import argparse
import json
from collections import Counter
from pathlib import Path

from run_live import _print_summary, judge
from verifiers import VERIFIERS

SPEC_KEYS = ("kinds", "req", "anchor", "type")


def _read_jsonl(path):
    rows = []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _questions_by_task(episodes_path):
    path = Path(episodes_path).parent / "questions.jsonl"
    found = {}
    if not path.exists():
        return found
    for row in _read_jsonl(path):
        meta = row.get("meta") or {}
        task_id = meta.get("task")
        if task_id and task_id not in found:
            found[task_id] = meta
    return found


def task_spec(episode, metas):
    meta = metas.get(episode.get("id"), {})
    spec = {}
    for key in SPEC_KEYS:
        if key in episode:
            spec[key] = episode[key]
        else:
            spec[key] = meta.get(key)
    return spec


def score_episode(episode, verifier, root, http, metas):
    frames = episode.get("frames") or {}
    if not isinstance(frames, dict) or not frames:
        copied = dict(episode)
        copied["verifier"] = verifier
        copied["calls"] = []
        return copied
    spec = task_spec(episode, metas)
    decide = VERIFIERS[verifier]
    calls = []
    outcome = "no_stop"
    stopped_role = None
    checked = 0
    for role in episode["order"]:
        if role not in frames:
            continue
        checked += 1
        result = decide(episode, role, spec, root / frames[role], http)
        calls.extend(result["calls"])
        if result["accept"]:
            outcome = "stop"
            stopped_role = role
            break
    success, false_stop = judge(episode["variant"], outcome, stopped_role)
    scored = dict(episode)
    scored.update({
        "verifier": verifier,
        "outcome": outcome,
        "stopped_role": stopped_role,
        "success": success,
        "false_stop": false_stop,
        "n_verifications": checked,
        "calls": calls,
    })
    return scored


def score(episodes_path, verifier, out_path, http=None):
    root = Path(episodes_path).resolve().parent
    metas = _questions_by_task(episodes_path)
    rows = [
        score_episode(episode, verifier, root, http, metas)
        for episode in _read_jsonl(episodes_path)
    ]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    fails = Counter()
    for row in rows:
        for call in row.get("calls") or []:
            if call.get("parse_fail"):
                fails["parse_fail"] += 1
    levels = list(dict.fromkeys(row["level"] for row in rows))
    summary = [{**row, "group": verifier} for row in rows]
    _print_summary(summary, levels, [verifier], fails)
    return rows


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Score saved episodes without the simulator.")
    parser.add_argument("--episodes", required=True)
    parser.add_argument("--verifier", required=True, choices=sorted(VERIFIERS))
    parser.add_argument("--out", required=True)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    score(args.episodes, args.verifier, args.out)


if __name__ == "__main__":
    main()
