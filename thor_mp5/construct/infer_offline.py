"""Score recorded episodes with a verifier. Does not start the simulator."""

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from run_live import judge
from verifiers import VERIFIERS, dashscope_client


def _read_jsonl(path):
    rows = []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def score_episode(episode, decide, max_frames=None):
    started = time.perf_counter()
    steps = list(episode.get("steps") or [])
    limited = steps if max_frames is None else steps[:max_frames]
    logs = []
    stop_step = None
    roles = None
    for item in limited:
        accepted, log = decide(episode, item)
        log = dict(log)
        log["step"] = item["step"]
        logs.append(log)
        if accepted:
            stop_step = item["step"]
            roles = item.get("roles")
            break
    hit_cap = max_frames is not None and stop_step is None and len(steps) > len(limited)
    if hit_cap:
        outcome, kind = "capped", None
    else:
        outcome, kind = judge(roles, episode.get("violates"), stop_step)
    frames_sent = len(logs)
    n_calls = sum(len(frame.get("calls") or []) for frame in logs)
    total_tokens = sum(frame.get("tokens") or 0 for frame in logs)
    scored = dict(episode)
    scored.update({
        "stop_step": stop_step,
        "outcome": outcome,
        "kind": kind,
        "log": logs,
        "frames_sent": frames_sent,
        "calls": n_calls,
        "rounds_per_frame": [frame.get("rounds", len(frame.get("calls") or [])) for frame in logs],
        "total_tokens": total_tokens,
        "wall_time": time.perf_counter() - started,
    })
    return scored


def _decide(verifier, root, http, client=None, model=None):
    fn = VERIFIERS[verifier]

    def decide(episode, item):
        result = fn(episode, root / item["frame"], http, client=client, model=model)
        return result["accept"], result["log"]

    return decide


def _summary(rows):
    judged = [row for row in rows if row.get("outcome") != "capped"]
    cells = []
    seen = set()
    for row in judged:
        key = (row.get("room"), row.get("level"))
        if key not in seen:
            seen.add(key)
            cells.append(key)
    for room, level in cells:
        group = [row for row in judged if row.get("room") == room and row.get("level") == level]
        count = len(group)
        def rate(name):
            if count == 0:
                return 0.0
            return sum(row["outcome"] == name for row in group) / count
        calls = []
        tokens = []
        kinds = Counter()
        for row in group:
            n_calls = sum(len(frame.get("calls") or []) for frame in row.get("log") or [])
            n_tokens = sum(frame.get("tokens") or 0 for frame in row.get("log") or [])
            calls.append(n_calls)
            tokens.append(n_tokens)
            if row["outcome"] == "false_stop" and row.get("kind"):
                kinds[row["kind"]] += 1
        mean_calls = sum(calls) / count if count else 0.0
        mean_tokens = sum(tokens) / count if count else 0.0
        print(
            f"room={room} level={level} n={count} success={rate('success'):.4f} "
            f"false_stop={rate('false_stop'):.4f} stop_far={rate('stop_far'):.4f} "
            f"stop_empty={rate('stop_empty'):.4f} no_stop={rate('no_stop'):.4f} "
            f"mean_calls={mean_calls:.2f} mean_tokens={mean_tokens:.2f}",
            flush=True,
        )
        for kind in sorted(kinds):
            print(f"room={room} level={level} false_stop_{kind}={kinds[kind] / count:.4f}", flush=True)
    frames = sum(row.get("frames_sent") or 0 for row in rows)
    calls = sum(row.get("calls") or 0 for row in rows)
    tokens = sum(row.get("total_tokens") or 0 for row in rows)
    wall = sum(row.get("wall_time") or 0.0 for row in rows)
    mean = (wall / frames) if frames else 0.0
    capped = sum(row.get("outcome") == "capped" for row in rows)
    print(
        f"frames={frames} calls={calls} tokens={tokens} wall_s={wall:.2f} "
        f"mean_s_per_frame={mean:.2f} capped={capped}",
        flush=True,
    )


def _select(episodes, ids):
    if not ids:
        return episodes
    wanted = set(ids)
    return [episode for episode in episodes if episode.get("id") in wanted]


def score(episodes_path, verifier, out_path, http=None, decide=None, client=None, model=None,
          ids=None, max_frames=None, workers=1):
    root = Path(episodes_path).resolve().parent
    choose = decide or _decide(verifier, root, http, client, model)
    episodes = _select(_read_jsonl(episodes_path), ids)
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(lambda episode: score_episode(episode, choose, max_frames), episodes))
    else:
        rows = [score_episode(episode, choose, max_frames) for episode in episodes]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    _summary(rows)
    return rows


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Score recorded episodes without the simulator.")
    parser.add_argument("--episodes", required=True)
    parser.add_argument("--verifier", required=True, choices=sorted(VERIFIERS))
    parser.add_argument("--model", required=True)
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", required=True)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    score(
        args.episodes, args.verifier, args.out,
        client=dashscope_client(), model=args.model, ids=args.ids,
        max_frames=args.max_frames, workers=args.workers,
    )


if __name__ == "__main__":
    main()
