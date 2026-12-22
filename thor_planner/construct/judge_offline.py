"""Judge recorded episodes with C and the no-distance gate. Does not start the simulator."""

import argparse
import fcntl
import json
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from infer_offline import score_episode
from verifiers import VERIFIERS, dashscope_client, question_dimension

POSITIVE_PX = 100
POSITIVE_DIST = 1.5
LABELS = ("correct_accept", "wrong_accept", "correct_reject", "wrong_reject")


def is_positive(item):
    target = ((item.get("roles") or {}).get("target") or {})
    dist = target.get("dist")
    return (target.get("px") or 0) >= POSITIVE_PX and dist is not None and float(dist) <= POSITIVE_DIST


def nearest_visible(roles):
    """Closest role whose mask covers at least the positive-frame pixel count."""
    best = None
    for role, info in (roles or {}).items():
        dist = (info or {}).get("dist")
        if (info or {}).get("px", 0) < POSITIVE_PX or dist is None:
            continue
        if best is None or float(dist) < best[1]:
            best = (role, float(dist))
    return best


def decision_dimension(qa_trace):
    if not qa_trace:
        return "other"
    return question_dimension(qa_trace[-1].get("question"))


def gate_text(log):
    for call in log.get("calls") or []:
        if call.get("role") == "gate":
            raw = call.get("raw")
            return raw.strip() if isinstance(raw, str) else raw
    text = log.get("gate_answer")
    return text.strip() if isinstance(text, str) else text


def classify_frame(accepted, item, log):
    """One judged frame: label, dimension, and the nearest visible role on a wrong accept."""
    positive = is_positive(item)
    if accepted and positive:
        label = "correct_accept"
    elif accepted:
        label = "wrong_accept"
    elif positive:
        label = "wrong_reject"
    else:
        label = "correct_reject"
    qa = log.get("qa_trace") or []
    dimension = decision_dimension(qa)
    target = ((item.get("roles") or {}).get("target") or {})
    nearest = nearest_visible(item.get("roles")) if label == "wrong_accept" else None
    distance_questions = [
        entry.get("question") for entry in qa if question_dimension(entry.get("question")) == "distance"
    ]
    row = {
        "step": item.get("step"),
        "accepted": bool(accepted),
        "dimension": dimension,
        "label": label,
        "positive": positive,
        "gate_answer": gate_text(log) if positive else None,
        "nearest_role": None if nearest is None else nearest[0],
        "nearest_dist": None if nearest is None else nearest[1],
        "target_px": target.get("px"),
        "target_dist": target.get("dist"),
        "questions": [
            {"question": entry.get("question"), "dimension": question_dimension(entry.get("question"))}
            for entry in qa
        ],
        "distance_questions": distance_questions,
    }
    if "final_decision" in log:
        row["final_decision"] = bool(log.get("final_decision"))
        row["final_status"] = log.get("final_status")
    if "no_box" in log:
        row["gate_answer"] = log.get("gate_answer")
        row["boxes"] = log.get("boxes") or []
        row["box_results"] = log.get("box_results") or []
        row["accepted_box"] = log.get("accepted_box")
        row["no_box"] = bool(log.get("no_box"))
    if "localize_raw" in log:
        row["localize_raw"] = log.get("localize_raw")
    if "localize_status" in log:
        row["localize_status"] = log.get("localize_status")
    if "localize_attempts" in log:
        row["localize_attempts"] = list(log.get("localize_attempts") or [])
        row["localize_reasks"] = log.get("localize_reasks") or 0
        row["localize_final"] = log.get("localize_final")
    if log.get("localize_3d"):
        row["localize_3d"] = log.get("localize_3d")
    if log.get("invalid_after_retry"):
        row["invalid_after_retry"] = True
    if "fallback" in log:
        row["fallback"] = bool(log.get("fallback"))
    if log.get("frame_error"):
        row["frame_error"] = log.get("frame_error")
    row["call_usage"] = []
    for call in log.get("calls") or []:
        tokens = call.get("tokens") or {}
        row["call_usage"].append({
            "role": call.get("role"),
            "prompt_tokens": tokens.get("prompt", call.get("prompt_tokens")),
            "completion_tokens": tokens.get("completion", call.get("completion_tokens")),
            "reasoning_tokens": tokens.get("reasoning", call.get("reasoning_tokens")),
        })
    return row


def _decide(verifier, root, client, model, extra_body=None):
    fn = VERIFIERS[verifier]

    def decide(episode, item):
        try:
            result = fn(
                episode, root / item["frame"], client=client, model=model,
                extra_body=extra_body, step=item,
            )
        except Exception as exc:
            return False, {
                "calls": [], "tokens": 0, "latency": 0.0, "raw": "", "rounds": 0,
                "decision": "continue", "parse_fail": False, "qa_trace": [],
                "frame_error": repr(exc)[:300],
            }
        log = dict(result["log"])
        log["qa_trace"] = list(result.get("qa_trace") or [])
        log["distance_questions"] = list(log.get("distance_questions") or [
            entry.get("question") for entry in log["qa_trace"]
            if question_dimension(entry.get("question")) == "distance"
        ])
        failed = next((call.get("error") for call in log.get("calls") or [] if call.get("error")), None)
        if failed:
            log["frame_error"] = failed
            return False, log
        return result["accept"], log

    return decide


def episode_counts(frames):
    counts = {label: 0 for label in LABELS}
    wrong_reject = Counter()
    wrong_accept = Counter()
    gate_yes = gate_no = gate_other = 0
    distance_questions = 0
    positive = 0
    for frame in frames:
        counts[frame["label"]] += 1
        if frame["label"] == "wrong_reject":
            wrong_reject[frame["dimension"]] += 1
        elif frame["label"] == "wrong_accept":
            wrong_accept[frame["dimension"]] += 1
        distance_questions += len(frame.get("distance_questions") or [])
        if frame["positive"]:
            positive += 1
            answer = (frame.get("gate_answer") or "").strip().lower()
            if answer == "yes":
                gate_yes += 1
            elif answer == "no":
                gate_no += 1
            elif frame.get("gate_answer"):
                gate_other += 1
    return {
        "frames": len(frames),
        "positive": positive,
        "labels": counts,
        "wrong_reject": dict(wrong_reject),
        "wrong_accept": dict(wrong_accept),
        "distance_questions": distance_questions,
        "gate_yes": gate_yes,
        "gate_no": gate_no,
        "gate_other": gate_other,
    }


def judge_episode(episode, verifier, root, client, model, trace_path,
                  confirm_k=2, confirm_window=4, max_frames=None, extra_body=None):
    scored = score_episode(
        episode, _decide(verifier, root, client, model, extra_body),
        max_frames=max_frames, confirm_k=confirm_k, confirm_window=confirm_window,
    )
    frames = []
    stage_calls = Counter()
    stage_tokens = Counter()
    prompt_tokens = completion_tokens = reasoning_tokens = 0
    final_calls = 0
    final_status_2 = 0
    box_frames = Counter()
    boxes_judged = 0
    no_box_frames = 0
    saw_boxes = False
    localize_boxes = localize_empty = localize_parse_fail = 0
    fallback_frames = 0
    saw_localize = False
    final_counts = Counter()
    attempt_counts = Counter()
    localize_reasks = 0
    localize_invalid = 0
    localize_valid = 0
    localize_calls = 0
    classes = ("2d", "3d", "mixed", "empty", "parse_fail")
    for item, log in zip(episode.get("steps") or [], scored.get("log") or []):
        accepted = log.get("decision") == "stop"
        frames.append(classify_frame(accepted, item, log))
        if log.get("final_decision"):
            final_calls += 1
            if log.get("final_status") == 2:
                final_status_2 += 1
        status = log.get("localize_status")
        if status in ("boxes", "empty", "parse_fail", "invalid_after_retry") or "localize_raw" in log:
            saw_localize = True
        if status == "boxes":
            saw_boxes = True
            localize_boxes += 1
            boxes_judged += log.get("boxes_judged") or 0
            box_frames[min(3, len(log.get("boxes") or []))] += 1
        elif status == "empty":
            saw_boxes = True
            localize_empty += 1
            box_frames[0] += 1
            no_box_frames += 1
        elif status == "parse_fail" or log.get("localize_final") == "parse_fail":
            localize_parse_fail += 1
        if log.get("localize_final"):
            final_counts[log["localize_final"]] += 1
            localize_calls += 1
            if status in ("boxes", "empty"):
                localize_valid += 1
        for name in log.get("localize_attempts") or []:
            attempt_counts[name] += 1
        localize_reasks += log.get("localize_reasks") or 0
        if log.get("invalid_after_retry"):
            localize_invalid += 1
        if log.get("fallback"):
            fallback_frames += 1
        for call in log.get("calls") or []:
            role = call.get("role") or "other"
            stage_calls[role] += 1
            tokens = call.get("tokens") or {}
            prompt = tokens.get("prompt") if tokens.get("prompt") is not None else call.get("prompt_tokens")
            completion = tokens.get("completion") if tokens.get("completion") is not None else call.get("completion_tokens")
            reasoning = tokens.get("reasoning") if "reasoning" in tokens else call.get("reasoning_tokens")
            stage_tokens[role] += (prompt or 0) + (completion or 0)
            prompt_tokens += prompt or 0
            completion_tokens += completion or 0
            reasoning_tokens += reasoning or 0
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("w", encoding="utf-8") as handle:
        for frame in frames:
            handle.write(json.dumps(frame) + "\n")
    counts = episode_counts(frames)
    row = {
        "id": episode.get("id"),
        "seed": episode.get("seed"),
        "room": episode.get("room"),
        "scene": episode.get("scene"),
        "level": episode.get("level"),
        "type": episode.get("type"),
        "config": verifier,
        "outcome": scored.get("outcome"),
        "stop_step": scored.get("stop_step"),
        "frames_sent": scored.get("frames_sent"),
        "calls": scored.get("calls"),
        "total_tokens": scored.get("total_tokens"),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "stage_calls": dict(stage_calls),
        "stage_tokens": dict(stage_tokens),
        "final_decision_calls": final_calls,
        "final_status_2": final_status_2,
        "classification": counts,
    }
    if saw_boxes:
        row["box_frames"] = {str(count): box_frames[count] for count in range(4)}
        row["boxes_judged"] = boxes_judged
        row["no_box_frames"] = no_box_frames
    if saw_localize:
        row["localize_boxes"] = localize_boxes
        row["localize_empty"] = localize_empty
        row["localize_parse_fail"] = localize_parse_fail
        row["fallback_frames"] = fallback_frames
        row["localize_final_counts"] = {name: final_counts[name] for name in classes}
        row["localize_attempt_counts"] = {name: attempt_counts[name] for name in classes}
        row["localize_reasks"] = localize_reasks
        row["localize_invalid"] = localize_invalid
        row["localize_valid"] = localize_valid
        row["localize_calls"] = localize_calls
    return row


def write_summary(root, configs, confirm_k=2, confirm_window=4):
    """One table per config, from every result file already stored."""
    rows = []
    results = Path(root) / "results"
    if results.is_dir():
        for path in sorted(results.glob("*.json")):
            rows.append(json.loads(path.read_text()))
    lines = [
        "# Offline judge",
        "",
        f"Stop rule: {confirm_k} accepts inside {confirm_window} frames. Each judged frame is logged.",
        "",
    ]
    for config in configs:
        group = [row for row in rows if row.get("config") == config]
        lines.append(f"## {config}")
        lines.append("")
        lines.append(f"Episodes {len(group)}.")
        outcomes = Counter(row.get("outcome") for row in group)
        if outcomes:
            lines.append("Outcomes: " + ", ".join(f"{name} {n}" for name, n in sorted(outcomes.items()) if name))
        wrong_reject = Counter()
        wrong_accept = Counter()
        positive = gate_yes = gate_no = gate_other = distance_questions = 0
        for row in group:
            stats = row.get("classification") or {}
            wrong_reject.update(stats.get("wrong_reject") or {})
            wrong_accept.update(stats.get("wrong_accept") or {})
            positive += stats.get("positive") or 0
            gate_yes += stats.get("gate_yes") or 0
            gate_no += stats.get("gate_no") or 0
            gate_other += stats.get("gate_other") or 0
            distance_questions += stats.get("distance_questions") or 0
        dimensions = sorted(set(wrong_reject) | set(wrong_accept) | {
            "object", "distance", "open", "on", "dirty", "filled", "support", "near", "other",
        })
        lines += ["", "| dimension | wrong reject | wrong accept |", "|---|---:|---:|"]
        for name in dimensions:
            lines.append(f"| {name} | {wrong_reject[name]} | {wrong_accept[name]} |")
        calls = sum(row.get("calls") or 0 for row in group)
        prompt_total = sum(row.get("prompt_tokens") or 0 for row in group)
        completion_total = sum(row.get("completion_tokens") or 0 for row in group)
        reasoning_total = sum(row.get("reasoning_tokens") or 0 for row in group)
        tasks = len(group)

        def _mean(total):
            return format(total / tasks, ".1f") if tasks else "0"

        lines += [
            "",
            f"Positive frames: {positive}. Gate yes: {gate_yes}. Gate no: {gate_no}. Gate other: {gate_other}.",
            f"Distance questions asked: {distance_questions}.",
            f"Calls: {calls}. Mean calls per task: {_mean(calls)}.",
            f"Prompt tokens: {prompt_total}. Mean prompt tokens per task: {_mean(prompt_total)}.",
            f"Completion tokens: {completion_total}. Mean completion tokens per task: {_mean(completion_total)}.",
            f"Reasoning tokens: {reasoning_total}. Mean reasoning tokens per task: {_mean(reasoning_total)}.",
            "",
        ]
        if any("final_decision_calls" in row for row in group):
            final_calls = sum(row.get("final_decision_calls") or 0 for row in group)
            final_yes = sum(row.get("final_status_2") or 0 for row in group)
            stage_calls = Counter()
            stage_tokens = Counter()
            for row in group:
                stage_calls.update(row.get("stage_calls") or {})
                stage_tokens.update(row.get("stage_tokens") or {})
            lines += [
                f"Final decision calls: {final_calls}. Status 2: {final_yes}.",
                "Calls by stage: " + ", ".join(f"{name} {stage_calls[name]}" for name in sorted(stage_calls)) + ".",
                "Tokens by stage: " + ", ".join(f"{name} {stage_tokens[name]}" for name in sorted(stage_tokens)) + ".",
                "",
            ]
        if any("box_frames" in row for row in group):
            counts = Counter()
            judged = no_box = 0
            for row in group:
                counts.update(row.get("box_frames") or {})
                judged += row.get("boxes_judged") or 0
                no_box += row.get("no_box_frames") or 0
            lines += [
                "Frames with 0 boxes: " + str(counts["0"]) + ". 1 box: " + str(counts["1"])
                + ". 2 boxes: " + str(counts["2"]) + ". 3 boxes: " + str(counts["3"]) + ".",
                f"Boxes judged: {judged}. No box: {no_box}.",
                "",
            ]
        if any("localize_parse_fail" in row for row in group):
            boxes = empty = failed = fallback = 0
            for row in group:
                boxes += row.get("localize_boxes") or 0
                empty += row.get("localize_empty") or 0
                failed += row.get("localize_parse_fail") or 0
                fallback += row.get("fallback_frames") or 0
            lines += [
                f"Localize replies: boxes {boxes}. empty {empty}. parse_fail {failed}.",
                f"Fallback frames: {fallback}.",
                "",
            ]
        if any("localize_final_counts" in row for row in group):
            finals = Counter()
            attempts = Counter()
            reasks = valid = calls_n = invalid = 0
            for row in group:
                finals.update(row.get("localize_final_counts") or {})
                attempts.update(row.get("localize_attempt_counts") or {})
                reasks += row.get("localize_reasks") or 0
                valid += row.get("localize_valid") or 0
                calls_n += row.get("localize_calls") or 0
                invalid += row.get("localize_invalid") or 0
            names = ("2d", "3d", "mixed", "empty", "parse_fail")
            lines += [
                "Localize final: " + ". ".join(name + " " + str(finals[name]) for name in names) + ".",
                "Localize attempts: " + ". ".join(name + " " + str(attempts[name]) for name in names) + ".",
                "Re-asks: " + str(reasks) + ". Valid 2D or empty: " + str(valid) + " of " + str(calls_n)
                + ". Invalid after retry: " + str(invalid) + ".",
                "",
            ]
    text = "\n".join(lines)
    path = Path(root) / "summary.md"
    lock_path = Path(root) / ".summary.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path.write_text(text)
    return path


def localize_stop(tasks_finished, parse_fail, replies):
    """True once three tasks are done and parse_fail is more than 20% of localize replies."""
    return tasks_finished >= 3 and replies > 0 and parse_fail * 5 > replies


def localize_valid_stop(tasks_finished, valid, calls):
    """True once three tasks are done and fewer than half the localize calls are valid 2D or empty."""
    return tasks_finished >= 3 and calls > 0 and valid * 2 < calls


class LocalizeGuard:
    """Stop the job after the first three tasks if localization is not usually valid."""

    def __init__(self):
        self.lock = threading.Lock()
        self.finished = 0
        self.boxes = 0
        self.empty = 0
        self.parse_fail = 0
        self.valid = 0
        self.calls = 0
        self.stop = False
        self.message = ""

    def note(self, row):
        with self.lock:
            self.finished += 1
            self.boxes += row.get("localize_boxes") or 0
            self.empty += row.get("localize_empty") or 0
            self.parse_fail += row.get("localize_parse_fail") or 0
            self.valid += row.get("localize_valid") or 0
            self.calls += row.get("localize_calls") or 0
            replies = self.boxes + self.empty + self.parse_fail
            if not self.stop and localize_valid_stop(self.finished, self.valid, self.calls):
                self.stop = True
                pct = 100.0 * self.valid / self.calls
                self.message = (
                    "Stopping: valid 2D or empty localize calls are " + str(self.valid) + " of "
                    + str(self.calls) + " (" + format(pct, ".1f") + "%), below 50%, after "
                    + str(self.finished) + " tasks."
                )
                print(self.message, flush=True)
            elif not self.stop and localize_stop(self.finished, self.parse_fail, replies):
                self.stop = True
                pct = 100.0 * self.parse_fail / replies
                self.message = (
                    "Stopping: localize parse_fail is " + str(self.parse_fail) + " of " + str(replies)
                    + " replies (" + format(pct, ".1f") + "%), above 20%, after " + str(self.finished)
                    + " tasks."
                )
                print(self.message, flush=True)
        return self.stop


def shard_episodes(episodes, shard, shards):
    return [episode for index, episode in enumerate(episodes) if index % shards == shard]


def select_episodes(episodes, ids=None, regenerated=False):
    chosen = episodes
    if ids:
        wanted = set(ids)
        chosen = [episode for episode in chosen if episode.get("id") in wanted]
    if regenerated:
        chosen = [episode for episode in chosen if episode.get("regenerated")]
    return chosen


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--configs", nargs="+", default=["active", "gated_nodist"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--ids", nargs="*", help="Judge only these episode ids, in file order")
    parser.add_argument("--regenerated", action="store_true",
                        help="Judge only episodes marked regenerated")
    parser.add_argument("--extra-body", default=None,
                        help="JSON object passed through on each model call, such as a thinking flag")
    parser.add_argument("--confirm-k", type=int, default=2)
    parser.add_argument("--confirm-window", type=int, default=4)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    extra_body = json.loads(args.extra_body) if args.extra_body else None
    missing = [name for name in args.configs if name not in VERIFIERS]
    if missing:
        parser.error("unknown config: " + ", ".join(missing))
    episodes = []
    for line in args.episodes.read_text().splitlines():
        if line.strip():
            episodes.append(json.loads(line))
    episodes = select_episodes(episodes, args.ids, args.regenerated)
    mine = shard_episodes(episodes, args.shard, args.shards)
    root = Path(args.episodes).resolve().parent
    out = args.out_dir
    (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "trace").mkdir(parents=True, exist_ok=True)
    client = dashscope_client()
    guard = LocalizeGuard()

    def run(episode):
        if guard.stop:
            return
        try:
            for config in args.configs:
                if guard.stop:
                    return
                dest = out / "results" / f"{episode['id']}_{config}.json"
                if dest.exists():
                    print(f"{episode['id']} {config} cached", flush=True)
                    if config == "c2":
                        guard.note(json.loads(dest.read_text()))
                    continue
                print(f"{episode['id']} {config}", flush=True)
                row = judge_episode(
                    episode, config, root, client, args.model,
                    out / "trace" / f"{episode['id']}_{config}.jsonl",
                    confirm_k=args.confirm_k, confirm_window=args.confirm_window,
                    max_frames=args.max_frames, extra_body=extra_body,
                )
                dest.write_text(json.dumps(row, indent=2) + "\n")
                if config == "c2":
                    guard.note(row)
        except Exception as exc:
            print(f"{episode.get('id')} error {exc!r}", flush=True)

    if args.workers > 1:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run, mine))
    else:
        for episode in mine:
            run(episode)
    summary = write_summary(out, args.configs, args.confirm_k, args.confirm_window)
    print(f"summary {summary}", flush=True)
    if guard.stop:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
