"""Compare C, gated, rule changes, and the two per-instance runs. No model calls."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

COLUMNS = ("C", "gated", "rules", "v2", "v3")
TITLES = {
    "C": "C",
    "gated": "gated",
    "rules": "rule changes",
    "v2": "per-instance v2",
    "v3": "per-instance v3",
}
CLASSES = ("2d", "3d", "mixed", "empty", "parse_fail")
LABELS = ("correct_accept", "wrong_accept", "correct_reject", "wrong_reject")


def load_jsonl(paths):
    rows = {}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row["id"]] = row
    return rows


def load_results(root):
    rows = {}
    results = Path(root) / "results"
    if not results.is_dir():
        return rows
    for path in sorted(results.glob("*.json")):
        row = json.loads(path.read_text())
        rows[row["id"]] = row
    return rows


def load_traces(root):
    frames = {}
    trace = Path(root) / "trace"
    if not trace.is_dir():
        return frames
    for path in sorted(trace.glob("*.jsonl")):
        episode_id = path.name.rsplit("_", 1)[0]
        parsed = []
        for line in path.read_text().splitlines():
            if line.strip():
                parsed.append(json.loads(line))
        frames[episode_id] = parsed
    return frames


def mcnemar_exact(left, right):
    """Exact McNemar on success vs not. Returns gated-only, v3-only, n, and p."""
    ids = sorted(set(left) & set(right))
    gated_only = v3_only = 0
    for episode_id in ids:
        gated_success = left[episode_id].get("outcome") == "success"
        v3_success = right[episode_id].get("outcome") == "success"
        if gated_success and not v3_success:
            gated_only += 1
        elif v3_success and not gated_success:
            v3_only += 1
    discordant = gated_only + v3_only
    if discordant == 0:
        return gated_only, v3_only, 0, 1.0, 1, 1
    smaller = min(gated_only, v3_only)
    total = sum(math.comb(discordant, index) for index in range(smaller + 1))
    denominator = 2 ** discordant
    numerator = min(denominator, 2 * total)
    return gated_only, v3_only, discordant, numerator / denominator, numerator, denominator


def _mean(values):
    if not values:
        return None
    return sum(values) / len(values)


def _fmt(value):
    if value is None:
        return "-"
    return format(value, ".1f")


def path_counts(frames):
    box = Counter()
    fallback = Counter()
    for episode_frames in frames.values():
        for frame in episode_frames:
            if frame.get("localize_status") == "boxes":
                box["frames"] += 1
                if frame.get("positive"):
                    box["positive"] += 1
                box[frame.get("label") or "other"] += 1
            if frame.get("fallback"):
                fallback["frames"] += 1
                if frame.get("positive"):
                    fallback["positive"] += 1
                fallback[frame.get("label") or "other"] += 1
    return box, fallback


def _path_line(title, counts):
    frames = counts["frames"]
    correct = counts["correct_accept"] + counts["correct_reject"]
    share = "-" if frames == 0 else str(correct) + "/" + str(frames)
    parts = [
        title + ": frames " + str(frames),
        "positive " + str(counts["positive"]),
    ]
    for label in LABELS:
        parts.append(label.replace("_", " ") + " " + str(counts[label]))
    parts.append("correct " + share)
    return ". ".join(parts) + "."


def _class_line(title, counts):
    return title + ": " + ". ".join(name + " " + str(counts.get(name) or 0) for name in CLASSES) + "."


def report(sources, traces):
    """sources maps a column name to episode rows. traces maps v2 and v3 to frame lists."""
    lines = []
    ids = sorted(set().union(*(rows.keys() for rows in sources.values())))
    header = ["task"] + [TITLES[name] for name in COLUMNS if name in sources]
    lines.append("\t".join(header))
    for episode_id in ids:
        cells = [episode_id]
        for name in COLUMNS:
            if name not in sources:
                continue
            row = sources[name].get(episode_id) or {}
            cells.append(row.get("outcome") or "-")
        lines.append("\t".join(cells))
    lines.append("")
    lines.append("Outcome counts")
    for name in COLUMNS:
        if name not in sources:
            continue
        counts = Counter(row.get("outcome") for row in sources[name].values())
        text = ", ".join(label + " " + str(counts[label]) for label in sorted(counts) if label)
        lines.append(TITLES[name] + " (" + str(len(sources[name])) + "): " + text)
    lines.append("")
    if "gated" in sources and "v3" in sources:
        gated_only, v3_only, discordant, probability, numerator, denominator = mcnemar_exact(
            sources["gated"], sources["v3"],
        )
        paired = len(set(sources["gated"]) & set(sources["v3"]))
        lines.append(
            "McNemar gated vs v3, success vs not. Paired " + str(paired)
            + ". Gated only " + str(gated_only) + ". v3 only " + str(v3_only)
            + ". n " + str(discordant) + ". p " + format(probability, ".6f")
            + " (" + str(numerator) + "/" + str(denominator) + ")."
        )
        lines.append("")
    for name in ("v2", "v3"):
        rows = list((sources.get(name) or {}).values())
        if not rows:
            continue
        lines.append("Localize statistics " + TITLES[name])
        finals = Counter()
        attempts = Counter()
        reasks = box = fallback = valid = calls_n = invalid = 0
        stage_calls = Counter()
        stage_tokens = Counter()
        for row in rows:
            finals.update(row.get("localize_final_counts") or {})
            attempts.update(row.get("localize_attempt_counts") or {})
            reasks += row.get("localize_reasks") or 0
            box += row.get("localize_boxes") or 0
            fallback += row.get("fallback_frames") or 0
            valid += row.get("localize_valid") or 0
            calls_n += row.get("localize_calls") or 0
            invalid += row.get("localize_invalid") or 0
            stage_calls.update(row.get("stage_calls") or {})
            stage_tokens.update(row.get("stage_tokens") or {})
        if any(finals.values()) or any(row.get("localize_final_counts") for row in rows):
            lines.append(_class_line("Final", finals))
            lines.append(_class_line("Attempts", attempts))
            lines.append(
                "Re-asks " + str(reasks) + ". Valid 2D or empty " + str(valid) + " of " + str(calls_n)
                + ". Invalid after retry " + str(invalid) + "."
            )
        lines.append(
            "Box path frames " + str(box) + ". Fallback frames " + str(fallback)
            + ". empty " + str(sum(row.get("localize_empty") or 0 for row in rows))
            + ". parse_fail " + str(sum(row.get("localize_parse_fail") or 0 for row in rows)) + "."
        )
        if stage_calls:
            lines.append(
                "Calls by stage: " + ", ".join(label + " " + str(stage_calls[label]) for label in sorted(stage_calls)) + "."
            )
            lines.append(
                "Tokens by stage: " + ", ".join(label + " " + str(stage_tokens[label]) for label in sorted(stage_tokens)) + "."
            )
        lines.append("Per task")
        for row in sorted(rows, key=lambda item: item.get("id") or ""):
            final = row.get("localize_final_counts") or {}
            attempt = row.get("localize_attempt_counts") or {}
            stages = row.get("stage_calls") or {}
            tokens = row.get("stage_tokens") or {}
            lines.append(
                str(row.get("id"))
                + " final " + " ".join(name + " " + str(final.get(name) or 0) for name in CLASSES)
                + " attempts " + " ".join(name + " " + str(attempt.get(name) or 0) for name in CLASSES)
                + " reasks " + str(row.get("localize_reasks") or 0)
                + " box " + str(row.get("localize_boxes") or 0)
                + " fallback " + str(row.get("fallback_frames") or 0)
                + " calls " + " ".join(label + " " + str(stages[label]) for label in sorted(stages))
                + " tokens " + " ".join(label + " " + str(tokens[label]) for label in sorted(tokens))
            )
        lines.append("")
    for name in ("v2", "v3"):
        if name not in traces:
            continue
        box, fallback = path_counts(traces[name])
        lines.append(_path_line(TITLES[name] + " box path", box))
        lines.append(_path_line(TITLES[name] + " fallback", fallback))
    lines.append("")
    lines.append("Mean calls per task: " + ", ".join(
        TITLES[name] + " " + _fmt(_mean([row.get("calls") for row in sources[name].values() if row.get("calls") is not None]))
        for name in COLUMNS if name in sources
    ))
    lines.append("Mean tokens per task: " + ", ".join(
        TITLES[name] + " " + _fmt(_mean([
            row.get("total_tokens") for row in sources[name].values() if row.get("total_tokens") is not None
        ]))
        for name in COLUMNS if name in sources
    ))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c", nargs="+", type=Path, required=True)
    parser.add_argument("--gated", type=Path, required=True)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--v2", type=Path, required=True)
    parser.add_argument("--v3", type=Path, required=True)
    args = parser.parse_args(argv)
    sources = {
        "C": load_jsonl(args.c),
        "gated": load_results(args.gated),
        "rules": load_results(args.rules),
        "v2": load_results(args.v2),
        "v3": load_results(args.v3),
    }
    traces = {"v2": load_traces(args.v2), "v3": load_traces(args.v3)}
    print(report(sources, traces))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
