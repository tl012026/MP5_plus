"""Score stored localize boxes against rendered instance masks. No model calls."""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path


LABELS = ("box on target", "box on distractor", "box elsewhere", "partial")
PX_BINS = ("100-999", "1000-4999", "5000+", "under 100")
DIST_BINS = ("<1.0", "1.0-1.5", ">1.5")
ATTEMPTS = ("2D", "3D", "mixed", "empty", "parse_fail")
QUESTION_KINDS = (
    "identity", "state", "placement", "nearby", "distance", "contrastive check", "other", "none",
)


def iou(box_a, box_b):
    """Intersection over union for two [x1, y1, x2, y2] boxes."""
    overlap_x = max(0.0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))
    overlap_y = max(0.0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
    inter = overlap_x * overlap_y
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def rescale_box(box):
    """Multiply a box by 1000 when every value is at most 1. Return the box and the flag."""
    values = [float(value) for value in box]
    if values and all(value <= 1 for value in values):
        return [value * 1000.0 for value in values], True
    return values, False


def _numeric_box(value):
    if not isinstance(value, (list, tuple)) or not value:
        return None
    numbers = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        number = float(item)
        if not math.isfinite(number):
            return None
        numbers.append(number)
    return numbers


def _box_kind(numbers):
    if len(numbers) == 9:
        return "3d"
    if len(numbers) == 4 and all(0 <= number <= 1000 for number in numbers):
        return "2d"
    return "bad"


def classify_reply(raw):
    """Same five classes as the localize log: 2d, 3d, mixed, empty, parse_fail."""
    text = re.sub(r"```(?:json|JSON)?", "", raw or "").strip()
    starts = [index for index in (text.find("{"), text.find("[")) if index >= 0]
    if not starts:
        return "parse_fail"
    try:
        data, _end = json.JSONDecoder().raw_decode(text[min(starts):])
    except json.JSONDecodeError:
        return "parse_fail"
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict) and isinstance(data.get("objects"), list):
        items = data["objects"]
    elif isinstance(data, dict) and "bbox_2d" in data:
        items = [data]
    else:
        return "parse_fail"
    vectors = []
    malformed = False
    for item in items:
        if not isinstance(item, dict) or "bbox_2d" not in item:
            continue
        numbers = _numeric_box(item.get("bbox_2d"))
        if numbers is None:
            malformed = True
            continue
        vectors.append(numbers)
    if not vectors and not malformed:
        return "empty"
    kinds = [_box_kind(box) for box in vectors]
    if malformed or any(kind == "bad" for kind in kinds) or ("2d" in kinds and "3d" in kinds):
        return "mixed"
    if kinds and all(kind == "3d" for kind in kinds):
        return "3d"
    if kinds and all(kind == "2d" for kind in kinds):
        return "2d"
    return "mixed"


def attempt_class(frame):
    """Class of the first localize attempt. A stored list wins over re-parsing the final reply."""
    attempts = frame.get("localize_attempts") or []
    if attempts:
        label = attempts[0]
    else:
        label = classify_reply(frame.get("localize_raw"))
    return {"2d": "2D", "3d": "3D"}.get(label, label)


def frame_label(model_boxes, instances):
    """Primary label, whether the target was missed, and the best IoU with any instance."""
    best_target = 0.0
    best_other = 0.0
    best_any = 0.0
    for box in model_boxes:
        for inst in instances:
            score = iou(box, inst["bbox_2d"])
            best_any = max(best_any, score)
            if inst.get("role") == "target":
                best_target = max(best_target, score)
            else:
                best_other = max(best_other, score)
    on_target = best_target >= 0.5
    if on_target:
        label = "box on target"
    elif best_other >= 0.5:
        label = "box on distractor"
    elif best_any < 0.3:
        label = "box elsewhere"
    else:
        label = "partial"
    target = next((inst for inst in instances if inst.get("role") == "target" and (inst.get("px") or 0) >= 100), None)
    missed = target is not None and not on_target
    return label, missed, best_any


def question_kind(question):
    """Group the last question into the per-instance checklist categories."""
    text = question or ""
    if re.search(r"\b(?:definitely|similar shape|not another)\b", text, re.I):
        return "contrastive check"
    if re.search(r"\bwhat is\b", text, re.I) and "red box" in text.lower():
        return "identity"
    if re.search(r"\b(?:how far|how close|distance|met(?:er|re)s?)\b", text, re.I):
        return "distance"
    if re.search(r"\b(?:next to|beside|nearby|near)\b", text, re.I):
        return "nearby"
    if re.search(r"\b(?:open|closed|ajar|dirty|clean|filled|empty|liquid|turned on|turned off)\b", text, re.I):
        return "state"
    if re.search(r"\b(?:on the|counter|sink|table|sofa|bed|desk|shelf|cabinet|dresser)\b", text, re.I):
        return "placement"
    if not text.strip():
        return "none"
    return "other"


def px_bin(px):
    if px is None:
        return "missing"
    value = float(px)
    if value < 100:
        return "under 100"
    if value < 1000:
        return "100-999"
    if value < 5000:
        return "1000-4999"
    return "5000+"


def dist_bin(dist):
    if dist is None:
        return "missing"
    value = float(dist)
    if value < 1.0:
        return "<1.0"
    if value <= 1.5:
        return "1.0-1.5"
    return ">1.5"


def _last_question(frame):
    questions = frame.get("questions") or []
    if not questions:
        return ""
    last = questions[-1]
    if isinstance(last, dict):
        return last.get("question") or ""
    return str(last)


def load_masks(mask_dir):
    found = {}
    root = Path(mask_dir)
    for path in sorted(root.glob("*.jsonl")):
        if path.name == "skipped.jsonl":
            continue
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            found[(row.get("id"), row.get("step"))] = row
    return found


def load_traces(trace_dir, suffix):
    frames = []
    root = Path(trace_dir) / "trace"
    for path in sorted(root.glob("*" + suffix)):
        episode_id = path.name[: -len(suffix)]
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            row["id"] = episode_id
            frames.append(row)
    return frames


def _accepted(frame):
    if "accepted" in frame:
        return bool(frame.get("accepted"))
    return frame.get("label") in ("correct_accept", "wrong_accept")


def score_run(name, frames, masks, gated):
    """One run's rows. Frames without a mask are counted and left out of the tables."""
    rows = []
    missing = 0
    rescaled = 0
    for frame in frames:
        if frame.get("localize_status") != "boxes":
            continue
        mask = masks.get((frame.get("id"), frame.get("step")))
        if mask is None:
            missing += 1
            continue
        boxes = []
        flagged = False
        for box in frame.get("boxes") or []:
            scaled, flag = rescale_box(box)
            boxes.append(scaled)
            flagged = flagged or flag
        if flagged:
            rescaled += 1
        label, missed, _best = frame_label(boxes, mask.get("instances") or [])
        target_px = mask.get("target_px")
        target_dist = mask.get("target_dist")
        positive = (target_px or 0) >= 100 and target_dist is not None and float(target_dist) <= 1.5
        edge = mask.get("target_edge")
        edge_bin = "target not in view" if edge is None else ("edge" if edge else "not edge")
        rows.append({
            "id": frame.get("id"),
            "step": frame.get("step"),
            "label": label,
            "missed": missed,
            "accepted": _accepted(frame),
            "positive": positive,
            "px": px_bin(target_px),
            "edge": edge_bin,
            "dist": dist_bin(target_dist),
            "n": str(mask.get("n_same_type")),
            "type": mask.get("type") or "missing",
            "attempt": attempt_class(frame),
            "question": question_kind(_last_question(frame)),
            "gated": gated.get((frame.get("id"), frame.get("step"))),
        })
    return {"name": name, "rows": rows, "missing": missing, "rescaled": rescaled}


def _markdown_table(title, rows, key, columns):
    lines = ["### " + title, "", "| label | " + " | ".join(columns) + " |", "|---|" + "|".join(["---:"] * len(columns)) + "|"]
    labels = list(LABELS) + ["missed target"]
    for label in labels:
        chosen = rows if label != "missed target" else [row for row in rows if row["missed"]]
        if label != "missed target":
            chosen = [row for row in rows if row["label"] == label]
        cells = [str(sum(1 for row in chosen if row[key] == column)) for column in columns]
        lines.append("| " + label + " | " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def _rate(title, chosen):
    accepted = sum(1 for row in chosen if row["accepted"])
    return title + ": " + str(accepted) + "/" + str(len(chosen)) + "."


def report(scored, gated_frames):
    lines = [
        "# Box quality",
        "",
        "A box is on the target at IoU >= 0.5, and on a distractor at IoU >= 0.5 with another same-type instance.",
        "Elsewhere means no same-type instance reaches IoU 0.3. Partial is between those cuts.",
        "Missed target means the target mask has px >= 100 and no box reaches IoU 0.5 with it.",
        "Boxes whose values are all <= 1 are multiplied by 1000 and counted as rescaled.",
        "",
    ]
    for block in scored:
        rows = block["rows"]
        lines.append("## " + block["name"])
        lines.append("")
        lines.append(
            "Box-path frames with a mask: " + str(len(rows))
            + ". Box-path frames with no mask: " + str(block["missing"])
            + ". Frames with a rescaled box: " + str(block["rescaled"]) + "."
        )
        lines.append("")
        px_columns = list(PX_BINS)
        if any(row["px"] == "missing" for row in rows):
            px_columns.append("missing")
        lines.extend(_markdown_table("Target px", rows, "px", px_columns))
        lines.extend(_markdown_table("Edge truncation", rows, "edge", ("edge", "not edge", "target not in view")))
        dist_columns = list(DIST_BINS)
        if any(row["dist"] == "missing" for row in rows):
            dist_columns.append("missing")
        lines.extend(_markdown_table("Distance", rows, "dist", dist_columns))
        counts = sorted({row["n"] for row in rows}, key=lambda value: int(value) if str(value).isdigit() else 999)
        lines.extend(_markdown_table("Same-type instances in view", rows, "n", counts or ["0"]))
        types = sorted({row["type"] for row in rows})
        lines.extend(_markdown_table("Object type", rows, "type", types or ["missing"]))
        lines.extend(_markdown_table("First localize attempt", rows, "attempt", ATTEMPTS))
        on_target = [row for row in rows if row["label"] == "box on target" and row["positive"]]
        lines.append(_rate("Box path recall, positive frames with a box on the target", on_target))
        matched = [row for row in on_target if row["gated"] is not None]
        gated_hits = sum(1 for row in matched if row["gated"])
        lines.append(
            "Gated recall on the same frames gated judged: " + str(gated_hits) + "/" + str(len(matched)) + "."
        )
        not_on = [row for row in rows if row["label"] in ("box elsewhere", "partial")]
        lines.append(_rate("Wrong-accept rate, box present but on no same-type instance", not_on))
        elsewhere = [row for row in rows if row["label"] == "box elsewhere"]
        lines.append(_rate("Wrong-accept rate, box elsewhere", elsewhere))
        rejected = [
            row for row in rows
            if row["label"] == "box on target" and row["positive"] and not row["accepted"]
        ]
        kind_counts = Counter(row["question"] for row in rejected)
        lines.append("")
        lines.append("Rejected positive frames with the box on the target: " + str(len(rejected)) + ".")
        lines.append("")
        lines.append("| dimension | n |")
        lines.append("|---|---:|")
        for kind in QUESTION_KINDS:
            if kind_counts[kind] or kind in ("identity", "state", "placement", "nearby", "distance", "contrastive check"):
                lines.append("| " + kind + " | " + str(kind_counts[kind]) + " |")
        lines.append("")
    if not scored:
        lines.append("No runs.")
        lines.append("")
    lines.append("Gated frames read: " + str(gated_frames) + ".")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--gated", type=Path, required=True)
    parser.add_argument("--run", action="append", required=True, help="name=trace directory, repeat for each run")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    masks = load_masks(args.masks)
    gated = {}
    for frame in load_traces(args.gated, "_gated.jsonl"):
        gated[(frame.get("id"), frame.get("step"))] = _accepted(frame)
    scored = []
    for item in args.run:
        name, separator, directory = item.partition("=")
        if not separator or not name or not directory:
            parser.error("--run must be name=directory")
        frames = load_traces(directory, "_c2.jsonl")
        scored.append(score_run(name, frames, masks, gated))
    text = report(scored, len(gated))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
