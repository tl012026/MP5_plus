"""Send two localize prompts on the gate-yes frames. Does not start the simulator."""

import argparse
import json
import math
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from verifiers import (
    _caller,
    _strip_fences,
    _timed,
    dashscope_client,
    grounding_prompt,
    image_box_prompt,
    localize_prompt,
    type_word,
)

PROMPTS = ("P0", "P1", "P2")
BINS = ("100-999", "1000-4999", "5000+")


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
    """2d, 3d, mixed, empty, or parse_fail. A malformed box is never an empty reply."""
    text = _strip_fences(raw)
    starts = [index for index in (text.find("{"), text.find("[")) if index >= 0]
    if not starts:
        return "parse_fail", []
    try:
        data, _end = json.JSONDecoder().raw_decode(text[min(starts):])
    except json.JSONDecodeError:
        return "parse_fail", []
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict) and isinstance(data.get("objects"), list):
        items = data["objects"]
    elif isinstance(data, dict) and "bbox_2d" in data:
        items = [data]
    else:
        return "parse_fail", []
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
        return "empty", []
    kinds = [_box_kind(box) for box in vectors]
    if malformed or any(kind == "bad" for kind in kinds) or ("2d" in kinds and "3d" in kinds):
        return "mixed", vectors
    if kinds and all(kind == "2d" for kind in kinds):
        return "2d", vectors
    if kinds and all(kind == "3d" for kind in kinds):
        return "3d", vectors
    return "mixed", vectors


def reply_status(raw, error=None):
    """Localization class. An API error is not a parse failure."""
    if error:
        return "error"
    label, _boxes = classify_reply(raw)
    return label


def target_bin(px):
    value = px or 0
    if value < 100:
        return None
    if value < 1000:
        return "100-999"
    if value < 5000:
        return "1000-4999"
    return "5000+"


def nothing_visible(row):
    """No role covers 100 pixels. That is the gate-yes frame with nothing in view."""
    if (row.get("target_px") or 0) >= 100:
        return False
    for item in row.get("distractors") or []:
        if (item.get("px") or 0) >= 100:
            return False
    return True


def gate_yes_steps(trace_dir):
    """Box-path and fallback frames. Both are the gate-yes frames that were localized."""
    found = []
    for path in sorted(Path(trace_dir).glob("*_c2.jsonl")):
        episode_id = path.name[: -len("_c2.jsonl")]
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("localize_status") == "boxes" or row.get("fallback"):
                found.append((episode_id, row.get("step")))
    return found


def index_episodes(paths):
    index = {}
    for path in paths:
        root = Path(path).resolve().parent
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            episode = json.loads(line)
            steps = {step.get("step"): step for step in episode.get("steps") or []}
            index[episode.get("id")] = {"root": root, "type": episode.get("type"), "steps": steps}
    return index


def frame_record(episode_id, step, info):
    roles = (step.get("roles") or {})
    target = roles.get("target") or {}
    distractors = []
    for name, role in roles.items():
        if name == "target":
            continue
        role = role or {}
        distractors.append({"role": name, "px": role.get("px"), "dist": role.get("dist")})
    return {
        "id": episode_id,
        "step": step.get("step"),
        "frame": str(info["root"] / step["frame"]),
        "type": info.get("type"),
        "category": type_word(info.get("type")),
        "target_px": target.get("px"),
        "target_dist": target.get("dist"),
        "distractors": distractors,
    }


def load_frames(trace_dir, episode_paths):
    index = index_episodes(episode_paths)
    frames = []
    for episode_id, step_id in gate_yes_steps(trace_dir):
        info = index.get(episode_id)
        step = None if info is None else info["steps"].get(step_id)
        if step is None:
            raise SystemExit("missing episode step: " + str(episode_id) + " " + str(step_id))
        frames.append(frame_record(episode_id, step, info))
    return frames


def prompt_text(name, category):
    if name == "P0":
        return localize_prompt(category)
    if name == "P1":
        return grounding_prompt(category)
    if name == "P2":
        return image_box_prompt(category)
    raise KeyError(name)


def ask(client, model, extra_body, frame, name):
    text = prompt_text(name, frame["category"])
    try:
        call = _timed(_caller(None, client, model, "localize", extra_body), [
            {"role": "user", "content": [
                {"type": "image_path", "path": frame["frame"]},
                {"type": "text", "text": text},
            ]},
        ], "localize")
    except Exception as exc:
        call = {"raw": "", "error": repr(exc)[:300]}
    error = call.get("error")
    status = reply_status(call.get("raw") or "", error)
    row = dict(frame)
    row.update({
        "prompt": name,
        "prompt_text": text,
        "raw": call.get("raw") or "",
        "status": status,
    })
    if error:
        row["error"] = error
    return row


def done_keys(path):
    found = set()
    if not path.is_file():
        return found
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        found.add((row.get("id"), row.get("step"), row.get("prompt")))
    return found


def read_rows(path):
    rows = []
    if not path.is_file():
        return rows
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _share(hits, total):
    if not total:
        return "0/0"
    return str(hits) + "/" + str(total) + " (" + format(100.0 * hits / total, ".1f") + "%)"


def _labeled(row):
    if row.get("status") == "error":
        return "error", []
    if row.get("raw") is not None:
        return classify_reply(row.get("raw") or "")
    return row.get("status"), []


def summary_text(rows):
    """Counts and shares. A 9-number box is 3D, not an empty reply."""
    lines = [
        "# Localization recall",
        "",
        "Ground truth on these frames is per-role px and dist. No 2D boxes or instance masks are stored.",
        "A 2D box is four numbers inside 0-1000. A 3D box has nine numbers. Any other box is malformed and the reply is mixed, not empty.",
        "",
        "Frames " + str(len({(row.get("id"), row.get("step")) for row in rows})) + ".",
        "",
    ]
    present = [name for name in PROMPTS if any(row.get("prompt") == name for row in rows)]
    for name in present:
        group = [row for row in rows if row.get("prompt") == name]
        labeled = [(row, _labeled(row)) for row in group]
        counts = Counter(label for _row, (label, _boxes) in labeled)
        lines.append("## " + name)
        lines.append("")
        lines.append(
            "2D " + str(counts["2d"]) + ". 3D " + str(counts["3d"]) + ". mixed " + str(counts["mixed"])
            + ". empty " + str(counts["empty"]) + ". parse_fail " + str(counts["parse_fail"]) + "."
        )
        if counts["error"]:
            lines.append("errors " + str(counts["error"]) + ".")
        lines.append("")
        lines.append("Target visible:")
        lines.append("")
        lines.append("| bin | frames | any box | share | 2D box | share |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        visible = [(row, boxes) for row, (label, boxes) in labeled if target_bin(row.get("target_px"))]
        for label in BINS:
            chosen = [(row, boxes) for row, boxes in visible if target_bin(row.get("target_px")) == label]
            any_box = sum(1 for _row, boxes in chosen if boxes)
            two_d = sum(1 for _row, boxes in chosen if any(_box_kind(box) == "2d" for box in boxes))
            lines.append(
                "| " + label + " | " + str(len(chosen)) + " | " + str(any_box) + " | " + _share(any_box, len(chosen))
                + " | " + str(two_d) + " | " + _share(two_d, len(chosen)) + " |"
            )
        lines.append("")
        lines.append("| type | category | frames | any box | share | 2D box | share |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        types = sorted({(row.get("type"), row.get("category")) for row, _boxes in visible})
        for kind, category in types:
            chosen = [(row, boxes) for row, boxes in visible if row.get("type") == kind]
            any_box = sum(1 for _row, boxes in chosen if boxes)
            two_d = sum(1 for _row, boxes in chosen if any(_box_kind(box) == "2d" for box in boxes))
            lines.append(
                "| " + str(kind) + " | " + str(category) + " | " + str(len(chosen))
                + " | " + str(any_box) + " | " + _share(any_box, len(chosen))
                + " | " + str(two_d) + " | " + _share(two_d, len(chosen)) + " |"
            )
        lines.append("")
        blank = [(row, boxes) for row, (label, boxes) in labeled if nothing_visible(row)]
        boxed = sum(1 for _row, boxes in blank if boxes)
        lines.append(
            "Nothing visible: " + str(len(blank)) + " frames, " + str(boxed) + " with a box."
        )
        lines.append("")
    examples = [
        row for row in rows
        if row.get("prompt") == "P0" and classify_reply(row.get("raw") or "")[0] == "empty"
        and (row.get("target_px") or 0) > 3000
    ]
    examples.sort(key=lambda row: (-(row.get("target_px") or 0), row.get("id") or "", row.get("step") or 0))
    lines.append("## P0 empty replies with target px above 3000")
    lines.append("")
    lines.append(str(len(examples)) + " such frames. Ten largest:")
    lines.append("")
    for row in examples[:10]:
        lines.append(
            row.get("id") + " step " + str(row.get("step")) + " px " + str(row.get("target_px"))
        )
        lines.append("")
        lines.append(row.get("raw") or "")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--episodes", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--extra-body", default=None)
    parser.add_argument("--prompts", nargs="+", default=["P0", "P1"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    unknown = [name for name in args.prompts if name not in PROMPTS]
    if unknown:
        parser.error("unknown prompt: " + ", ".join(unknown))
    extra_body = json.loads(args.extra_body) if args.extra_body else None
    frames = load_frames(args.traces, args.episodes)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "replies.jsonl"
    finished = done_keys(dest)
    pending = []
    for frame in frames:
        for name in args.prompts:
            if (frame["id"], frame["step"], name) not in finished:
                pending.append((frame, name))
    print("frames " + str(len(frames)) + " pending " + str(len(pending)), flush=True)
    client = dashscope_client() if pending else None
    lock = threading.Lock()
    written = {"n": 0}

    def run(item):
        frame, name = item
        row = ask(client, args.model, extra_body, frame, name)
        with lock:
            with dest.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            written["n"] += 1
            if written["n"] % 20 == 0:
                print("wrote " + str(written["n"]), flush=True)
        return row

    if pending and args.workers > 1:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run, pending))
    else:
        for item in pending:
            run(item)
    text = summary_text(read_rows(dest))
    summary = out / "summary.md"
    summary.write_text(text)
    print("summary " + str(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
