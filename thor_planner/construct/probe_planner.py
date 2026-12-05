"""Three text or vision calls for the planner probe. Does not print credentials."""

import argparse
import base64
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw

import build_general as bg
from planner import parse_localize
from verifiers import dashscope_client


PLANNER_POOL = {
    "instruction": "Find the mug that is on the counter.",
    "pose": {"x": 0.0, "z": 0.0, "yaw": 0.0, "step": 12, "steps_left": 288},
    "candidates": [{
        "bearing_now_deg": 30.0,
        "distance_now_m": 2.25,
        "bin": "mid",
        "gate": True,
        "accepted": False,
        "qa": ["Q: How far is the mug?", "A: About two metres, on the right."],
    }],
    "directions": [{"free_m": 1.5, "unexplored": 0.25} for _ in range(12)],
    "last_move": {"requested": "scan", "moved": 0.0, "blocked": False},
    "requests": [],
    "ask_allowed": True,
}


def overlay(image, objects, path):
    canvas = image.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    for obj in objects:
        box = obj["bbox_2d"]
        draw.rectangle(box, outline=(255, 0, 0), width=3)
        scaled = [
            box[0] / 1000.0 * width, box[1] / 1000.0 * height,
            box[2] / 1000.0 * width, box[3] / 1000.0 * height,
        ]
        draw.rectangle(scaled, outline=(0, 0, 255), width=3)
    canvas.save(path)


def one_call(client, model, messages, max_tokens, extra_body=None):
    kwargs = dict(model=model, messages=messages, temperature=0, stream=False, max_tokens=max_tokens)
    if extra_body is not None:
        kwargs["extra_body"] = extra_body
    response = client.chat.completions.create(**kwargs)
    message = response.choices[0].message
    content = message.content or ""
    reasoning = getattr(message, "reasoning_content", None) or ""
    return content, bool(reasoning)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", nargs=2, required=True)
    parser.add_argument("--categories", nargs=2, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-thinking", action="store_true")
    args = parser.parse_args()
    model = os.environ["VLM_MODEL"]
    body = {"enable_thinking": False} if args.no_thinking else None
    client = dashscope_client()
    system = (Path(__file__).resolve().parents[1] / "prompts" / "planner_system.txt").read_text()
    raw, thinking = one_call(client, model, [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(PLANNER_POOL)},
    ], 200, body)
    print("planner_raw", raw, flush=True)
    print("planner_reasoning_nonempty", thinking, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for index, (frame, category) in enumerate(zip(args.frames, args.categories), start=1):
        text = (
            "Find every {category} in the image. Reply with JSON only: "
            '{{"objects": [{{"bbox_2d": [x1, y1, x2, y2], "distance": "near"}}]}}. '
            'distance is "near" (under 1.5 m), "mid" (1.5 to 3 m) or "far" (over 3 m). '
            'If there is none, reply {{"objects": []}}.'
        ).format(category=category)
        encoded = base64.b64encode(Path(frame).read_bytes()).decode()
        raw, thinking = one_call(client, model, [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}},
                {"type": "text", "text": text},
            ],
        }], 200, body)
        print(f"localize_{index}_raw", raw, flush=True)
        print(f"localize_{index}_reasoning_nonempty", thinking, flush=True)
        objects = parse_localize(raw)
        image = Image.open(frame)
        (args.out / f"localize_{index}.json").write_text(json.dumps({
            "frame": str(frame), "objects": objects, "width": image.size[0], "height": image.size[1],
        }))
        dest = args.out / f"localize_{index}.jpg"
        overlay(image, objects, dest)
        print(f"overlay_{index}", dest.name, flush=True)


if __name__ == "__main__":
    main()
