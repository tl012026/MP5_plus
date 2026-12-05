#!/usr/bin/env python3
"""Caption pre-check against a running MineLLM server. Standard library only, no API key.

    python3 tools/caption_preflight.py IMAGE_DIR [--url http://127.0.0.1:25541/image] [--repeats 5]

Asks each image the caption-mode question used by MP5_agent/agent/percipient.py ("Could you
describe this Minecraft image?") and two other full-description phrasings from the MineLLM
caption training data, --repeats times each (the server samples with temperature 1.0).
Prints a markdown section: answer length and which aspects each answer covers
(brightness, day/night, weather, biome, blocks, creatures), plus one example answer per
question. In the caption training data these questions get ~450-520 character answers
that cover all six aspects. Exit code 1 if any request failed.
"""
import argparse
import json
import statistics
import sys
import time
import urllib.request
import uuid
from pathlib import Path

QUESTIONS = [
    "Could you describe this Minecraft image?",            # caption mode in percipient.py
    "Can you provide a comprehensive description of this image?",
    "Can you analyze and describe this image?",
]
ASPECTS = {
    "bright": ("bright", "dim", "dark", "illuminat", "lighting", "lit "),
    "day/night": ("day", "night"),
    "weather": ("weather", "rain", "sunny", "clear", "meteorolog", "climate"),
    "biome": ("biome",),
    "blocks": ("block",),
    "creatures": ("creature", "mob", "animal", "species", "entit"),
}


def ask(url, image, question):
    boundary = uuid.uuid4().hex
    body = b"".join([
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"text\"\r\n\r\n{question}\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"is_del\"\r\n\r\n1\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{image.name}\"\r\n"
        "Content-Type: image/jpeg\r\n\r\n".encode(), image.read_bytes(), b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ])
    req = urllib.request.Request(url, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode()).get("answer", ""), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image_dir")
    ap.add_argument("--url", default="http://127.0.0.1:25541/image")
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()
    images = sorted(p for p in Path(a.image_dir).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not images:
        sys.exit(f"no images in {a.image_dir}")
    failures = 0
    stats = {q: {"len": [], "secs": [], "cover": {k: 0 for k in ASPECTS}, "n": 0, "example": ""} for q in QUESTIONS}
    for q in QUESTIONS:
        for img in images:
            for _ in range(a.repeats):
                try:
                    ans, secs = ask(a.url, img, q)
                except Exception as e:  # noqa: BLE001
                    failures += 1
                    print(f"<!-- request failed: {q!r} {img.name}: {e} -->")
                    continue
                s = stats[q]
                s["n"] += 1
                s["len"].append(len(ans))
                s["secs"].append(secs)
                low = ans.lower()
                for k, keys in ASPECTS.items():
                    s["cover"][k] += any(w in low for w in keys)
                if len(ans) > len(s["example"]):
                    s["example"] = f"{img.name}: {ans}"
    print("## Caption pre-check\n")
    print(f"Images: {', '.join(i.name for i in images)}; {a.repeats} repeats per image and question; server {a.url}.\n")
    print("| question | answers | median chars | max chars | median s | " + " | ".join(ASPECTS) + " |")
    print("|---|---|---|---|---|" + "---|" * len(ASPECTS))
    for q, s in stats.items():
        if not s["n"]:
            print(f"| {q} | 0 | | | | " + " | ".join("" for _ in ASPECTS) + " |")
            continue
        cov = " | ".join(f"{s['cover'][k]}/{s['n']}" for k in ASPECTS)
        print(f"| {q} | {s['n']} | {statistics.median(s['len']):.0f} | {max(s['len'])} | "
              f"{statistics.median(s['secs']):.1f} | {cov} |")
    print("\nLongest answer per question:\n")
    for q, s in stats.items():
        print(f"- **{q}** {s['example'][:700]!r}")
    print("\nTraining-data reference (Mine_52k_instruct_caption.json sample): these questions get "
          "~450-520 character answers covering all six aspects.")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
