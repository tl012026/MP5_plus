#!/usr/bin/env python3
"""Does one MineLLM server answer 2-3 simultaneous requests correctly, and how fast?

    python3 tools/minellm_concurrency_test.py IMAGE_DIR [--url http://127.0.0.1:25541/image] \
        [--levels 1,2,3] [--rounds 6] [--out report.md]

Standard library only, no API key. The server (LAMM/src/mllm_api_mc_v1.5.py) is Flask's
threaded dev server, so simultaneous requests run model.generate in parallel threads on
one GPU. Per-request state (history, upload file name) is local, but that only says the
code does not obviously mix requests up; this test checks it.

Every image is asked short questions whose answer depends on the image (day or night,
pigs or not, rain or not) and the caption question. At concurrency level c, c requests
with *different* images are sent at the same moment, --rounds times (images rotate).
Level 1 is the serial reference. Cross-talk would show up as an image's answers at
level c disagreeing with its level-1 answers more than level-1 answers disagree among
themselves (the server samples at temperature 1.0, so some disagreement is normal).
Reports per level: errors, latency (median / p90), batch wall time, requests per minute,
and per image and question the share of answers with each label. Exit 1 on any failed
request.
"""
import argparse
import concurrent.futures as cf
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from caption_preflight import ask  # noqa: E402

QUESTIONS = {
    "time": "Is it daytime or nighttime in this image?",
    "pig": "Are there any pigs in this image?",
    "rain": "Is it raining in this image?",
    "caption": "Could you describe this Minecraft image?",
}


def label(q, ans):
    a = ans.lower()
    if q == "time":
        d, n = "day" in a, "night" in a
        return "day" if d and not n else "night" if n and not d else "unclear"
    if q in ("pig", "rain"):
        y, n = a.startswith("yes") or " yes" in a[:20], a.startswith("no") or " no" in a[:20]
        if q == "rain" and not (y or n):
            y, n = "rain" in a and "not" not in a, "not rain" in a or "clear" in a or "sunny" in a
        return "yes" if y and not n else "no" if n and not y else "unclear"
    # caption: which of the cue words appear
    cues = [w for w in ("night", "day", "rain", "pig", "birch") if w in a]
    return "+".join(cues) or "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image_dir")
    ap.add_argument("--url", default="http://127.0.0.1:25541/image")
    ap.add_argument("--levels", default="1,2,3")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    images = sorted(p for p in Path(a.image_dir).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    levels = [int(x) for x in a.levels.split(",")]
    if len(images) < max(levels):
        sys.exit(f"need at least {max(levels)} images in {a.image_dir}")

    ask(a.url, images[0], QUESTIONS["time"])  # warm-up, not counted
    lines, failed = [], 0
    labels = {c: defaultdict(Counter) for c in levels}
    examples = {}
    spans = []
    lines.append(f"# MineLLM concurrency test\n\n- URL {a.url}; images: {', '.join(p.name for p in images)}; "
                 f"rounds per level and question: {a.rounds}\n")
    lines.append("| level | question | requests | errors | latency median s | p90 s | batch wall median s | answers per min |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for c in levels:
        t_level = time.time()
        for qk, q in QUESTIONS.items():
            lat, walls, n, err = [], [], 0, 0
            t_all = time.time()
            for r in range(a.rounds):
                batch = [images[(r + k) % len(images)] for k in range(c)]
                t0 = time.time()
                with cf.ThreadPoolExecutor(max_workers=c) as ex:
                    futs = {ex.submit(ask, a.url, img, q): img for img in batch}
                    for f in cf.as_completed(futs):
                        img = futs[f]
                        n += 1
                        try:
                            ans, dt = f.result()
                        except Exception as e:  # noqa: BLE001
                            err += 1
                            labels[c][(img.name, qk)]["ERROR"] += 1
                            examples.setdefault(("ERROR", c), repr(e)[:300])
                            continue
                        lat.append(dt)
                        labels[c][(img.name, qk)][label(qk, ans)] += 1
                        examples.setdefault((img.name, qk, c), ans[:300])
                walls.append(time.time() - t0)
            failed += err
            total = time.time() - t_all
            p90 = sorted(lat)[int(0.9 * (len(lat) - 1))] if lat else float("nan")
            lines.append(f"| {c} | {qk} | {n} | {err} | {statistics.median(lat) if lat else float('nan'):.2f} | {p90:.2f} "
                         f"| {statistics.median(walls):.2f} | {60 * len(lat) / total:.1f} |")
        spans.append((c, t_level, time.time()))
    lines.append("\nLevel time spans (match against the nvidia-smi samples): " + "; ".join(
        f"level {c} {time.strftime('%H:%M:%S', time.localtime(t0))}-{time.strftime('%H:%M:%S', time.localtime(t1))}"
        for c, t0, t1 in spans))
    lines.append("\n## Answer labels per image (level: counts)\n")
    lines.append("| image | question | " + " | ".join(f"level {c}" for c in levels) + " |")
    lines.append("|---|---|" + "---|" * len(levels))
    for img in images:
        for qk in QUESTIONS:
            cells = [", ".join(f"{k} {v}" for k, v in labels[c][(img.name, qk)].most_common()) or "-" for c in levels]
            lines.append(f"| {img.name} | {qk} | " + " | ".join(cells) + " |")
    lines.append("\n## Example answers\n")
    for k, v in examples.items():
        lines.append(f"- {k}: {v!r}")
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        Path(a.out).write_text(text)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
