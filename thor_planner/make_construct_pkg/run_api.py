"""Run Qwen3-VL-8B-Instruct via OpenRouter on a questions.jsonl (single-turn, one image + one question).

usage (on Torch, from /scratch/yh5847/ai2thor_mp5):
  set -a; . secrets/openrouter.env; set +a
  .venv/bin/python run_api.py --questions construct_v2/questions.jsonl --out results/preds_construct_v2.jsonl [--limit 20]

Resumable: ids already in --out are skipped. Failed calls are written with "error" (not scored as wrong).
"""
import argparse
import base64
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "qwen/qwen3-vl-8b-instruct"
PROVIDER = {"order": ["parasail"], "allow_fallbacks": False}  # only bf16 host on OpenRouter (11/29)


def call(q, root, key, max_tokens):
    img = base64.b64encode((root / q["image"]).read_bytes()).decode()
    mime = "jpeg" if q["image"].lower().endswith((".jpg", ".jpeg")) else "png"
    body = {
        "model": MODEL,
        "provider": PROVIDER,
        "temperature": 0,
        "seed": 0,
        "max_tokens": max_tokens,
        "usage": {"include": True},
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{img}"}},
            {"type": "text", "text": q["question"]},
        ]}],
    }
    last = None
    for attempt in range(5):
        try:
            r = requests.post(URL, json=body, timeout=120,
                              headers={"Authorization": f"Bearer {key}"})
            d = r.json()
            if r.status_code == 200 and d.get("choices"):
                u = d.get("usage") or {}
                return {"raw": d["choices"][0]["message"]["content"] or "",
                        "provider": d.get("provider"), "model_ret": d.get("model"),
                        "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                        "cost": u.get("cost")}
            last = f"{r.status_code}: {str(d)[:300]}"
            if r.status_code in (400, 401, 402, 403):
                break
        except Exception as e:  # network / json errors
            last = repr(e)[:300]
        time.sleep(2 ** attempt)
    return {"error": last}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max_tokens", type=int, default=16)
    args = ap.parse_args()
    key = os.environ["OPENROUTER_API_KEY"]
    qpath = Path(args.questions)
    root = qpath.parent
    qs = [json.loads(l) for l in open(qpath)]
    if args.limit:
        qs = qs[: args.limit]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in open(out) if "error" not in json.loads(l)}
    todo = [q for q in qs if q["id"] not in done]
    print(f"{len(qs)} questions, {len(done)} done, {len(todo)} to run", flush=True)
    lock = threading.Lock()
    cost, n, nerr = 0.0, 0, 0
    t0 = time.time()
    with open(out, "a") as f, ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(call, q, root, key, args.max_tokens): q for q in todo}
        for fu in as_completed(futs):
            q = futs[fu]
            res = fu.result()
            rec = {"id": q["id"], "task": q["task"], "answer": q["answer"], "model": MODEL, **res}
            with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                n += 1
                nerr += "error" in res
                cost += res.get("cost") or 0
                if n % 100 == 0 or n == len(todo):
                    print(f"{n}/{len(todo)} errors={nerr} cost=${cost:.4f} {time.time() - t0:.0f}s", flush=True)
    print(f"done: {n} calls, {nerr} errors, cost ${cost:.4f}")


if __name__ == "__main__":
    main()
