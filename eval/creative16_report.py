#!/usr/bin/env python3
"""Tables and curves for eval/run_creative16.py runs.

  python eval/creative16_report.py RUN_DIR [--probe] [--out DIR]

Episodes: one row per <task>/<seed>.json with the A-E category (judged on every step with
creative16 SR-a; see run_creative16.classify) and the summary
  paper success  (A' + D) / valid   A' = A whose first met step is the stop step
  strict success A / (A + B + C)
  coverage       (A + B + C) / valid
  false stops    B / (A + B)
with valid = A + B + C + D (E deaths and X errors left out).

--probe adds the start-frame check (task conditions against what the oracle reads) and
sun_brightness / is_raining curves over the steps (creative16_curves.png).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

CONDS = ("biome", "time", "weather", "brightness")


def records(run_dir):
    out = []
    for path in sorted(Path(run_dir).glob("*/*.json")):
        rec = json.loads(path.read_text())
        if isinstance(rec, dict) and "category" in rec:
            out.append(rec)
    return out


def never_met(rec):
    counts = rec.get("missing_steps") or {}
    if not counts or rec.get("first_met_step") is not None:
        return ""
    judged = rec.get("judged_steps") or max(counts.values())
    return ";".join(sorted(k for k, v in counts.items() if v >= judged))


def episode_row(rec):
    stopped = rec.get("outcome") == "self_reported"
    return {
        "task": rec["task"], "seed": rec["seed"], "category": rec["category"],
        "stop_step": rec.get("steps") if stopped else None,
        "first_met_step": rec.get("first_met_step"),
        "steps": rec.get("steps"),
        "sr_a": rec.get("sr_a"), "sr_b": rec.get("sr_b"),
        "stop_target_dist": rec.get("distance_blocks"),
        "initial_target_distance": rec.get("initial_target_distance"),
        "target_never_seen": rec.get("target_never_seen"),
        "never_met": never_met(rec),
        "death_cause": rec.get("death_cause") or "",
        "perception_calls": ((rec.get("mp5") or {}).get("llm_counts") or {}).get("perception_call"),
        "elapsed_s": rec.get("elapsed_s"),
        "note": (rec.get("error") or "")[:80],
    }


def summarize(rows):
    count = {c: sum(r["category"] == c for r in rows) for c in "ABCDEX"}
    a, b, c, d = (count[k] for k in "ABCD")
    valid = a + b + c + d
    a_first = sum(1 for r in rows if r["category"] == "A" and r["first_met_step"] == r["stop_step"])

    def ratio(num, den):
        return None if den == 0 else round(num / den, 4)

    return {"counts": count, "valid": valid,
            "paper_success": ratio(a_first + d, valid),
            "strict_success": ratio(a, a + b + c),
            "coverage": ratio(a + b + c, valid),
            "false_stop_rate": ratio(b, a + b),
            "sr_b": ratio(sum(1 for r in rows if r["sr_b"]), valid)}


def mark(ok):
    return "✓" if ok else "✗"


def probe_row(rec, spec):
    s = rec.get("start_state") or {}
    cond = spec.get("conditions") or {}
    missing = set(s.get("missing") or [])
    cells = {"task": rec["task"], "seed": rec["seed"]}
    cells["target"] = f"{spec['target']} {mark('target' not in missing)}"
    near = cond.get("near") or []
    cells["near"] = " ".join(f"{n} {mark(f'near:{n}' not in missing)}" for n in near) or "-"
    read = {
        "biome": f"{s.get('biome_id')}={s.get('biome_lfnav')} (1.11: {s.get('biome_vanilla_1_11')})",
        "time": f"{s.get('time')} (sun {s.get('sun_brightness'):.3f})" if s.get("sun_brightness") is not None else "?",
        "weather": "rain" if s.get("is_raining") else "clear",
        "brightness": f"light {s.get('light_level')}",
    }
    for field in CONDS:
        want = cond.get(field)
        ok = not any(m.startswith(f"{field}:") for m in missing)
        cells[field] = f"{want} {mark(ok)} | {read[field]}" if want else f"- | {read[field]}"
    cells["creatures"] = ", ".join(f"{e['name']} {e['distance']}" for e in s.get("creatures_in_view") or []) or "none"
    w = s.get("water") or {}
    cells["water_10"] = "-" if not w else f"{'yes' if w.get('within_10') else 'no'} (nearest {w.get('nearest')})"
    cells["sr_a"] = mark(s.get("sr_a"))
    return cells


def curves(recs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for rec in recs:
        tl = rec.get("timeline") or []
        steps = [p["step"] for p in tl]
        ax1.plot(steps, [p["sun_brightness"] for p in tl], marker=".", label=rec["task"], linewidth=1)
        ax2.plot(steps, [1 if p["is_raining"] else 0 for p in tl], marker=".", linewidth=1)
    ax1.axhline(0.42, color="black", linestyle="--", linewidth=0.8)
    ax1.text(0, 0.44, "night below 0.42 (lfnav time_day_min)", fontsize=8)
    ax1.set_ylabel("sun_brightness")
    ax1.set_ylim(0, 1.05)
    ax1.legend(ncol=8, fontsize=7, loc="lower left")
    ax2.set_ylabel("is_raining")
    ax2.set_yticks([0, 1])
    ax2.set_xlabel("env step (MP5 Find, no perception)")
    for ax in (ax1, ax2):
        ax.set_xticks(range(0, 3001, 500))
        ax.grid(alpha=0.3)
    fig.suptitle("creative16 seed 9: time and weather while MP5 explores")
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def write_md(path, title, rows):
    if not rows:
        return
    cols = list(rows[0])
    lines = [f"## {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join("" if r[c] is None else (f"{r[c]:.2f}" if isinstance(r[c], float) else str(r[c]))
                                       for c in cols) + " |")
    with open(path, "a") as fh:
        fh.write("\n".join(lines) + "\n\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    out = Path(args.out or args.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    recs = records(args.run_dir)
    rows = [episode_row(r) for r in recs]
    summary = summarize(rows)
    md = out / "creative16_report.md"
    md.write_text(f"# {Path(args.run_dir).name}\n\n```\n{json.dumps(summary, indent=2)}\n```\n\n")
    write_md(md, "episodes", rows)
    with open(out / "creative16_episodes.csv", "w", newline="") as fh:
        if rows:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    if args.probe:
        specs = {r["task"]: json.loads((repo / "lfnav" / "tasks" / "specs" / f"{r['task']}.json").read_text()) for r in recs}
        write_md(md, "start frame: task condition ✓/✗ | what the oracle reads", [probe_row(r, specs[r["task"]]) for r in recs])
        curves(recs, out / "creative16_curves.png")
    (out / "creative16_summary.json").write_text(json.dumps({"summary": summary, "episodes": rows}, indent=2, default=str))
    print(md.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
