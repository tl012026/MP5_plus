#!/usr/bin/env python3
"""Tables and curves for eval/run_creative16.py runs.

  python eval/creative16_report.py RUN_DIR [--probe] [--out DIR]

Episodes: one row per <task>/<seed>.json with two A-E categories:
  category         judged on every step with creative16 SR-a (run_creative16.classify)
  paper_category   the same, except that C and D are split on the frames the Percipient was asked
                   about (inspected_steps, llm mode). MP5 Sec. 4.1 checks "each observation of active
                   perception". Without inspected_steps (gt and never modes) it equals category.
Summary over n = A + B + C + D + E (a death is a failure; X = API/infrastructure error, rerun and
left out):
  target found              A / n            stopped on a frame that meets SR-a
  paper rule                (A + D) / n      on paper_category. Sec. 4.1 fails only a stop on a frame
                                             that does not meet the task (B) and an inspected frame
                                             that met it without a stop (C); a timeout with no such
                                             frame (D) passes
  paper rule, every frame   (A + D) / n      on category: a met frame the Percipient was not asked
                                             about also fails
  sr_b                      SR-b stops / n
  coverage                  (A + B + C) / n  some frame met SR-a
  false stops               B / (A + B)

Rates per level (task id x-y, level x) come with 95% intervals from a bootstrap over worlds:
episodes that share a seed and biome share terrain and, until they stop, MP5's path, so the world,
not the episode, is the resampling unit.

The start-up turn table checks each summoned mob's bearing at reset against the view after MP5's
warmup action (yaw bin 6 = 90 degrees left, run_agent.py), which runs before the per-step judge.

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


def inspected_steps_of(events_path):
    """Steps of MP5's perception calls, i.e. the frames the Percipient was asked about (mp5.events.jsonl)."""
    steps = set()
    try:
        with open(events_path) as fh:
            for line in fh:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if e.get("event") == "perception_call" and e.get("step") is not None:
                    steps.add(int(e["step"]))
    except OSError:
        return None
    return sorted(steps)


def paper_category(rec):
    """category, with C and D split on the inspected frames when the record has them (MP5 Sec. 4.1)."""
    cat = rec["category"]
    insp = rec.get("inspected_steps")
    if cat not in ("C", "D") or insp is None:
        return cat
    return "C" if set(insp) & set(rec.get("met_steps") or []) else "D"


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
        "paper_category": paper_category(rec),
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


def ratio(num, den):
    return None if den == 0 else round(num / den, 4)


def summarize(rows):
    count = {c: sum(r["category"] == c for r in rows) for c in "ABCDEX"}
    paper = {c: sum(r.get("paper_category", r["category"]) == c for r in rows) for c in "ABCDEX"}
    a, b, c, d, e = (count[k] for k in "ABCDE")
    n = a + b + c + d + e
    return {"counts": count, "paper_counts": paper, "n": n,
            "target_found": ratio(a, n),
            "paper_rule": ratio(paper["A"] + paper["D"], n),
            "paper_rule_every_frame": ratio(a + d, n),
            "sr_b": ratio(sum(1 for r in rows if r["sr_b"] and r["category"] == "A"), n),
            "coverage": ratio(a + b + c, n),
            "false_stop_rate": ratio(b, a + b)}


# ---------------------------------------------------------------- worlds and intervals

def world_of(rec):
    """Seed and biome fix the terrain; time and weather do not change MP5's path."""
    return (rec["seed"], (rec.get("start_state") or {}).get("biome_lfnav"))


def bootstrap_by_world(recs, pick, reps=10000, seed=0):
    """95% interval of A / n over the episodes pick() keeps, resampling whole worlds."""
    import random
    worlds = {}
    for r in recs:
        if r.get("category") != "X":
            worlds.setdefault(world_of(r), []).append(r)
    keys = sorted(worlds, key=str)
    rng = random.Random(seed)
    rates = []
    for _ in range(reps):
        a = n = 0
        for k in (rng.choice(keys) for _ in keys):
            eps = [r for r in worlds[k] if pick(r)]
            n += len(eps)
            a += sum(r["category"] == "A" for r in eps)
        if n:
            rates.append(a / n)
    rates.sort()
    return (round(rates[int(0.025 * len(rates))], 2), round(rates[int(0.975 * len(rates)) - 1], 2)) if rates else None


def level_rows(recs):
    out = []
    for level in ("1", "2", "3", "4", None):
        pick = (lambda r, lv=level: lv is None or r["task"].startswith(lv + "-"))
        eps = [r for r in recs if pick(r) and r.get("category") != "X"]
        s = summarize([episode_row(r) for r in eps])
        lo_hi = bootstrap_by_world(recs, pick)
        out.append({"level": level or "all", "n": s["n"], "worlds": len({world_of(r) for r in eps}),
                    **{k: s["paper_counts"][k] for k in "ABCDE"},
                    "C_every_frame": s["counts"]["C"],
                    "target_found": f"{s['counts']['A']}/{s['n']}",
                    "target_found_95ci_worlds": f"[{lo_hi[0]:.2f}, {lo_hi[1]:.2f}]" if lo_hi else "",
                    "paper_rule": f"{s['paper_counts']['A'] + s['paper_counts']['D']}/{s['n']}",
                    "paper_rule_every_frame": f"{s['counts']['A'] + s['counts']['D']}/{s['n']}",
                    "sr_b": f"{round(s['sr_b'] * s['n'])}/{s['n']}" if s["n"] else ""})
    return out


# Camera after MP5's warmup action [0,0,0,12,6,0,0,0]: yaw bin 6 vs neutral 12 at 15 degrees per bin
# = 90 degrees left; lfnav's pinhole camera is about 97 degrees wide at 820x512 (70 degrees vertical).
WARMUP_YAW_DEG = -90.0
HALF_FOV_H_DEG = 48.5


def turn_rows(recs):
    """Summoned mob in the view after the warmup turn vs outcome (episodes with a summoned mob)."""
    groups = {}
    for r in recs:
        offs = (r.get("initial_metrics") or {}).get("spawn_offsets") or []
        if not offs or r.get("category") == "X":
            continue
        inside = abs(offs[0]["bearing_deg"] - WARMUP_YAW_DEG) <= HALF_FOV_H_DEG
        g = groups.setdefault(inside, {"episodes": 0, "A": 0})
        g["episodes"] += 1
        g["A"] += r["category"] == "A"
    names = {True: f"in view after the turn (bearing {WARMUP_YAW_DEG - HALF_FOV_H_DEG:.0f} to "
                   f"{WARMUP_YAW_DEG + HALF_FOV_H_DEG:.0f} deg)", False: "elsewhere"}
    return [{"summoned mob at reset": names[k], **groups[k]} for k in (True, False) if k in groups]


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
    name = Path(args.run_dir).name if Path(args.run_dir).name != "episodes" else Path(args.run_dir).parent.name
    md.write_text(f"# {name}\n\n```\n{json.dumps(summary, indent=2)}\n```\n\n")
    write_md(md, "per level (95% CI: bootstrap over worlds)", level_rows(recs))
    write_md(md, "start-up turn: summoned mob at reset vs outcome", turn_rows(recs))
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
    (out / "creative16_summary.json").write_text(json.dumps(
        {"summary": summary, "levels": level_rows(recs), "startup_turn": turn_rows(recs), "episodes": rows},
        indent=2, default=str))
    print(md.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
