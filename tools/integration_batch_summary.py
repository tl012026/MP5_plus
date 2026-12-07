#!/usr/bin/env python3
"""Summarize a multi-episode integration job (slurm/integration_batch.sh).

    python3 tools/integration_batch_summary.py RUN_DIR [--profiles configs/context_tasks.json]

RUN_DIR/episodes.tsv has one row per planned episode (tab-separated, with a header):
    task_name task_path task_source seed status agent_rc wall_s events_path stdout_path
    [method biome config env]          (columns added on wz/context-tasks; optional)
status is one of: done, agent_timeout, skipped_no_time, not_run, interrupted.

Writes RUN_DIR/results.csv and RUN_DIR/subgoals/<task>_<seed>.txt (tools/subgoal_report.py
--detail), and prints a markdown section for the job summary on stdout. For creative
(Table 3) episodes it adds the automatic pre-judging from tools/context_checks.py. Those
episodes report outcome=self_reported (the agent claims success); the real verdict comes
from a person using RUN_DIR/judge.html. Standard library only.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from context_checks import check_episode, load_profiles, read_events  # noqa: E402

REPORT = HERE / "subgoal_report.py"
LLM_KEYS = ("planner_call", "perception_call", "patroller", "action", "subgoal")
FIELDS = ["task", "task_source", "method", "biome", "seed", "status", "success", "outcome", "steps",
          "elapsed_s", "wall_s", "agent_rc", *LLM_KEYS, "failure_category",
          "auto", "auto_checks", "step_at_find", "success_frame", "death_info", "events"]


def death_info(end):
    """One line from episode_end.death (MP5_agent env_wrapper damage records): the last hits
    before death with the evidence for their cause (fall height, hostile mobs in view, oxygen,
    blocks at head and feet, light level)."""
    d = (end or {}).get("death")
    if not d:
        return ""
    parts = []
    for r in d.get("last_damage") or []:
        ev = []
        if (r.get("fall_m") or 0) >= 3:
            ev.append("fall %.0fm" % r["fall_m"])
        if r.get("hostile_in_view"):
            ev.append("mobs " + ",".join("%s@%s" % kv for kv in r["hostile_in_view"].items()))
        if r.get("oxygen") is not None and r["oxygen"] < 300:
            ev.append("oxygen %s" % r["oxygen"])
        if r.get("head_block") not in (None, "air"):
            ev.append("head in %s" % r["head_block"])
        if r.get("feet_block") in ("lava", "flowing_lava", "fire", "water", "flowing_water"):
            ev.append("feet in %s" % r["feet_block"])
        if r.get("damage_source"):
            ev.append("src %s" % r["damage_source"])
        ev.append("light %s" % r.get("light_level"))
        parts.append("s%s -%.1f (%s)" % (r.get("step"), (r.get("life_before") or 0) - (r.get("life_after") or 0), ", ".join(ev)))
    return "; ".join(parts) or "no damage records"


def is_creative(path):
    return "creative" in Path(path).parts


def main():
    args = sys.argv[1:]
    prof_path = None
    if "--profiles" in args:
        i = args.index("--profiles")
        prof_path = args[i + 1]
        del args[i:i + 2]
    if len(args) != 1:
        sys.exit("usage: python3 tools/integration_batch_summary.py RUN_DIR [--profiles FILE]")
    run = Path(args[0])
    profiles = load_profiles(prof_path) if (prof_path is None or Path(prof_path).is_file()) else {}
    rows = []
    manifest = run / "episodes.tsv"
    if manifest.is_file():
        with manifest.open(newline="") as f:
            for m in csv.DictReader(f, delimiter="\t"):
                events_path = m.get("events_path") or ""
                ev = read_events(events_path) if events_path else []
                end = next((e for e in reversed(ev) if e.get("event") == "episode_end"), None)
                counts = (end or {}).get("llm_counts") or {}
                r = {
                    "task": m.get("task_name", ""), "task_source": m.get("task_source", ""),
                    "method": m.get("method", "") or "active", "biome": m.get("biome", ""),
                    "seed": m.get("seed", ""), "status": m.get("status", ""),
                    "success": "" if end is None else end.get("success"),
                    "outcome": "" if end is None else end.get("outcome"),
                    "steps": "" if end is None else end.get("steps"),
                    "elapsed_s": "" if end is None or end.get("elapsed_s") is None else round(end["elapsed_s"], 1),
                    "wall_s": m.get("wall_s", ""), "agent_rc": m.get("agent_rc", ""),
                    **{k: counts.get(k, "") for k in LLM_KEYS},
                    "failure_category": "" if end is None else end.get("failure_category"),
                    "auto": "", "auto_checks": "", "step_at_find": "", "success_frame": "",
                    "death_info": death_info(end),
                    "events": events_path,
                }
                if is_creative(m.get("task_path", "")) and ev:
                    c = check_episode(ev, Path(m["task_path"]).stem, profiles)
                    r["auto"] = c["auto"]
                    r["auto_checks"] = " ".join(f"{k}={'' if v is None else ('ok' if v else 'NO')}" for k, v in c["checks"].items())
                    r["step_at_find"] = c["step_at_find"] or ""
                    r["success_frame"] = c["frame"] or ""
                rows.append(r)

    with (run / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    sub_dir = run / "subgoals"
    sub_dir.mkdir(exist_ok=True)
    sub_text = {}
    for r in rows:
        if r["events"] and Path(r["events"]).is_file():
            out = sub_dir / f"{r['task']}_{r['seed']}.txt"
            res = subprocess.run([sys.executable, "-I", str(REPORT), r["events"], "--detail"],
                                 capture_output=True, text=True)
            out.write_text(res.stdout + (("\n[stderr]\n" + res.stderr) if res.returncode else ""))
            sub_text[(r["task"], r["seed"])] = "\n".join(
                l for l in res.stdout.splitlines() if not l.startswith("    ")) or res.stderr.strip()

    ran = [r for r in rows if r["status"] in ("done", "agent_timeout")]
    proc = [r for r in ran if r["outcome"] not in ("self_reported",) and not r["auto"]]
    creative = [r for r in rows if r["auto"] or r["outcome"] == "self_reported"]
    print("## Results\n")
    print(f"Planned {len(rows)} episodes, ran {len(ran)}. CSV: `{run / 'results.csv'}`\n")
    if proc:
        ok = [r for r in proc if r["success"] is True]
        print(f"- Process tasks: success {len(ok)}/{len(proc)} (inventory check).")
    if creative:
        claimed = [r for r in creative if r["outcome"] == "self_reported"]
        auto_ok = [r for r in creative if r["auto"] == "pass"]
        auto_bad = [r for r in creative if r["auto"] == "fail"]
        print(f"- Context tasks: agent claimed success in {len(claimed)}/{len(creative)}; automatic pre-check "
              f"pass {len(auto_ok)}, fail {len(auto_bad)}, other {len(creative) - len(auto_ok) - len(auto_bad)}. "
              f"The verdict needs a person: `{run / 'judge.html'}`.")
    print()
    print("| task | method | biome | seed | status | outcome | steps | wall s | planner | perception | patroller "
          "| failure_category | auto | auto checks | step at find |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['task']} | {r['method']} | {r['biome']} | {r['seed']} | {r['status']} | {r['outcome']} "
              f"| {r['steps']} | {r['wall_s']} | {r['planner_call']} | {r['perception_call']} | {r['patroller']} "
              f"| {r['failure_category']} | {r['auto']} | {r['auto_checks']} | {r['step_at_find']} |")
    deaths = [r for r in rows if r["outcome"] == "death"]
    if deaths:
        print("\n### Deaths (last hits: life lost and evidence; the game does not report the attacker)\n")
        for r in deaths:
            print(f"- {r['task']} seed {r['seed']}, step {r['steps']}: {r['death_info'] or 'not recorded (run predates damage logging)'}")
    if sub_text:
        print("\n## Per-subgoal breakdown (`tools/subgoal_report.py`)\n")
        print(f"Full traces with `--detail`: `{sub_dir}/`\n")
        for (task, seed), text in sub_text.items():
            print(f"### {task}, seed {seed}\n```\n{text}\n```\n")


if __name__ == "__main__":
    main()
