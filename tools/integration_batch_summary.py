#!/usr/bin/env python3
"""Summarize a multi-episode integration job (slurm/integration_batch.sh).

    python3 tools/integration_batch_summary.py RUN_DIR

RUN_DIR/episodes.tsv has one row per planned episode, written by the batch script:
    task_name  task_path  task_source  seed  status  agent_rc  wall_s  events_path  stdout_path
status is one of: done, agent_timeout, skipped_no_time, not_run.

Writes RUN_DIR/results.csv and RUN_DIR/subgoals/<task>_<seed>.txt (tools/subgoal_report.py
--detail), and prints a markdown section for the job summary on stdout. Standard library only.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

REPORT = Path(__file__).resolve().parent / "subgoal_report.py"
LLM_KEYS = ("planner_call", "perception_call", "patroller", "action", "subgoal")
FIELDS = ["task", "task_source", "seed", "status", "success", "outcome", "steps", "elapsed_s",
          "wall_s", "agent_rc", *LLM_KEYS, "failure_category", "events"]


def episode_end(events_path):
    p = Path(events_path)
    if not p.is_file():
        return None
    end = None
    for line in p.open(encoding="utf-8", errors="replace"):
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if rec.get("event") == "episode_end":
            end = rec
    return end


def main():
    run = Path(sys.argv[1])
    manifest = run / "episodes.tsv"
    rows = []
    if manifest.is_file():
        for line in manifest.read_text().splitlines():
            if not line.strip() or line.startswith("task_name\t"):
                continue
            parts = line.split("\t")
            parts += [""] * (9 - len(parts))
            name, path, source, seed, status, rc, wall, events, _stdout = parts[:9]
            end = episode_end(events) if events else None
            counts = (end or {}).get("llm_counts") or {}
            rows.append({
                "task": name, "task_source": source, "seed": seed, "status": status,
                "success": "" if end is None else end.get("success"),
                "outcome": "" if end is None else end.get("outcome"),
                "steps": "" if end is None else end.get("steps"),
                "elapsed_s": "" if end is None or end.get("elapsed_s") is None else round(end["elapsed_s"], 1),
                "wall_s": wall, "agent_rc": rc,
                **{k: counts.get(k, "") for k in LLM_KEYS},
                "failure_category": "" if end is None else end.get("failure_category"),
                "events": events,
            })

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
            # Table part only (before the first indented detail line).
            sub_text[(r["task"], r["seed"])] = "\n".join(
                l for l in res.stdout.splitlines() if not l.startswith("    ")) or res.stderr.strip()

    ran = [r for r in rows if r["status"] in ("done", "agent_timeout")]
    ok = [r for r in ran if r["success"] is True]
    print("## Results\n")
    print(f"Planned {len(rows)} episodes, ran {len(ran)}, success {len(ok)}/{len(ran)}. "
          f"CSV: `{run / 'results.csv'}`\n")
    print("| task | source | seed | status | success | outcome | steps | elapsed s | wall s "
          "| planner | perception | patroller | action | subgoal | failure_category |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['task']} | {r['task_source']} | {r['seed']} | {r['status']} | {r['success']} "
              f"| {r['outcome']} | {r['steps']} | {r['elapsed_s']} | {r['wall_s']} "
              f"| {r['planner_call']} | {r['perception_call']} | {r['patroller']} | {r['action']} "
              f"| {r['subgoal']} | {r['failure_category']} |")
    if sub_text:
        print("\n## Per-subgoal breakdown (`tools/subgoal_report.py`)\n")
        print(f"Full traces with `--detail`: `{sub_dir}/`\n")
        for (task, seed), text in sub_text.items():
            print(f"### {task}, seed {seed}\n```\n{text}\n```\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 tools/integration_batch_summary.py RUN_DIR")
    main()
