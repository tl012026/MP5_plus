#!/usr/bin/env python3
"""Report on a batch of Parser runs made by slurm/run_parser_batch.sh. No API calls.

    python3 tools/parser_batch_report.py BATCH_DIR

BATCH_DIR/goals.tsv lists one goal per row: slug, item, quantity, rc. Each goal's
tools/parse_task.py output is in BATCH_DIR/<slug>/. BATCH_DIR/meta.json gives the knowledge
file. Writes BATCH_DIR/report.csv and BATCH_DIR/runnable_tasks.txt (one "<task.json> 10001"
line per runnable goal, for slurm/integration_batch.sbatch). Prints a markdown report.

Per goal:
  status          runnable (process/generated_task.json written), plan_only (validated, but
                  the runner needs one final subgoal matching the goal quantity), invalid,
                  needs_knowledge, or error (no validation.json; see <slug>.log)
  order           execution order "task xN -> ..."
  coal check      for smelting subgoals (knowledge "processing": "smelting"): coal needed,
                  ceil(N / items_per_unit) per subgoal, vs coal subgoals in the plan. The
                  validator in task_parser.py does not count fuel.
  vs handwritten  differences from MP5_agent/agent/tasks/process/*.json with the same final
                  item, if one exists (order, quantity, material, tool, platform)
"""
import csv
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HANDWRITTEN_DIR = REPO / "MP5_agent/agent/tasks/process"


def load(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def handwritten_by_final_item():
    out = {}
    for p in sorted(HANDWRITTEN_DIR.glob("*.json")):
        tasks = load(p)
        if isinstance(tasks, list) and tasks:
            out[tasks[0].get("task")] = (p, tasks[::-1])  # files are reverse execution order
    return out


def record_for(task_name, records):
    if task_name in records:
        return records[task_name]
    for r in records.values():
        if r.get("output_item") == task_name:
            return r
    return None


def coal_check(order, records):
    need, notes = 0, []
    for t in order:
        r = record_for(t.get("task"), records) or {}
        if r.get("processing") == "smelting":
            per = (r.get("fuel") or {}).get("items_per_unit", 8)
            n = math.ceil(int(t.get("quantity") or 0) / per)
            need += n
            notes.append(f"{t.get('task')} x{t.get('quantity')} needs {n}")
    if not notes:
        return "", "no smelting"
    have = sum(int(t.get("quantity") or 0) for t in order if t.get("task") == "coal")
    verdict = "ok" if have >= need else "MISSING"
    return verdict, f"{verdict}: needs {need} coal ({'; '.join(notes)}), plan mines {have}"


def diff_handwritten(order, hand):
    if hand is None:
        return "-"
    path, horder = hand
    diffs = []
    a = [t.get("task") for t in order]
    b = [t.get("task") for t in horder]
    if a != b:
        if sorted(a) == sorted(b):
            diffs.append("order differs")
        else:
            extra, missing = sorted(set(a) - set(b)), sorted(set(b) - set(a))
            if extra:
                diffs.append(f"extra {extra}")
            if missing:
                diffs.append(f"missing {missing}")
            if not extra and not missing:
                diffs.append("subgoal counts differ")
    hb = {t.get("task"): t for t in horder}
    for t in order:
        h = hb.get(t.get("task"))
        if not h:
            continue
        for k in ("quantity", "material", "tool", "platform"):
            if t.get(k) != h.get(k):
                diffs.append(f"{t.get('task')}.{k} {t.get(k)} vs {h.get(k)}")
    return f"{path.name}: " + ("same" if not diffs else "; ".join(diffs))


def main():
    batch = Path(sys.argv[1])
    meta = load(batch / "meta.json", {})
    knowledge = load(meta.get("knowledge", REPO / "MP5_agent/agent/knowledge/process.json"), {})
    records = knowledge.get("records", {})
    hand = handwritten_by_final_item()
    rows = []
    for line in (batch / "goals.tsv").read_text().splitlines()[1:]:
        if not line.strip():
            continue
        slug, item, qty, rc = (line.split("\t") + ["", "", "", ""])[:4]
        d = batch / slug
        val = load(d / "validation.json")
        attempts = load(d / "attempts.json", [])
        order = load(d / "execution_order.json")
        task_json = d / "process" / "generated_task.json"
        if val is None:
            status, err = "error", f"no validation.json (rc {rc}); see {slug}.log"
        elif not val.get("passed"):
            status = "needs_knowledge" if val.get("status") == "needs_knowledge" else "invalid"
            err = str(val.get("error", ""))[:200]
        elif task_json.is_file():
            status, err = "runnable", ""
        else:
            status, err = "plan_only", str(val.get("reason", ""))[:200]
        if not isinstance(order, list):
            order = []
        verdict, coal = coal_check(order, records) if order else ("", "")
        rows.append({
            "goal": f"{item} x{qty}", "slug": slug, "status": status, "attempts": len(attempts),
            "subgoals": len(order),
            "order": " -> ".join(f"{t.get('task')} x{t.get('quantity')}" for t in order),
            "coal_check": coal, "coal_verdict": verdict,
            "vs_handwritten": diff_handwritten(order, hand.get(item)) if order else "-",
            "error": err, "task_json": str(task_json) if status == "runnable" else "",
        })

    with (batch / "report.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["goal"])
        w.writeheader()
        w.writerows(rows)
    runnable = [r for r in rows if r["status"] == "runnable"]
    with (batch / "runnable_tasks.txt").open("w") as f:
        f.write(f"# Runnable Parser task files from {batch} (seed 10001); edit before use.\n")
        f.write("# format: <task json path> <seed>   (TASK_LIST for slurm/integration_batch.sbatch)\n")
        for r in runnable:
            f.write(f"{r['task_json']} 10001\n")

    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(f"# Parser batch report: `{batch}`\n")
    print(f"- Knowledge: `{meta.get('knowledge', '?')}` (sha256 {meta.get('knowledge_sha256', '?')[:12]}), "
          f"repo {meta.get('repo_commit', '?')}, model {meta.get('model', '?')}")
    print(f"- Goals: {len(rows)}; " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    missing_coal = [r["goal"] for r in rows if r["coal_verdict"] == "MISSING"]
    print(f"- Smelting plans without enough mined coal: {missing_coal or 'none'} "
          "(the run config starts with 6 coal; the validator does not count fuel)")
    print(f"- Runnable task list: `{batch / 'runnable_tasks.txt'}`; CSV: `{batch / 'report.csv'}`\n")
    print("| goal | status | attempts | subgoals | coal check | vs handwritten | error / reason |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        cell = lambda s: str(s).replace("|", "\\|")
        print(f"| {r['goal']} | {r['status']} | {r['attempts']} | {r['subgoals']} | {cell(r['coal_check'])} "
              f"| {cell(r['vs_handwritten'])} | {cell(r['error'])} |")
    print("\n## Execution order per goal\n")
    for r in rows:
        print(f"- **{r['goal']}** ({r['status']}): {r['order'] or '-'}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 tools/parser_batch_report.py BATCH_DIR")
    main()
