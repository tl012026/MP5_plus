#!/usr/bin/env python3
"""Table 3 / Table 14 style results for a set of Table 3 jobs, after human judging.

    python3 tools/table3_report.py JOBS_FILE [JOBS_FILE ...] --judgements CSV [CSV ...] \
        [--out report.md] [--csv episodes.csv] [--results-root /scratch/wz2999/integration_test]

JOBS_FILE: written by slurm/submit_table3.sh (job_id, method, list, ...); the run of job J is
RESULTS_ROOT/J (episodes.tsv). CSV: files downloaded from the judge.html pages ("Download
CSV": run, task, method, biome, seed, auto, human, note); several files and repeated
downloads are fine, the last non-empty verdict per episode wins.

Every planned episode (the lines of the lists in JOBS_FILE) is one of:
  success   the agent ended the task itself (outcome self_reported) and the person judged
            the accepted frame "pass"
  failure   self_reported and judged "fail" or "unclear"; or the agent did not end the task
            (outcome fail, timeout, death, agent_timeout): per the paper (Sec. 4.1), not ending
            the task counts as failure, so these need no human verdict
  pending   self_reported but not judged yet
  missing   not run, interrupted, skipped, outcome error, or no result: rerun it
            (tools/table3_rerun_list.py)
When an episode ran in several jobs (a rerun), the last job with a usable result counts.
Success rate per task = success / (success + failure); a level's rate = mean of its tasks'
rates, as in the paper. Paper numbers: MP5 rows of Table 3 and Table 14 (arXiv 2312.07472v4,
checked against the PDF text). The paper's own Table 3 MP5 G Mid (82.5) differs from the
mean of its Table 14 rows (86.0); both are shown.

Also reports agreement between the automatic pre-check (tools/context_checks.py: pass/fail/
unknown at the accepted frame) and the human verdict on judged self_reported episodes.
Standard library only.
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from context_checks import check_episode, load_profiles, read_events  # noqa: E402

LEVELS = [("Easy", ["1-1", "1-2", "1-3", "1-4"]), ("Mid", ["2-1", "2-2", "2-3", "2-4"]),
          ("Hard", ["3-1", "3-2", "3-3", "3-4"]), ("Complex", ["4-1", "4-2", "4-3", "4-4"])]
PAPER_T3 = {"A": [98.5, 94.5, 93.0, 91.0], "G": [90.0, 82.5, 77.5, 67.5]}
PAPER_T14 = {  # task: (MP5 A, MP5 G)
    "1-1": (98.0, 94.0), "1-2": (100.0, 92.0), "1-3": (98.0, 88.0), "1-4": (98.0, 86.0),
    "2-1": (98.0, 90.0), "2-2": (96.0, 82.0), "2-3": (92.0, 88.0), "2-4": (92.0, 84.0),
    "3-1": (94.0, 80.0), "3-2": (98.0, 78.0), "3-3": (90.0, 76.0), "3-4": (90.0, 76.0),
    "4-1": (92.0, 74.0), "4-2": (92.0, 70.0), "4-3": (86.0, 64.0), "4-4": (94.0, 62.0)}
TAG = {"active": "A", "caption": "G"}
NOT_ENDED = {"fail", "timeout", "death"}


def read_jobs(paths):
    jobs = []
    for p in paths:
        with open(p, newline="") as f:
            jobs += list(csv.DictReader(f, delimiter="\t"))
    return jobs


def parse_list(path):
    """Planned episodes of one list: (task_id, seed, method, biome)."""
    out = []
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].split()
        if len(line) < 2:
            continue
        opts = dict(o.split("=", 1) for o in line[2:] if "=" in o)
        out.append((Path(line[0]).stem, line[1], opts.get("method", "active"), opts.get("biome", "")))
    return out


def episode_states(jobs, results_root, profiles):
    """key (task, seed, method, biome) -> state dict, last usable job wins; plus planned keys."""
    planned, state = [], {}
    for j in jobs:
        for k in parse_list(j["list"]):
            if k not in planned:
                planned.append(k)
    for j in sorted(jobs, key=lambda j: int(j["job_id"])):
        run = Path(results_root) / j["job_id"]
        man = run / "episodes.tsv"
        if not man.is_file():
            continue
        with man.open(newline="") as f:
            for m in csv.DictReader(f, delimiter="\t"):
                k = (Path(m["task_path"]).stem, m["seed"], m.get("method") or "active", m.get("biome") or "")
                ev = read_events(m.get("events_path") or "")
                end = next((e for e in reversed(ev) if e.get("event") == "episode_end"), None)
                outcome = (end or {}).get("outcome")
                st = {"run": run.name, "status": m["status"], "outcome": outcome,
                      "steps": (end or {}).get("steps"), "events": m.get("events_path")}
                if m["status"] == "agent_timeout":
                    st["class"] = "failure"
                elif m["status"] != "done" or outcome in (None, "error"):
                    st["class"] = "missing"
                elif outcome == "self_reported":
                    st["class"] = "judge"
                    st["auto"] = check_episode(ev, k[0], profiles)["auto"]
                elif outcome in NOT_ENDED:
                    st["class"] = "failure"
                else:
                    st["class"] = "missing"
                if st["class"] != "missing" or k not in state or state[k]["class"] == "missing":
                    state[k] = st
    return planned, state


def read_judgements(paths):
    """(run, task, method, biome, seed) -> verdict; the last non-empty one wins."""
    out = {}
    for p in paths or []:
        with open(p, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                v = (r.get("human") or "").strip().lower()
                if v:
                    out[(r["run"], r["task"], r["method"], r.get("biome", ""), r["seed"])] = (v, r.get("note", ""))
    return out


def pct(x):
    return "–" if x is None else f"{x:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--judgements", nargs="*", default=[])
    ap.add_argument("--results-root", default="/scratch/wz2999/integration_test")
    ap.add_argument("--profiles", default=None)
    ap.add_argument("--out", default="")
    ap.add_argument("--csv", default="")
    a = ap.parse_args()
    profiles = load_profiles(a.profiles)
    planned, state = episode_states(read_jobs(a.jobs), a.results_root, profiles)
    judged = read_judgements(a.judgements)

    rows, counts = [], defaultdict(lambda: defaultdict(int))
    agree = defaultdict(int)
    for k in planned:
        task, seed, method, biome = k
        st = state.get(k, {"class": "missing", "status": "no result", "run": ""})
        final, human, note = st["class"], "", ""
        if final == "judge":
            v = judged.get((st["run"], task, method, biome, seed))
            if v is None:
                final = "pending"
            else:
                human, note = v
                final = "success" if human == "pass" else "failure"
                if st.get("auto") in ("pass", "fail"):
                    agree["n"] += 1
                    agree[f"auto_{st['auto']}_human_{'pass' if human == 'pass' else 'not_pass'}"] += 1
                    agree["same"] += (st["auto"] == "pass") == (human == "pass")
                else:
                    agree["auto_unknown"] += 1
        counts[(task, method)][final] += 1
        rows.append({"task": task, "method": method, "biome": biome, "seed": seed, "run": st.get("run", ""),
                     "status": st.get("status", ""), "outcome": st.get("outcome", ""), "steps": st.get("steps", ""),
                     "auto": st.get("auto", ""), "human": human, "final": final, "note": note})

    def rate(task, method):
        c = counts[(task, method)]
        n = c["success"] + c["failure"]
        return None if n == 0 else 100.0 * c["success"] / n

    L = []
    tot = defaultdict(int)
    for c in counts.values():
        for kk, v in c.items():
            tot[kk] += v
    L.append("# Table 3 reproduction (small run)\n")
    L.append(f"- Planned episodes: {len(planned)}; success {tot['success']}, failure {tot['failure']}, "
             f"**pending human judgement {tot['pending']}**, **missing (rerun) {tot['missing']}**.")
    L.append("- Success = agent ended the task and a person judged the accepted frame \"pass\"; not ending "
             "the task (fail, timeout, death) is a failure. Rates exclude pending and missing episodes.\n")
    L.append("## Average success rate (%) by level (format of the paper's Table 3)\n")
    L.append("| Method | Strategy | Easy | Mid | Hard | Complex | episodes counted |")
    L.append("|---|---|---|---|---|---|---|")
    for method in ("caption", "active"):
        vals, n = [], 0
        for _, tasks in LEVELS:
            rs = [rate(t, method) for t in tasks]
            rs = [r for r in rs if r is not None]
            vals.append(sum(rs) / len(rs) if rs else None)
            n += sum(counts[(t, method)]["success"] + counts[(t, method)]["failure"] for t in tasks)
        L.append(f"| Ours (MP5 reproduction) | {TAG[method]} | " + " | ".join(pct(v) for v in vals) + f" | {n} |")
    for s in ("G", "A"):
        L.append(f"| MP5, paper Table 3 | {s} | " + " | ".join(pct(v) for v in PAPER_T3[s]) + " | 50 per task |")
    L.append("\nPaper Table 14 level averages for MP5 G: " + ", ".join(
        f"{lv} {sum(PAPER_T14[t][1] for t in ts) / 4:.1f}" for lv, ts in LEVELS) + " (Mid differs from Table 3).\n")

    L.append("## Per task (format of the paper's Table 14)\n")
    L.append("| Level | Task | Ours A (%) | A success / counted (pending, missing) | Ours G (%) | G success / counted (pending, missing) | Paper MP5 A | Paper MP5 G |")
    L.append("|---|---|---|---|---|---|---|---|")
    for lv, tasks in LEVELS:
        for t in tasks:
            cells = []
            for method in ("active", "caption"):
                c = counts[(t, method)]
                cells += [pct(rate(t, method)), f"{c['success']}/{c['success'] + c['failure']} ({c['pending']}, {c['missing']})"]
            L.append(f"| {lv} | {t} | " + " | ".join(cells) + f" | {PAPER_T14[t][0]:.1f} | {PAPER_T14[t][1]:.1f} |")

    L.append("\n## Automatic pre-check vs human verdict\n")
    if agree["n"]:
        L.append(f"- Agreement on {agree['n']} judged episodes with an auto pass/fail: "
                 f"**{100.0 * agree['same'] / agree['n']:.1f}%** ({agree['same']}/{agree['n']}); auto \"unknown\": {agree['auto_unknown']}.")
        L.append("\n| | human pass | human fail/unclear |\n|---|---|---|")
        L.append(f"| auto pass | {agree['auto_pass_human_pass']} | {agree['auto_pass_human_not_pass']} |")
        L.append(f"| auto fail | {agree['auto_fail_human_pass']} | {agree['auto_fail_human_not_pass']} |")
    else:
        L.append(f"- No judged episode with an auto pass/fail yet (auto \"unknown\": {agree['auto_unknown']}).")
    miss = [r for r in rows if r["final"] in ("missing", "pending")]
    if miss:
        L.append("\n## Not counted yet\n")
        for r in miss:
            L.append(f"- {r['final']}: {r['task']} {TAG[r['method']]} {r['biome'] or ''} seed {r['seed']} "
                     f"(run {r['run'] or '-'}, status {r['status']}, outcome {r['outcome']})")
    text = "\n".join(L) + "\n"
    print(text)
    if a.out:
        Path(a.out).write_text(text)
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["task"])
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
