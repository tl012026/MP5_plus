#!/usr/bin/env python3
"""Rerun lists for Table 3 episodes that have no usable result.

    python3 tools/table3_rerun_list.py JOBS_FILE [JOBS_FILE ...] --out-dir DIR \
        [--per-job-active 2] [--per-job-caption 5] [--results-root /scratch/wz2999/integration_test]

Reads the same state as tools/table3_report.py: an episode needs a rerun when no job has a
usable result for it (not run, interrupted, skipped for time, outcome error / no episode_end,
or its job never wrote episodes.tsv, e.g. cancelled while pending or killed hard). Failures
(fail, timeout, death, episode time limit) and self-reported episodes are results and are not
rerun. Jobs still pending or running in squeue are reported and their episodes left out.

Writes DIR/rerun_A_01.txt ... and DIR/rerun_G_01.txt ... (one list per job) in the TASK_LIST
format, and prints what it wrote. Submit them with slurm/submit_table3.sh, appending to the
same JOBS_FILE so the report sees the reruns. Standard library only.
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from context_checks import load_profiles  # noqa: E402
from table3_report import episode_states, parse_list, read_jobs  # noqa: E402

TASK_DIR = HERE.parent / "MP5_agent/agent/tasks/creative"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--per-job-active", type=int, default=2)
    ap.add_argument("--per-job-caption", type=int, default=5)
    ap.add_argument("--results-root", default="/scratch/wz2999/integration_test")
    ap.add_argument("--profiles", default=None)
    a = ap.parse_args()
    jobs = read_jobs(a.jobs)
    active = set()
    try:
        q = subprocess.run(["squeue", "-h", "-o", "%i", "-j", ",".join(j["job_id"] for j in jobs)],
                           capture_output=True, text=True, timeout=60)
        active = set(q.stdout.split())
    except (OSError, subprocess.SubprocessError):
        print("WARNING: squeue failed; cannot tell which jobs are still queued or running", file=sys.stderr)
    if active:
        print(f"Still queued or running (their episodes are left out): {' '.join(sorted(active))}")
    busy = set()
    for j in jobs:
        if j["job_id"] in active:
            busy.update(parse_list(j["list"]))
    planned, state = episode_states(jobs, a.results_root, load_profiles(a.profiles))
    todo = [k for k in planned if k not in busy and state.get(k, {"class": "missing"})["class"] == "missing"]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for method, tag, per in (("active", "A", a.per_job_active), ("caption", "G", a.per_job_caption)):
        eps = [k for k in todo if k[2] == method]
        for i in range(0, len(eps), per):
            f = out / f"rerun_{tag}_{i // per + 1:02d}.txt"
            lines = [f"# rerun of Table 3 episodes without a usable result ({', '.join(a.jobs)})"]
            for task, seed, m, biome in eps[i:i + per]:
                st = state.get((task, seed, m, biome), {})
                lines.append(f"# was: run {st.get('run') or '-'}, status {st.get('status', 'no result')}, outcome {st.get('outcome')}")
                lines.append(f"{TASK_DIR / (task + '.json')} {seed} method={m}" + (f" biome={biome}" if biome else ""))
            f.write_text("\n".join(lines) + "\n")
            print(f"wrote {f}: {len(eps[i:i + per])} episodes")
    print(f"{len(todo)} of {len(planned)} planned episodes need a rerun.")


if __name__ == "__main__":
    main()
