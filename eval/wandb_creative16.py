#!/usr/bin/env python3
"""Upload one eval/run_creative16.py run to W&B: summary, episode table with start/stop frames,
the start-frame check and the time/weather curves (probe runs).

  WANDB_DIR=/outside/the/repo python eval/wandb_creative16.py RUN_DIR --name NAME [--group creative16]

Run eval/creative16_report.py on RUN_DIR first; this script reads the same records.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import creative16_report as report  # noqa: E402


def main(argv=None):
    import wandb

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--name", required=True)
    ap.add_argument("--project", default="mp5-table3")
    ap.add_argument("--entity", default="jl16678-new-york-university")
    ap.add_argument("--group", default="creative16")
    ap.add_argument("--note", default="")
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir)
    repo = Path(__file__).resolve().parents[1]
    recs = report.records(run_dir)
    rows = [report.episode_row(r) for r in recs]
    summary = report.summarize(rows)
    first = recs[0] if recs else {}
    run = wandb.init(project=args.project, entity=args.entity, group=args.group, name=args.name,
                     notes=args.note, config={"protocol": "creative16-v3", "difficulty": first.get("difficulty"),
                                              "policy": first.get("policy"), "find_mode": first.get("find_mode"),
                                              "max_steps": first.get("max_steps"), "episodes": len(recs)})
    flat = {k: v for k, v in summary.items() if k != "counts" and v is not None}
    flat.update({f"count_{k}": v for k, v in summary["counts"].items()})
    run.log(flat)
    run.summary.update(flat)

    cols = list(rows[0]) + ["start", "stop"] if rows else []
    table = wandb.Table(columns=cols)
    for rec, row in zip(recs, rows):
        ep = run_dir / rec["task"] / str(rec["seed"])
        imgs = [wandb.Image(str(ep / f)) if (ep / f).exists() else None for f in ("start.png", "end.png")]
        table.add_data(*[row[c] if not isinstance(row[c], bool) else str(row[c]) for c in rows[0]], *imgs)
    run.log({"episodes": table})
    run.log({"categories": wandb.plot.bar(
        wandb.Table(data=[[k, v] for k, v in summary["counts"].items()], columns=["category", "episodes"]),
        "category", "episodes", title="A stop on met / B false stop / C missed / D never met / E death")})

    if any("start_state" in r for r in recs) and first.get("find_mode") == "never":
        specs = {r["task"]: json.loads((repo / "lfnav" / "tasks" / "specs" / f"{r['task']}.json").read_text())
                 for r in recs}
        probe = [report.probe_row(r, specs[r["task"]]) for r in recs]
        run.log({"start_frame_check": wandb.Table(columns=list(probe[0]), data=[list(p.values()) for p in probe])})
        curves = run_dir / "creative16_curves.png"
        if curves.exists():
            run.log({"time_weather_curves": wandb.Image(str(curves))})
    print(run.url)
    run.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
