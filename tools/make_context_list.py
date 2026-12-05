#!/usr/bin/env python3
"""Write a TASK_LIST for slurm/integration_batch.sh with Table 3 (creative) episodes.

    python3 tools/make_context_list.py --tasks 1-4,2-4,3-1,4-4 --methods active \
        --episodes 2 --out /scratch/.../lists/pilot_active.txt [--seed-base 10001]

For each task and method, episode k = 0..N-1:
  tasks whose profile rotates biomes:  biome = rotation_biomes[k % B], seed = seed_base + k // B
                                       (N = 50 gives the paper's 10 biomes x 5 seeds)
  tasks with a fixed biome:            seed = seed_base + k
Profiles and the rotation list come from configs/context_tasks.json (--profiles).
"""
import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True, help="comma-separated task ids, e.g. 1-4,2-4 or 'all'")
    ap.add_argument("--methods", default="active", help="comma-separated: active,caption")
    ap.add_argument("--episodes", type=int, required=True, help="episodes per task and method")
    ap.add_argument("--seed-base", type=int, default=10001)
    ap.add_argument("--profiles", default=str(REPO / "configs/context_tasks.json"))
    ap.add_argument("--task-dir", default=str(REPO / "MP5_agent/agent/tasks/creative"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prof = json.loads(Path(a.profiles).read_text())
    tasks = sorted(prof["tasks"]) if a.tasks == "all" else [t.strip() for t in a.tasks.split(",") if t.strip()]
    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    biomes = prof["rotation_biomes"]
    bad = [t for t in tasks if t not in prof["tasks"]] + [m for m in methods if m not in ("active", "caption")]
    if bad:
        raise SystemExit(f"unknown task ids or methods: {bad}")
    lines = [f"# Table 3 context tasks: {','.join(tasks)} x {','.join(methods)} x {a.episodes} episodes, "
             f"seed base {a.seed_base}; profiles {a.profiles}",
             "# format: <task json> <seed> method=<active|caption> [biome=<name>]"]
    for t in tasks:
        p = prof["tasks"][t]
        path = Path(a.task_dir) / f"{t}.json"
        if not path.is_file():
            raise SystemExit(f"missing task file {path}")
        if p.get("unsupported"):
            lines.append(f"# NOTE {t}: {p['unsupported']}")
        for m in methods:
            for k in range(a.episodes):
                if p.get("rotate_biome"):
                    lines.append(f"{path} {a.seed_base + k // len(biomes)} method={m} biome={biomes[k % len(biomes)]}")
                else:
                    lines.append(f"{path} {a.seed_base + k} method={m}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines) + "\n")
    print(f"wrote {a.out}: {sum(not l.startswith('#') for l in lines)} episodes")


if __name__ == "__main__":
    main()
