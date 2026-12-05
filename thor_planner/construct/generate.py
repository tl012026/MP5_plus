"""Sample constructed tasks through make_construct, and record what replay needs.

Headless mode is the package's own switch: set THOR_PLATFORM=CloudRendering.
This module does not change anything inside make_construct_pkg.
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Sample constructed conditional-target tasks.")
    parser.add_argument("--per-level", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__" and any(flag in sys.argv for flag in ("-h", "--help")):
    parse_args()


_PKG = Path(__file__).resolve().parents[1] / "make_construct_pkg"
sys.path.insert(0, str(_PKG))
_ARGV = sys.argv[:]
sys.argv = [sys.argv[0]]
import make_construct as mc  # noqa: E402
sys.argv = _ARGV

_ORIG_STEP = mc.Sim.step


def _step(self, *args, **kwargs):
    action = args[0] if args else kwargs.get("action")
    if action == "InitialRandomSpawn":
        self.last_spawn = dict(kwargs)
    return _ORIG_STEP(self, *args, **kwargs)


mc.Sim.step = _step


def configure(per_level, out, seed):
    mc.PER_LEVEL = int(per_level)
    mc.OUT = Path(out)
    mc.rng = random.Random(int(seed))


def _final_states(sim, task):
    recorded = {}
    for role, oid in task["roles"].items():
        obj = sim.get(oid)
        recorded[role] = {
            "isDirty": obj["isDirty"],
            "isFilledWithLiquid": obj["isFilledWithLiquid"],
            "fillLiquid": obj["fillLiquid"],
        }
    return recorded


def run():
    (mc.OUT / "images").mkdir(parents=True, exist_ok=True)
    sim = mc.Sim()
    qs, tasks, fails = [], [], Counter()
    for level in (1, 2, 3, 4):
        made, attempts = 0, 0
        combos = mc.COMBOS[level]
        quota = {i: mc.PER_LEVEL // len(combos) + (i < mc.PER_LEVEL % len(combos)) for i in range(len(combos))}
        got = Counter()
        while made < mc.PER_LEVEL and attempts < mc.PER_LEVEL * (40 if level == 4 else 15):
            attempts += 1
            scene = mc.rng.choice(mc.KITCHENS)
            ci = min((i for i in quota if got[i] < quota[i]), key=lambda i: got[i] / quota[i])
            try:
                task, why = mc.build(sim, scene, level, combos[ci])
                if task is None:
                    fails[(level, "+".join(combos[ci]), why.split("_")[0] + "_" + why.split("_")[1] if "_" in why else why)] += 1
                    continue
                base = mc.find_view(sim, task)
                if base is None:
                    fails[(level, "+".join(combos[ci]), "no_view")] += 1
                    continue
                tid = f"L{level}_{made:03d}_{scene}"
                mc.make_questions(sim, task, base, tid, qs)
                task.pop("_lights_violated_img", None)
                task["id"] = tid
                task["poses"] = [dict(objectName=o["name"], position=o["position"], rotation=o["rotation"])
                                 for o in sim.objs if o["pickupable"] or o["moveable"]]
                task["spawn"] = sim.last_spawn
                task["final_states"] = _final_states(sim, task)
                task["camera"] = {"width": mc.W, "height": mc.H, "fov": mc.FOV}
                tasks.append(task)
                made += 1
                got[ci] += 1
                print(f"L{level} {made}/{mc.PER_LEVEL} ({attempts} attempts) {scene} {task['type']} {task['kinds']}",
                      flush=True)
            except Exception as e:
                fails[(level, "exception")] += 1
                print("exception", scene, repr(e)[:150], flush=True)
                sim.restart(scene)
        with open(mc.OUT / "questions.jsonl", "w") as handle:
            for question in qs:
                handle.write(json.dumps(question) + "\n")
        with open(mc.OUT / "tasks.jsonl", "w") as handle:
            for task in tasks:
                handle.write(json.dumps(task, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")
    sim.c.stop()
    print("failures:", dict(fails))
    print("questions:", Counter((q["task"], q["meta"]["level"]) for q in qs))


def main():
    args = parse_args()
    configure(args.per_level, args.out, args.seed)
    run()


if "--per-level" in sys.argv:
    _cli = parse_args()
    configure(_cli.per_level, _cli.out, _cli.seed)


if __name__ == "__main__":
    main()
