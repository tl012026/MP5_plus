"""Minimal conditional object search in AI2-THOR (no VLM yet).

Task:   "find a <Type> that is on a <Receptacle>", with same-type distractors elsewhere.
Nav:    frontier exploration over reachable positions (privileged free-space map, same for all verifiers).
Verify: oracle (metadata) for now. A VLM verifier will plug into `verify()` later.
Judge:  SR (MP5-style: stopped while a satisfying instance is visible), SR@1m (plus distance <= 1.0 m),
        false stop (stopped on a distractor), timeout.

Usage:  python thor_min.py --episodes 10 --out runs/min_oracle
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np
from PIL import Image
from ai2thor.controller import Controller
from ai2thor.platform import CloudRendering

TYPES = ["Mug", "Apple", "Bowl", "Cup", "Egg", "Potato", "Tomato", "Bread", "Plate", "SoapBottle", "Spatula", "Knife"]
# open surfaces only: an object inside a closed container can never be seen without an Open action
RECEPTACLES = ["CounterTop", "DiningTable", "SinkBasin", "Shelf", "StoveBurner"]
CLOSED = {"Fridge", "Cabinet", "Drawer", "Microwave", "Safe", "Box"}
KITCHENS = [f"FloorPlan{i}" for i in range(1, 31)]
FOV = 90.0
SEE_RANGE = 3.0      # a reachable point counts as "seen" when inside the FOV and within this range
STEP_M = 0.33        # forward step length in metres
SCAN_DEG = 30        # rotation step for the 360 degree scan


def recep_types(obj) -> list[str]:
    out = []
    for rid in obj.get("parentReceptacles") or []:
        out.append(rid.split("|")[0])
    return out


def satisfies(obj, task) -> bool:
    return obj["objectType"] == task["type"] and task["receptacle"] in recep_types(obj)


# ---------------------------------------------------------------- task generation
def make_task(c: Controller, rng: random.Random, scene: str, tries: int = 12):
    for k in range(tries):
        c.reset(scene=scene)
        seed = rng.randrange(10**6)
        t = rng.choice(TYPES)
        ev = c.step(action="InitialRandomSpawn", randomSeed=seed, forceVisible=False, numPlacementAttempts=5,
                    placeStationary=True, numDuplicatesOfType=[{"objectType": t, "count": 3}])
        objs = [o for o in ev.metadata["objects"] if o["objectType"] == t
                and not any(r in CLOSED for r in recep_types(o))]          # visible-able instances only
        by_recep = {}
        for o in objs:
            for r in recep_types(o):
                by_recep.setdefault(r, []).append(o["objectId"])
        cands = [r for r in RECEPTACLES if by_recep.get(r) and len(objs) > len(by_recep[r])]
        if not cands:
            continue
        r = rng.choice(cands)
        task = {"scene": scene, "spawn_seed": seed, "type": t, "receptacle": r,
                "text": f"Find a {t} that is on/in a {r}.",
                "n_target": len(by_recep[r]), "n_distractor": len(objs) - len(by_recep[r])}
        return task
    return None


def place_agent(c: Controller, rng: random.Random, task):
    reach = c.step(action="GetReachablePositions").metadata["actionReturn"]
    for _ in range(30):
        p = rng.choice(reach)
        yaw = rng.choice(range(0, 360, 30))
        ev = c.step(action="Teleport", position=p, rotation={"x": 0, "y": yaw, "z": 0}, horizon=30, standing=True)
        if not ev.metadata["lastActionSuccess"]:
            continue
        vis_target = any(o["visible"] and satisfies(o, task) for o in ev.metadata["objects"])
        if not vis_target:           # start without the answer in view
            return reach, ev
    return reach, ev


# ---------------------------------------------------------------- navigation helpers
def agent_pose(ev):
    a = ev.metadata["agent"]
    return a["position"]["x"], a["position"]["z"], a["rotation"]["y"]


def mark_seen(seen: set, reach, ev):
    x, z, yaw = agent_pose(ev)
    for i, p in enumerate(reach):
        dx, dz = p["x"] - x, p["z"] - z
        d = math.hypot(dx, dz)
        if d < 0.3:
            seen.add(i)
            continue
        if d > SEE_RANGE:
            continue
        ang = math.degrees(math.atan2(dx, dz))
        diff = (ang - yaw + 540) % 360 - 180
        if abs(diff) <= FOV / 2:
            seen.add(i)


def turn_to(c, ev, tx, tz):
    x, z, yaw = agent_pose(ev)
    want = math.degrees(math.atan2(tx - x, tz - z))
    delta = (want - yaw + 540) % 360 - 180
    if abs(delta) < 1:
        return ev
    return c.step(action="RotateRight" if delta > 0 else "RotateLeft", degrees=abs(delta))


def shortest_corners(c, ev, target):
    a = ev.metadata["agent"]["position"]
    try:
        from ai2thor.util.metrics import get_shortest_path_to_point
        return get_shortest_path_to_point(c, a, target)
    except Exception:
        e = c.step(action="GetShortestPathToPoint", position=a, target=target)
        ret = e.metadata.get("actionReturn") or {}
        return ret.get("corners") or []


# ---------------------------------------------------------------- verifier (plug point)
def verify(ev, task, cand):
    """Oracle verifier. Returns (decision, n_queries). Replace with VLM strategies later."""
    return satisfies(cand, task), 0


# ---------------------------------------------------------------- one episode
class Episode:
    def __init__(self, c, task, max_steps, frames_dir):
        self.c, self.task, self.max_steps, self.frames_dir = c, task, max_steps, frames_dir
        self.steps = 0
        self.queries = 0
        self.checked = set()
        self.events = []
        self.result = None

    def act(self, ev):
        """Called after every env step. Returns True when the episode is over."""
        self.steps += 1
        cands = [o for o in ev.metadata["objects"] if o["visible"] and o["objectType"] == self.task["type"]
                 and o["objectId"] not in self.checked]
        for o in cands:
            ok, nq = verify(ev, self.task, o)
            self.queries += nq
            self.checked.add(o["objectId"])
            fn = f"{self.steps:04d}_{o['objectId'].replace('|', '_')}.jpg"
            Image.fromarray(ev.frame).save(os.path.join(self.frames_dir, fn))
            self.events.append({"step": self.steps, "object": o["objectId"], "truth": satisfies(o, self.task),
                                "decision": bool(ok), "dist": round(o["distance"], 2), "frame": fn})
            if ok:
                self.finish(ev, o)
                return True
        if self.steps >= self.max_steps:
            self.result = {"outcome": "timeout"}
            return True
        return False

    def finish(self, ev, o):
        sat_visible = [x for x in ev.metadata["objects"] if x["visible"] and satisfies(x, self.task)]
        correct = satisfies(o, self.task)
        self.result = {"outcome": "stop", "stopped_on": o["objectId"], "correct": correct,
                       "sr": bool(sat_visible) and correct, "sr_1m": correct and o["distance"] <= 1.0,
                       "stop_dist": round(o["distance"], 2), "false_stop": not correct}


def run_episode(c, task, rng, max_steps, frames_dir):
    os.makedirs(frames_dir, exist_ok=True)
    reach, ev = place_agent(c, rng, task)
    ep = Episode(c, task, max_steps, frames_dir)
    seen: set = set()

    def step(action, **kw):
        nonlocal ev
        ev = c.step(action=action, **kw)
        mark_seen(seen, reach, ev)
        return ep.act(ev)

    def scan():
        for _ in range(360 // SCAN_DEG):
            if step("RotateRight", degrees=SCAN_DEG):
                return True
        return False

    mark_seen(seen, reach, ev)
    if ep.act(ev) or scan():
        return ep
    while True:
        frontier = [i for i in range(len(reach)) if i not in seen]
        if not frontier:
            ep.result = {"outcome": "explored_all"}
            return ep
        x, z, _ = agent_pose(ev)
        goal = min(frontier, key=lambda i: math.hypot(reach[i]["x"] - x, reach[i]["z"] - z))
        corners = shortest_corners(c, ev, reach[goal])
        if not corners:
            seen.add(goal)
            continue
        for cp in corners[1:]:
            ev = turn_to(c, ev, cp["x"], cp["z"])
            if ep.act(ev):
                return ep
            x, z, _ = agent_pose(ev)
            d = math.hypot(cp["x"] - x, cp["z"] - z)
            while d > 0.05:
                if step("MoveAhead", moveMagnitude=min(STEP_M, d)):
                    return ep
                if not ev.metadata["lastActionSuccess"]:
                    break
                x, z, _ = agent_pose(ev)
                d = math.hypot(cp["x"] - x, cp["z"] - z)
        seen.add(goal)
        if scan():
            return ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--out", default="runs/min_oracle")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    c = Controller(platform=CloudRendering, scene="FloorPlan1", width=512, height=512, fieldOfView=FOV,
                   visibilityDistance=10.0, gridSize=0.25, snapToGrid=False, renderDepthImage=False)
    rows = []
    for k in range(args.episodes):
        scene = KITCHENS[k % len(KITCHENS)]
        t0 = time.time()
        task = make_task(c, rng, scene)
        if task is None:
            print(f"[{k}] {scene}: no valid task, skipped", flush=True)
            continue
        ep = run_episode(c, task, rng, args.max_steps, os.path.join(args.out, f"ep{k:03d}"))
        row = {"ep": k, **task, **(ep.result or {}), "steps": ep.steps, "queries": ep.queries,
               "n_candidates_checked": len(ep.checked), "seconds": round(time.time() - t0, 1), "events": ep.events}
        rows.append(row)
        with open(os.path.join(args.out, f"ep{k:03d}.json"), "w") as f:
            json.dump(row, f, indent=1)
        print(f"[{k}] {scene} {task['text']} targets={task['n_target']} distractors={task['n_distractor']} -> "
              f"{row.get('outcome')} sr={row.get('sr')} sr_1m={row.get('sr_1m')} false_stop={row.get('false_stop')} "
              f"steps={ep.steps} cands={len(ep.checked)} {row['seconds']}s", flush=True)
    n = len(rows)
    if n:
        def rate(key):
            return sum(1 for r in rows if r.get(key)) / n
        print(f"SUMMARY n={n} SR={rate('sr'):.2f} SR@1m={rate('sr_1m'):.2f} false_stop={rate('false_stop'):.2f} "
              f"timeout={sum(r.get('outcome') == 'timeout' for r in rows) / n:.2f} "
              f"mean_steps={np.mean([r['steps'] for r in rows]):.0f}", flush=True)
    c.stop()


if __name__ == "__main__":
    main()
