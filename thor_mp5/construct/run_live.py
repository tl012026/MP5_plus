"""Build a task and run its episodes in that same scene.

Headless mode is the package's own switch: set THOR_PLATFORM=CloudRendering.
"""

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

TURN_DEG = 30
MOVE_M = 0.33
START_M = 2.0
FACE_DEG = 15.0


def angle_delta(target, current):
    return (float(target) - float(current) + 180.0) % 360.0 - 180.0


def bearing_deg(origin, point):
    return math.degrees(math.atan2(float(point["x"]) - float(origin["x"]), float(point["z"]) - float(origin["z"])))


def horiz(a, b):
    return math.hypot(float(a["x"]) - float(b["x"]), float(a["z"]) - float(b["z"]))


def mark_seen(origin, yaw, points, seen, fov):
    """Mark reachable points that fall inside a horizontal wedge of `fov` degrees."""
    half = float(fov) / 2.0
    updated = list(seen)
    for index, point in enumerate(points):
        if updated[index]:
            continue
        dx = float(point["x"]) - float(origin["x"])
        dz = float(point["z"]) - float(origin["z"])
        if dx * dx + dz * dz <= 1e-8:
            updated[index] = True
            continue
        if abs(angle_delta(bearing_deg(origin, point), yaw)) <= half:
            updated[index] = True
    return updated


def verification_order(roles, seed):
    order = list(roles)
    random.Random(int(seed)).shuffle(order)
    return order


def judge(variant, outcome, stopped_role):
    """pos succeeds only on a stop at the target. neg succeeds only if it never stops."""
    stopped = outcome == "stop"
    false_stop = bool(stopped and stopped_role != "target")
    if variant == "pos":
        success = bool(stopped and stopped_role == "target")
    elif variant == "neg":
        success = not stopped
    else:
        raise ValueError(variant)
    return success, false_stop


def verify(group, frame, task, role):
    if group == "gt":
        return role == "target"
    if group in ("fixed", "active"):
        raise NotImplementedError(group)
    raise ValueError(group)


def _plain_pose(position, yaw, horizon=0.0):
    return {
        "position": {"x": float(position["x"]), "y": float(position["y"]), "z": float(position["z"])},
        "rotation": {"x": 0.0, "y": float(yaw), "z": 0.0},
        "horizon": float(horizon),
        "standing": True,
    }


def _load_package():
    pkg = Path(__file__).resolve().parents[1] / "make_construct_pkg"
    sys.path.insert(0, str(pkg))
    saved = sys.argv[:]
    sys.argv = [sys.argv[0]]
    import make_construct as mc
    sys.argv = saved
    return mc


def _visible_roles(metadata, roles, enabled):
    by_id = {obj["objectId"]: obj for obj in metadata["objects"]}
    found = []
    for role, oid in roles.items():
        if role not in enabled:
            continue
        obj = by_id.get(oid)
        if obj and obj.get("visible"):
            found.append(role)
    return found


def _pick_start(sim, reachable, task, seed):
    view = task["view"]["position"]
    candidates = [point for point in reachable if horiz(point, view) >= START_M]
    random.Random(int(seed)).shuffle(candidates)
    role_ids = set(task["roles"].values())
    for point in candidates:
        for yaw in range(0, 360, TURN_DEG):
            event = sim.step(
                "Teleport",
                position=point,
                rotation={"x": 0, "y": yaw, "z": 0},
                horizon=0,
                standing=True,
            )
            if not event.metadata.get("lastActionSuccess", False):
                continue
            seen = False
            for obj in event.metadata["objects"]:
                if obj.get("objectId") in role_ids and obj.get("visible"):
                    seen = True
                    break
            if not seen:
                return _plain_pose(point, yaw)
    return None


def _corners(sim, position):
    event = sim.step("GetShortestPathToPoint", position=position)
    payload = event.metadata.get("actionReturn")
    if isinstance(payload, dict):
        return list(payload.get("corners") or [])
    if isinstance(payload, list):
        return payload
    return []


class _Walker:
    def __init__(self, sim, reachable, task, enabled, fov, max_steps):
        self.sim = sim
        self.reachable = list(reachable)
        self.task = task
        self.enabled = set(enabled)
        self.fov = fov
        self.max_steps = int(max_steps)
        self.steps = 0
        self.seen = [False] * len(self.reachable)
        self.approaching = False

    def _agent(self):
        agent = self.sim.c.last_event.metadata["agent"]
        return agent["position"], float(agent["rotation"]["y"])

    def _look(self):
        position, yaw = self._agent()
        self.seen = mark_seen(position, yaw, self.reachable, self.seen, self.fov)
        return _visible_roles(self.sim.c.last_event.metadata, self.task["roles"], self.enabled)

    def act(self, action, **kwargs):
        if self.steps >= self.max_steps:
            return "timeout"
        self.sim.step(action, **kwargs)
        self.steps += 1
        visible = self._look()
        if not self.approaching and visible:
            return "seen"
        if self.steps >= self.max_steps:
            return "timeout"
        return "ok"

    def _nearest_unseen(self, origin):
        best = None
        best_d = None
        for point, flag in zip(self.reachable, self.seen):
            if flag:
                continue
            dist = horiz(origin, point)
            if dist < 0.15:
                continue
            if best_d is None or dist < best_d:
                best, best_d = point, dist
        return best

    def _face_and_walk(self, corner):
        for _ in range(12):
            position, yaw = self._agent()
            delta = angle_delta(bearing_deg(position, corner), yaw)
            if abs(delta) <= FACE_DEG:
                break
            status = self.act("RotateRight" if delta > 0 else "RotateLeft", degrees=TURN_DEG)
            if status != "ok":
                return status
        for _ in range(40):
            position, _yaw = self._agent()
            dist = horiz(position, corner)
            if dist <= 0.12:
                return "ok"
            before = (float(position["x"]), float(position["z"]))
            status = self.act("MoveAhead", moveMagnitude=min(MOVE_M, dist))
            if status != "ok":
                return status
            position, _yaw = self._agent()
            if math.hypot(float(position["x"]) - before[0], float(position["z"]) - before[1]) < 0.02:
                return "ok"
        return "ok"

    def _follow(self, goal):
        corners = _corners(self.sim, goal)
        for corner in corners[1:]:
            status = self._face_and_walk(corner)
            if status != "ok":
                return status
        return "ok"

    def _consume(self, goal):
        if not self.reachable:
            return
        index = min(range(len(self.reachable)), key=lambda i: horiz(self.reachable[i], goal))
        self.seen[index] = True

    def search(self):
        self._look()
        if self._visible_now():
            return "seen"
        for _ in range(12):
            status = self.act("RotateRight", degrees=TURN_DEG)
            if status != "ok":
                return status
        while self.steps < self.max_steps:
            position, _yaw = self._agent()
            goal = self._nearest_unseen(position)
            if goal is None:
                return "never_seen"
            status = self._follow(goal)
            if status != "ok":
                return status
            self._consume(goal)
        return "timeout"

    def _visible_now(self):
        return bool(_visible_roles(self.sim.c.last_event.metadata, self.task["roles"], self.enabled))

    def approach(self):
        self.approaching = True
        view = self.task["view"]
        status = self._follow(view["position"])
        if status == "timeout":
            return "timeout"
        if self.steps >= self.max_steps:
            return "timeout"
        self.sim.step("Teleport", **view)
        self.steps += 1
        self._look()
        return "view"


def _verify_at_view(sim, mc, task, order, group, frame_dir, stem):
    frame = sim.c.last_event.frame
    paths = []
    for index, role in enumerate(order):
        name = f"{stem}_{index}_{role}.jpg"
        path = frame_dir / name
        mc.draw_box(frame, task["boxes"][role], path)
        paths.append(f"frames/{name}")
        if verify(group, frame, task, role):
            return "stop", role, paths
    return "no_stop", None, paths


def run_episode(sim, mc, reachable, task, start, order, variant, group, frame_dir, max_steps):
    enabled = [role for role in order if not (variant == "neg" and role == "target")]
    sim.step("Teleport", **start)
    walker = _Walker(sim, reachable, task, enabled, mc.FOV, max_steps)
    status = walker.search()
    outcome = status
    stopped_role = None
    frames = []
    if status == "seen":
        arrived = walker.approach()
        if arrived == "view":
            stem = f"{task['id']}_{variant}_{group}"
            outcome, stopped_role, frames = _verify_at_view(sim, mc, task, enabled, group, frame_dir, stem)
        else:
            outcome = arrived
    success, false_stop = judge(variant, outcome, stopped_role)
    return {
        "id": task["id"],
        "level": task["level"],
        "kinds": task["kinds"],
        "variant": variant,
        "group": group,
        "outcome": outcome,
        "stopped_role": stopped_role,
        "success": success,
        "false_stop": false_stop,
        "steps": walker.steps,
        "n_verifications": len(frames),
        "frames": frames,
        "start_pose": start,
    }


def _write_jsonl(path, rows):
    with open(path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")


def _print_summary(records, levels, groups, fails):
    for level in levels:
        for variant in ("pos", "neg"):
            for group in groups:
                rows = [row for row in records if row["level"] == level and row["variant"] == variant and row["group"] == group]
                count = len(rows)
                if count == 0:
                    success = false_stop = mean_steps = 0.0
                else:
                    success = sum(bool(row["success"]) for row in rows) / count
                    false_stop = sum(bool(row["false_stop"]) for row in rows) / count
                    mean_steps = sum(row["steps"] for row in rows) / count
                print(
                    f"level={level} variant={variant} group={group} n={count} "
                    f"success={success:.4f} false_stop={false_stop:.4f} mean_steps={mean_steps:.2f}",
                    flush=True,
                )
    print("failures:", dict(fails), flush=True)


def run(args):
    mc = _load_package()
    mc.PER_LEVEL = int(args.per_level)
    mc.OUT = Path(args.out)
    mc.rng = random.Random(int(args.seed))
    levels = [int(level) for level in args.levels]
    bad = [level for level in levels if level not in (1, 2, 3)]
    if bad:
        raise SystemExit(f"levels out of scope: {bad}")
    out = mc.OUT
    (out / "images").mkdir(parents=True, exist_ok=True)
    frame_dir = out / "frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    sim = mc.Sim()
    questions, tasks, episodes, fails = [], [], [], Counter()
    try:
        for level in levels:
            made, attempts = 0, 0
            combos = mc.COMBOS[level]
            quota = {i: mc.PER_LEVEL // len(combos) + (i < mc.PER_LEVEL % len(combos)) for i in range(len(combos))}
            got = Counter()
            while made < mc.PER_LEVEL and attempts < mc.PER_LEVEL * 15:
                attempts += 1
                scene = mc.rng.choice(mc.KITCHENS)
                choice = min((i for i in quota if got[i] < quota[i]), key=lambda i: got[i] / quota[i])
                try:
                    task, why = mc.build(sim, scene, level, combos[choice])
                    if task is None:
                        key = why.split("_")[0] + "_" + why.split("_")[1] if "_" in why else why
                        fails[(level, "+".join(combos[choice]), key)] += 1
                        continue
                    base = mc.find_view(sim, task)
                    if base is None:
                        fails[(level, "+".join(combos[choice]), "no_view")] += 1
                        continue
                    tid = f"L{level}_{made:03d}_{scene}"
                    mc.make_questions(sim, task, base, tid, questions)
                    task.pop("_lights_violated_img", None)
                    task["id"] = tid
                    reachable = sim.step("GetReachablePositions").metadata.get("actionReturn") or []
                    start = _pick_start(sim, reachable, task, args.seed)
                    if start is None:
                        fails[(level, "+".join(combos[choice]), "no_start")] += 1
                        continue
                    order = verification_order(list(task["roles"]), args.seed)
                    for variant in ("pos", "neg"):
                        for group in args.groups:
                            if variant == "neg":
                                sim.step("DisableObject", objectId=task["roles"]["target"])
                            try:
                                record = run_episode(
                                    sim, mc, reachable, task, start, order, variant, group, frame_dir, args.max_steps,
                                )
                            finally:
                                if variant == "neg":
                                    sim.step("EnableObject", objectId=task["roles"]["target"])
                            episodes.append(record)
                            print(
                                f"EP {tid} {variant} {group} {record['outcome']} steps={record['steps']}",
                                flush=True,
                            )
                    tasks.append(task)
                    made += 1
                    got[choice] += 1
                    print(
                        f"L{level} {made}/{mc.PER_LEVEL} ({attempts} attempts) {scene} {task['type']} {task['kinds']}",
                        flush=True,
                    )
                    _write_jsonl(out / "questions.jsonl", questions)
                    _write_jsonl(out / "tasks.jsonl", tasks)
                    _write_jsonl(out / "episodes.jsonl", episodes)
                except Exception as exc:
                    fails[(level, "exception")] += 1
                    print("exception", scene, repr(exc)[:150], flush=True)
                    sim.restart(scene)
    finally:
        sim.c.stop()
    _print_summary(episodes, levels, list(args.groups), fails)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build tasks and run their episodes in the same scene.")
    parser.add_argument("--per-level", type=int, required=True)
    parser.add_argument("--levels", type=int, nargs="+", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--groups", nargs="+", required=True)
    parser.add_argument("--max-steps", type=int, default=250)
    return parser.parse_args(argv)


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
