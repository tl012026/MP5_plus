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

SEE_RANGE = 1.5      # a reachable point counts as "seen" when inside the FOV and within this range
STEP_M = 0.33        # forward step length in metres
SCAN_DEG = 60        # rotation step for the 360 degree scan
FOV = 60.0           # package camera; run() assigns mc.FOV
START_M = 2.0
TRIGGER_PX = 100     # an enabled role triggers approach when its instance mask covers this many pixels


def horiz(a, b):
    return math.hypot(float(a["x"]) - float(b["x"]), float(a["z"]) - float(b["z"]))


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


def _mask_pixels(mask):
    if mask is None:
        return 0
    if hasattr(mask, "sum"):
        return int(mask.sum())
    return int(sum(mask))


def _visible_roles(event, roles, enabled):
    masks = getattr(event, "instance_masks", None) or {}
    found = []
    for role, oid in roles.items():
        if role not in enabled:
            continue
        if _mask_pixels(masks.get(oid)) >= TRIGGER_PX:
            found.append(role)
    return found


def _pick_start(sim, reachable, task, seed):
    view = task["view"]["position"]
    candidates = [point for point in reachable if horiz(point, view) >= START_M]
    random.Random(int(seed)).shuffle(candidates)
    roles = list(task["roles"])
    for point in candidates:
        for yaw in range(0, 360, SCAN_DEG):
            event = sim.step(
                "Teleport",
                position=point,
                rotation={"x": 0, "y": yaw, "z": 0},
                horizon=0,
                standing=True,
            )
            if not event.metadata.get("lastActionSuccess", False):
                continue
            if _visible_roles(event, task["roles"], roles):
                continue
            return _plain_pose(point, yaw)
    return None


def _f2_question(mc, task):
    """Same text make_questions builds for q2, including the condition list."""
    tw = mc.words(task["type"])
    obj, _ctx = mc.cond_phrases(task["kinds"], task["req"], task["anchor"])
    clist = [f"it {p}" for p in obj.replace(", and ", ", ").replace(" and ", ", ").split(", ")]
    if "lights" in task["kinds"]:
        clist.append(f"the room lights are {task['req']['lights']}")
    return (
        f"Look at the {tw} in the red box. Does it satisfy ALL of these conditions: "
        + "; ".join(clist)
        + "? Answer with yes or no."
    )


def _save_frames(mc, task, order, frame, frame_dir, variant):
    frames = {}
    for role in order:
        name = f"{task['id']}_{variant}_{role}.jpg"
        mc.draw_box(frame, task["boxes"][role], frame_dir / name)
        frames[role] = f"frames/{name}"
    return frames


def episode_diagnostics(max_role_px, min_role_dist, n_goals, seen, reach):
    return {
        "max_role_px": max_role_px,
        "min_role_dist": min_role_dist,
        "n_goals": n_goals,
        "seen_frac": (len(seen) / len(reach)) if reach else 0.0,
    }


def _gt_at_view(group, frame, task, order):
    checked = 0
    for role in order:
        checked += 1
        if verify(group, frame, task, role):
            return "stop", role, checked
    return "no_stop", None, checked


def run_episode(sim, mc, reachable, task, start, order, variant, group, frame_dir, max_steps):
    global FOV
    FOV = mc.FOV
    c = sim.c
    reach = reachable
    enabled = [role for role in order if not (variant == "neg" and role == "target")]
    ev = c.step(action="Teleport", **start)
    seen: set = set()
    steps = 0
    stop_reason = None
    approaching = False
    max_role_px = 0
    min_role_dist = None
    n_goals = 0

    def observe(event):
        nonlocal max_role_px, min_role_dist
        masks = getattr(event, "instance_masks", None) or {}
        positions = {obj["objectId"]: obj.get("position") for obj in event.metadata.get("objects", [])}
        ax, az, _yaw = agent_pose(event)
        for role in enabled:
            oid = task["roles"][role]
            max_role_px = max(max_role_px, _mask_pixels(masks.get(oid)))
            pos = positions.get(oid)
            if not pos:
                continue
            dist = horiz({"x": ax, "z": az}, pos)
            if min_role_dist is None or dist < min_role_dist:
                min_role_dist = dist

    def role_visible(event):
        return bool(_visible_roles(event, task["roles"], enabled))

    def check(event):
        nonlocal steps, stop_reason
        observe(event)
        steps += 1
        if not approaching and role_visible(event):
            stop_reason = "seen"
            return True
        if steps >= max_steps:
            stop_reason = "timeout"
            return True
        return False

    def step(action, **kw):
        nonlocal ev
        ev = c.step(action=action, **kw)
        mark_seen(seen, reach, ev)
        return check(ev)

    def scan():
        for _ in range(360 // SCAN_DEG):
            if step("RotateRight", degrees=SCAN_DEG):
                return True
        return False

    def walk_corners(corners):
        nonlocal ev
        for cp in corners[1:]:
            ev = turn_to(c, ev, cp["x"], cp["z"])
            mark_seen(seen, reach, ev)
            if check(ev):
                return True
            x, z, _ = agent_pose(ev)
            d = math.hypot(cp["x"] - x, cp["z"] - z)
            while d > 0.05:
                if step("MoveAhead", moveMagnitude=min(STEP_M, d)):
                    return True
                if not ev.metadata["lastActionSuccess"]:
                    break
                x, z, _ = agent_pose(ev)
                d = math.hypot(cp["x"] - x, cp["z"] - z)
        return False

    mark_seen(seen, reach, ev)
    done = check(ev) or scan()
    if not done:
        while True:
            frontier = [i for i in range(len(reach)) if i not in seen]
            if not frontier:
                stop_reason = "never_seen"
                break
            x, z, _ = agent_pose(ev)
            goal = min(frontier, key=lambda i: math.hypot(reach[i]["x"] - x, reach[i]["z"] - z))
            n_goals += 1
            corners = shortest_corners(c, ev, reach[goal])
            if not corners:
                seen.add(goal)
                continue
            if walk_corners(corners):
                break
            seen.add(goal)
            if scan():
                break

    def approach_view():
        """Walk the ported corner steps to the saved view. The first failure stops the walk."""
        nonlocal ev
        view = task["view"]["position"]
        corners = shortest_corners(c, ev, view)
        if not corners:
            return "empty_corners"
        x, z, _yaw = agent_pose(ev)
        baseline = math.hypot(view["x"] - x, view["z"] - z)
        stall = 0
        for cp in corners[1:]:
            ev = turn_to(c, ev, cp["x"], cp["z"])
            mark_seen(seen, reach, ev)
            if check(ev):
                return "timeout"
            x, z, _yaw = agent_pose(ev)
            d = math.hypot(cp["x"] - x, cp["z"] - z)
            while d > 0.05:
                step("MoveAhead", moveMagnitude=min(STEP_M, d))
                if not ev.metadata.get("lastActionSuccess", False):
                    return "move_failed"
                if stop_reason == "timeout":
                    return "timeout"
                x, z, _yaw = agent_pose(ev)
                d = math.hypot(cp["x"] - x, cp["z"] - z)
                now = math.hypot(view["x"] - x, view["z"] - z)
                stall += 1
                if baseline - now > 0.05:
                    baseline = now
                    stall = 0
                elif stall >= 10:
                    return "no_progress"
        return None

    def arrive(event):
        nonlocal ev, steps, steps_to_view, outcome, stopped_role, n_verifications, frames
        ev = event
        mark_seen(seen, reach, ev)
        observe(ev)
        steps_to_view = steps
        frames = _save_frames(mc, task, enabled, ev.frame, frame_dir, variant)
        outcome, stopped_role, n_verifications = _gt_at_view(group, ev.frame, task, enabled)

    question = _f2_question(mc, task)
    truth = {role: role == "target" for role in enabled}
    outcome = stop_reason
    stopped_role = None
    frames = {}
    steps_to_view = None
    n_verifications = 0
    approach_teleport = False
    approach_fail_reason = None
    if stop_reason == "seen":
        approaching = True
        fail = approach_view()
        if fail in ("move_failed", "empty_corners", "no_progress"):
            x, z, _yaw = agent_pose(ev)
            view = task["view"]["position"]
            remaining = math.hypot(view["x"] - x, view["z"] - z)
            steps += math.ceil(remaining / STEP_M)
            approach_teleport = True
            approach_fail_reason = fail
            arrive(c.step(action="Teleport", **task["view"]))
        elif fail == "timeout" or stop_reason == "timeout" or steps >= max_steps:
            outcome = "timeout"
        else:
            ev = c.step(action="Teleport", **task["view"])
            steps += 1
            arrive(ev)
    success, false_stop = judge(variant, outcome, stopped_role)
    return {
        "id": task["id"],
        "level": task["level"],
        "kinds": task["kinds"],
        "req": task["req"],
        "anchor": task["anchor"],
        "type": task["type"],
        "variant": variant,
        "group": group,
        "outcome": outcome,
        "stopped_role": stopped_role,
        "success": success,
        "false_stop": false_stop,
        "steps": steps,
        "steps_to_view": steps_to_view,
        "order": list(enabled),
        "n_verifications": n_verifications,
        "frames": frames,
        "question": question,
        "truth": truth,
        "start_pose": start,
        "approach_teleport": approach_teleport,
        "approach_fail_reason": approach_fail_reason,
        **episode_diagnostics(max_role_px, min_role_dist, n_goals, seen, reach),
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
    for level in levels:
        count = sum(1 for row in records if row["level"] == level and row.get("approach_teleport"))
        print(f"level={level} approach_teleport={count}", flush=True)


def run(args):
    global FOV
    mc = _load_package()
    FOV = mc.FOV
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
    parser.add_argument("--max-steps", type=int, default=600)
    return parser.parse_args(argv)


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
