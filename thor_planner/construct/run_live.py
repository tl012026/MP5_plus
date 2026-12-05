"""Record one exploration episode per accepted task. The verifier is not called here."""

import argparse
import json
import math
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import build_general as bg

SEE_RANGE = 0.75
GRID_STEP = 0.25
ARRIVE_M = 0.125
SCAN_DEG = 60
FOV = 60.0
START_M = 2.0
IN_VIEW_PX = 100
CLOSE_M = 1.5
HORIZON = 30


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


def mask_pixels(mask):
    if mask is None:
        return 0
    if hasattr(mask, "sum"):
        return int(mask.sum())
    return int(sum(mask))


def judge(roles, violates, stop_step):
    """Shared stop judgement. stop_step None means the episode never stopped."""
    if stop_step is None:
        return "no_stop", None
    violates = violates or {}

    def seen(role):
        info = (roles or {}).get(role) or {}
        dist = info.get("dist")
        return (info.get("px") or 0) >= IN_VIEW_PX, dist

    target_seen, target_dist = seen("target")
    if target_seen and target_dist is not None and target_dist <= CLOSE_M:
        return "success", None
    nearest = None
    for role in roles or {}:
        ok, dist = seen(role)
        if ok and dist is not None and (nearest is None or dist < nearest[0]):
            nearest = (dist, role)
    if nearest is None:
        return "stop_empty", None
    _dist, role = nearest
    if role == "target":
        return "stop_far", None
    return "false_stop", violates.get(role)


def gt_stop_step(steps):
    for item in steps:
        info = (item.get("roles") or {}).get("target") or {}
        dist = info.get("dist")
        if (info.get("px") or 0) >= IN_VIEW_PX and dist is not None and dist <= CLOSE_M:
            return item["step"]
    return None


def _pose(position, yaw):
    return {
        "position": {"x": float(position["x"]), "y": float(position["y"]), "z": float(position["z"])},
        "rotation": {"x": 0.0, "y": float(yaw), "z": 0.0},
        "horizon": HORIZON,
        "standing": True,
    }


def _role_visible(event, roles):
    masks = getattr(event, "instance_masks", None) or {}
    return any(mask_pixels(masks.get(oid)) >= IN_VIEW_PX for oid in roles.values())


def pick_start(sim, reachable, task, rng):
    target = sim.get(task["roles"]["target"])["position"]
    candidates = [point for point in reachable if horiz(point, target) >= START_M]
    rng.shuffle(candidates)
    for point in candidates:
        for yaw in range(0, 360, SCAN_DEG):
            event = sim.step(
                "Teleport",
                position=point,
                rotation={"x": 0, "y": yaw, "z": 0},
                horizon=HORIZON,
                standing=True,
            )
            if not event.metadata.get("lastActionSuccess", False):
                continue
            if _role_visible(event, task["roles"]):
                continue
            return _pose(point, yaw)
    return None


def _save_jpg(frame, path):
    from PIL import Image
    Image.fromarray(frame).save(path, quality=92)


def _snapshot(ev, task, number, rel):
    agent = ev.metadata["agent"]
    masks = getattr(ev, "instance_masks", None) or {}
    by_id = {obj["objectId"]: obj for obj in ev.metadata.get("objects", [])}
    roles = {}
    for role, oid in task["roles"].items():
        obj = by_id.get(oid) or {}
        dist = obj.get("distance")
        roles[role] = {"px": mask_pixels(masks.get(oid)), "dist": None if dist is None else float(dist)}
    return {
        "step": number,
        "frame": rel,
        "agent_pos": {axis: float(agent["position"][axis]) for axis in "xyz"},
        "agent_yaw": float(agent["rotation"]["y"]),
        "roles": roles,
    }


def explore(sim, task, reachable, start, frame_dir, max_steps):
    """Thor_min exploration. Record mode: stop only at the step budget or when the map is exhausted."""
    c = sim.c
    reach = reachable
    ev = c.step(action="Teleport", **start)
    seen = set()
    rows = []
    n_goals = 0
    no_progress_moves = 0
    frame_dir.mkdir(parents=True, exist_ok=True)

    def finish(reason):
        seen_frac = (len(seen) / len(reach)) if reach else 0.0
        return rows, reason, n_goals, seen_frac, no_progress_moves

    def record(event):
        number = len(rows) + 1
        rel = f"frames/{task['id']}/{number:04d}.jpg"
        _save_jpg(event.frame, frame_dir / f"{number:04d}.jpg")
        rows.append(_snapshot(event, task, number, rel))
        return number >= max_steps

    def step(action, **kw):
        nonlocal ev
        ev = c.step(action=action, **kw)
        mark_seen(seen, reach, ev)
        return record(ev)

    def scan():
        for _ in range(360 // SCAN_DEG):
            if step("RotateRight", degrees=SCAN_DEG):
                return True
        return False

    mark_seen(seen, reach, ev)
    if record(ev) or scan():
        return finish("max_steps")
    while True:
        frontier = [i for i in range(len(reach)) if i not in seen]
        if not frontier:
            return finish("explored")
        x, z, _yaw = agent_pose(ev)
        goal = min(frontier, key=lambda i: math.hypot(reach[i]["x"] - x, reach[i]["z"] - z))
        n_goals += 1
        corners = shortest_corners(c, ev, reach[goal])
        abandon = False
        for cp in corners[1:]:
            before = ev
            ev = turn_to(c, ev, cp["x"], cp["z"])
            if ev is not before:
                mark_seen(seen, reach, ev)
                if record(ev):
                    return finish("max_steps")
            x, z, _yaw = agent_pose(ev)
            distance = math.hypot(cp["x"] - x, cp["z"] - z)
            while distance >= ARRIVE_M:
                origin_x, origin_z = x, z
                hit_budget = step("MoveAhead", moveMagnitude=GRID_STEP)
                x, z, _yaw = agent_pose(ev)
                moved = math.hypot(x - origin_x, z - origin_z)
                if not ev.metadata["lastActionSuccess"]:
                    if hit_budget:
                        return finish("max_steps")
                    break
                if distance >= ARRIVE_M and moved < 0.05:
                    no_progress_moves += 1
                    if hit_budget:
                        return finish("max_steps")
                    abandon = True
                    break
                if hit_budget:
                    return finish("max_steps")
                distance = math.hypot(cp["x"] - x, cp["z"] - z)
            if abandon:
                break
        seen.add(goal)
        if scan():
            return finish("max_steps")


def _episode(task, start, steps, end_reason, gt, n_goals, seen_frac, no_progress_moves):
    return {
        "id": task["id"],
        "room": task["room"],
        "scene": task["scene"],
        "level": task["level"],
        "kinds": task["kinds"],
        "req": task["req"],
        "anchor": task["anchor"],
        "type": task["type"],
        "roles": task["roles"],
        "violates": task["violates"],
        "instruction": task["instruction"],
        "task_text": task["task_text"],
        "start_pose": start,
        "steps": steps,
        "end_reason": end_reason,
        "n_goals": n_goals,
        "seen_frac": seen_frac,
        "no_progress_moves": no_progress_moves,
        "gt": gt,
    }


def dropped_record(episode):
    """Same fields as a kept episode, without frame paths."""
    row = dict(episode)
    row["gt"] = None
    row["reason"] = "no_gt_stop"
    row["steps"] = [
        {key: value for key, value in step.items() if key != "frame"}
        for step in episode.get("steps") or []
    ]
    return row


def target_dist_stats(steps):
    in_view = []
    every = []
    n_view = 0
    for item in steps:
        info = ((item.get("roles") or {}).get("target") or {})
        dist = info.get("dist")
        if dist is not None:
            every.append(float(dist))
        if (info.get("px") or 0) >= IN_VIEW_PX:
            n_view += 1
            if dist is not None:
                in_view.append(float(dist))
    return n_view, (min(in_view) if in_view else None), (min(every) if every else None)


def _write_jsonl(path, rows):
    with open(path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _append_jsonl(path, row):
    with open(path, "a") as handle:
        handle.write(json.dumps(row) + "\n")


def run(args):
    global FOV
    mc = bg.load_package()
    FOV = mc.FOV
    rooms = list(args.rooms)
    levels = [int(level) for level in args.levels]
    unknown = [room for room in rooms if room not in bg.SCENES]
    if unknown:
        raise SystemExit(f"unknown rooms: {unknown}")
    bad = [level for level in levels if level not in (1, 2, 3)]
    if bad:
        raise SystemExit(f"levels out of scope: {bad}")
    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    rng = random.Random(int(args.seed))
    sim = mc.Sim()
    episodes = []
    try:
        for room in rooms:
            for level in levels:
                made = dropped = 0
                attempts = 0
                stops = []
                drop_notes = []
                fails = Counter()
                cap = attempt_cap(args.per_room_level, args.attempt_mult)
                while made < int(args.per_room_level) and attempts < cap:
                    attempts += 1
                    scene = rng.choice(bg.SCENES[room])
                    try:
                        task, why = bg.build(sim, room, scene, level, rng)
                        if task is None:
                            fails[why] += 1
                            continue
                        if bg.find_view(sim, task, rng) is None:
                            fails["no_view"] += 1
                            continue
                        reachable = sim.step("GetReachablePositions").metadata.get("actionReturn") or []
                        start = pick_start(sim, reachable, task, rng)
                        if start is None:
                            fails["no_start"] += 1
                            continue
                        task["id"] = f"L{level}_{attempts:03d}_{scene}"
                        frame_dir = out / "frames" / task["id"]
                        steps, end_reason, n_goals, seen_frac, no_progress_moves = explore(
                            sim, task, reachable, start, frame_dir, int(args.max_steps),
                        )
                        stop = gt_stop_step(steps)
                        if stop is None:
                            dropped += 1
                            episode = _episode(
                                task, start, steps, end_reason, None,
                                n_goals, seen_frac, no_progress_moves,
                            )
                            _append_jsonl(out / "dropped.jsonl", dropped_record(episode))
                            n_view, min_view, min_all = target_dist_stats(steps)
                            drop_notes.append((task["id"], end_reason, n_view, min_view, min_all))
                            shutil.rmtree(frame_dir, ignore_errors=True)
                            print(f"DROP {room} L{level} {task['id']} no_gt_stop", flush=True)
                            continue
                        outcome, _kind = judge(steps[stop - 1]["roles"], task["violates"], stop)
                        episode = _episode(
                            task, start, steps, end_reason,
                            {"stop_step": stop, "outcome": outcome},
                            n_goals, seen_frac, no_progress_moves,
                        )
                        episodes.append(episode)
                        made += 1
                        stops.append(stop)
                        _write_jsonl(out / "episodes.jsonl", episodes)
                        print(f"KEEP {room} L{level} {task['id']} stop={stop}", flush=True)
                    except Exception as exc:
                        fails["exception"] += 1
                        print("exception", room, scene, repr(exc)[:150], flush=True)
                        sim.restart(scene)
                mean = sum(stops) / len(stops) if stops else 0.0
                print(
                    f"room={room} level={level} kept={made} dropped={dropped} "
                    f"mean_stop={mean:.2f} failures={dict(fails)}",
                    flush=True,
                )
                for task_id, end_reason, n_view, min_view, min_all in drop_notes:
                    view_dist = "none" if min_view is None else f"{min_view:.3f}"
                    all_dist = "none" if min_all is None else f"{min_all:.3f}"
                    print(
                        f"room={room} level={level} id={task_id} end_reason={end_reason} "
                        f"target_px100={n_view} min_target_dist_px100={view_dist} "
                        f"min_target_dist={all_dist}",
                        flush=True,
                    )
                if made < int(args.per_room_level):
                    print(f"room={room} level={level} shortfall={int(args.per_room_level) - made}", flush=True)
    finally:
        sim.c.stop()


def attempt_cap(per_room_level, attempt_mult):
    return int(per_room_level) * int(attempt_mult)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Record exploration episodes for constructed tasks.")
    parser.add_argument("--rooms", nargs="+", required=True)
    parser.add_argument("--levels", type=int, nargs="+", required=True)
    parser.add_argument("--per-room-level", type=int, required=True)
    parser.add_argument("--attempt-mult", type=int, default=15)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-steps", type=int, default=1500)
    return parser.parse_args(argv)


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
