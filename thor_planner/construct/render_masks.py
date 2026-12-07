"""Replay the recorded tasks and save one instance-mask row per step.

The episode file does not store object poses. This replays the generator that
recorded the episodes, then teleports to each stored agent pose. A task whose
visible roles do not match the recording is skipped and no mask file is kept.
"""

import argparse
import json
from pathlib import Path


IN_VIEW_PX = 100


def px_close(rendered, recorded):
    """True when the pixel counts are within 5 percent or 50 pixels."""
    recorded = float(recorded or 0)
    rendered = float(rendered or 0)
    return abs(rendered - recorded) <= max(0.05 * recorded, 50.0)


def dist_close(rendered, recorded):
    """True when both distances exist and differ by at most 0.02 m."""
    if rendered is None or recorded is None:
        return False
    return abs(float(rendered) - float(recorded)) <= 0.02 + 1e-6


def step_mismatch(rendered_roles, recorded_roles):
    """None when every recorded role with px >= 100 matches. Otherwise a reason."""
    for role, recorded in (recorded_roles or {}).items():
        if (recorded.get("px") or 0) < IN_VIEW_PX:
            continue
        rendered = (rendered_roles or {}).get(role)
        if rendered is None:
            return role + " missing"
        if not px_close(rendered.get("px"), recorded.get("px")):
            return (
                role + " px " + str(recorded.get("px"))
                + " rendered " + str(rendered.get("px"))
            )
        if not dist_close(rendered.get("dist"), recorded.get("dist")):
            return (
                role + " distance " + str(recorded.get("dist"))
                + " rendered " + str(rendered.get("dist"))
            )
    return None


def mask_box(mask, width, height):
    """Pixel count, 0-1000 box, and whether the mask touches the image edge."""
    import numpy as np
    array = np.asarray(mask)
    if array.size == 0 or int(array.sum()) == 0:
        return 0, None, False
    rows, cols = np.nonzero(array)
    top, bottom = int(rows.min()), int(rows.max())
    left, right = int(cols.min()), int(cols.max())
    box = [
        left / float(width) * 1000.0,
        top / float(height) * 1000.0,
        (right + 1) / float(width) * 1000.0,
        (bottom + 1) / float(height) * 1000.0,
    ]
    edge = left == 0 or top == 0 or right == width - 1 or bottom == height - 1
    return int(array.sum()), box, edge


def load_episodes(paths):
    found = {}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            found[row["id"]] = row
    return found


def _visible_roles(event, roles, mask_pixels):
    masks = getattr(event, "instance_masks", None) or {}
    by_id = {obj["objectId"]: obj for obj in event.metadata.get("objects", [])}
    rendered = {}
    for role, oid in (roles or {}).items():
        obj = by_id.get(oid) or {}
        dist = obj.get("distance")
        rendered[role] = {
            "px": mask_pixels(masks.get(oid)),
            "dist": None if dist is None else float(dist),
        }
    return rendered


def _step_row(episode, step, event, mask_pixels):
    frame = event.frame
    height, width = frame.shape[0], frame.shape[1]
    masks = getattr(event, "instance_masks", None) or {}
    roles = {oid: role for role, oid in (episode.get("roles") or {}).items()}
    wanted = episode.get("type")
    instances = []
    for obj in event.metadata.get("objects", []):
        if obj.get("objectType") != wanted:
            continue
        mask = masks.get(obj["objectId"])
        if mask is None:
            continue
        pixels, box, edge = mask_box(mask, width, height)
        if pixels <= 0 or box is None:
            continue
        dist = obj.get("distance")
        instances.append({
            "role": roles.get(obj["objectId"], "other"),
            "object_id": obj["objectId"],
            "px": pixels,
            "bbox_2d": box,
            "edge": edge,
            "dist": None if dist is None else float(dist),
        })
    instances.sort(key=lambda item: (item["role"] != "target", item["role"], item["object_id"]))
    target = next((item for item in instances if item["role"] == "target"), None)
    return {
        "id": episode["id"],
        "step": step.get("step"),
        "type": wanted,
        "n_same_type": len(instances),
        "target_px": None if target is None else target["px"],
        "target_dist": None if target is None else target["dist"],
        "target_edge": None if target is None else target["edge"],
        "instances": instances,
        "check_roles": _visible_roles(event, episode.get("roles"), mask_pixels),
    }


def render_episode(sim, episode, mask_pixels):
    """Teleport every stored pose. Return (rows, reason). reason is set when the task fails."""
    start = episode.get("start_pose") or {}
    horizon = float(start.get("horizon", 30))
    standing = bool(start.get("standing", True))
    rows = []
    for step in episode.get("steps") or []:
        event = sim.step(
            "Teleport",
            position=step["agent_pos"],
            rotation={"x": 0.0, "y": float(step["agent_yaw"]), "z": 0.0},
            horizon=horizon,
            standing=standing,
        )
        if not event.metadata.get("lastActionSuccess", False):
            return [], "step " + str(step.get("step")) + " teleport failed"
        row = _step_row(episode, step, event, mask_pixels)
        reason = step_mismatch(row.pop("check_roles"), step.get("roles"))
        if reason:
            return [], "step " + str(step.get("step")) + " " + reason
        rows.append(row)
    return rows, None


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row) + "\n" for row in rows)
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text(text)
    temporary.replace(path)


def replay(sim, episodes, rooms, levels, per_room_level, attempt_mult, seed, out_dir, bg, live):
    """Rebuild each accepted task with the recording's random stream."""
    import random
    rng = random.Random(int(seed))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    skipped = []
    written = []
    cap = int(per_room_level) * int(attempt_mult)
    for room in rooms:
        for level in levels:
            made = attempts = 0
            while made < int(per_room_level) and attempts < cap:
                attempts += 1
                scene = rng.choice(bg.SCENES[room])
                try:
                    task, why = bg.build(sim, room, scene, int(level), rng)
                    if task is None:
                        print(room, level, attempts, "build", why, flush=True)
                        continue
                    if bg.find_view(sim, task, rng) is None:
                        print(room, level, attempts, "no_view", flush=True)
                        continue
                    reachable = sim.step("GetReachablePositions").metadata.get("actionReturn") or []
                    start = live.pick_start(sim, reachable, task, rng)
                    if start is None:
                        print(room, level, attempts, "no_start", flush=True)
                        continue
                    made += 1
                    episode_id = "L" + str(int(level)) + "_" + format(attempts, "03d") + "_" + scene
                    episode = episodes.get(episode_id)
                    if episode is None:
                        print(episode_id, "not in the episode file", flush=True)
                        continue
                    dest = out_dir / (episode_id + ".jsonl")
                    if task.get("roles") != episode.get("roles"):
                        reason = "rebuilt role ids do not match the recording"
                        dest.unlink(missing_ok=True)
                        skipped.append({"id": episode_id, "reason": reason})
                        print(episode_id, reason, flush=True)
                        continue
                    rows, reason = render_episode(sim, episode, live.mask_pixels)
                    if reason:
                        dest.unlink(missing_ok=True)
                        skipped.append({"id": episode_id, "reason": reason})
                        print(episode_id, reason, flush=True)
                        continue
                    _write_jsonl(dest, rows)
                    written.append(episode_id)
                    print(episode_id, "steps", len(rows), flush=True)
                except Exception as exc:
                    print(room, level, attempts, "error", exc, flush=True)
                    try:
                        sim.restart(scene)
                    except Exception:
                        pass
    missed = [
        episode_id for episode_id in episodes
        if episode_id not in written and episode_id not in {row["id"] for row in skipped}
    ]
    for episode_id in missed:
        skipped.append({"id": episode_id, "reason": "replay did not rebuild this task"})
        print(episode_id, "replay did not rebuild this task", flush=True)
    skip_path = out_dir / "skipped.jsonl"
    with skip_path.open("a", encoding="utf-8") as handle:
        for row in skipped:
            handle.write(json.dumps(row) + "\n")
    print("wrote", len(written), "skipped", len(skipped), flush=True)
    return written, skipped


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--rooms", nargs="+", required=True)
    parser.add_argument("--levels", type=int, nargs="+", required=True)
    parser.add_argument("--per-room-level", type=int, required=True)
    parser.add_argument("--attempt-mult", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args(argv)
    import build_general as bg
    import run_live as live
    from run_batch_eval import close_sim, start_simulator
    episodes = load_episodes(args.episodes)
    sim = start_simulator(bg.load_package())
    try:
        replay(
            sim, episodes, args.rooms, args.levels, args.per_room_level,
            args.attempt_mult, args.seed, args.out_dir, bg, live,
        )
    finally:
        close_sim(sim)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
