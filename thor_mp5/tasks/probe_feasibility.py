"""Probe which containment and spatial options a scene can actually host.

Does not run unless invoked. A full run needs a GPU and AI2-THOR; --help does not.

    python probe_feasibility.py --room kitchen --out feasibility.json

Scenes already present in the output file are skipped, so a stopped run can resume.
A hung simulator call is recorded for that sub-test, the controller is restarted,
and the probe continues with the next sub-test.
"""

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

from load_task import (
    STEP_ACTIONS,
    horizontal_distance,
    load_vocab,
    make_controller,
    object_poses,
    reachable_positions,
    search_pose,
    visible_enough,
)

CONTAINERS = ("Bowl", "Pot", "SinkBasin")
ROOMS = ("kitchen", "living", "bedroom", "bathroom")


def scene_ids(vocab, chosen, room):
    if room and chosen is not None:
        raise SystemExit("--room cannot be combined with --scenes")
    if room:
        if room not in vocab["rooms"]:
            raise SystemExit(f"unknown room {room}")
        return list(vocab["rooms"][room]["scene_ids"])
    if chosen:
        return list(chosen)
    ids = []
    for name in ROOMS:
        ids.extend(vocab["rooms"][name]["scene_ids"])
    return ids


def _by_type(objects):
    grouped = defaultdict(list)
    for obj in objects:
        grouped[obj.get("objectType")].append(obj)
    return grouped


def _error(event):
    return (event.metadata.get("errorMessage") or "action failed")[:200]


def _ok(event):
    return bool(event.metadata.get("lastActionSuccess", False))


def _failure(exc):
    return {"ok": False, "error": str(exc)[:200]}


def _is_failure(value):
    return isinstance(value, dict) and value.get("ok") is False and "error" in value


class Session:
    """One controller, replaced after a timeout or a runtime error."""

    def __init__(self, platform, width, height, scene):
        self.platform = platform
        self.width = int(width)
        self.height = int(height)
        self.restarts = 0
        self.controller = self._open(scene)

    def _open(self, scene):
        return make_controller(
            scene=scene,
            platform=self.platform,
            width=self.width,
            height=self.height,
            server_timeout=30,
        )

    def stop(self):
        try:
            self.controller.stop()
        except Exception:
            pass

    def restart(self, scene):
        self.restarts += 1
        self.stop()
        self.controller = self._open(scene)
        try:
            self.controller.reset(scene=scene)
        except (TimeoutError, RuntimeError):
            self.restarts += 1
            self.stop()
            self.controller = self._open(scene)

    def guard(self, scene, fn):
        try:
            return fn(self.controller)
        except ValueError as exc:
            return _failure(exc)
        except (TimeoutError, RuntimeError) as exc:
            self.restart(scene)
            return _failure(exc)


def _sees(controller, rng, positions, anchor, object_ids, min_px):
    def accept(event):
        return all(visible_enough(event, object_id, min_px) for object_id in object_ids)

    return search_pose(controller, rng, positions, accept, max_distance=1.0, anchor=anchor) is not None


def _open_scene(controller, scene):
    controller.reset(scene=scene)
    poses = object_poses(controller.last_event)
    present = _by_type(controller.last_event.metadata["objects"])
    return poses, present


def _call_action(controller, name):
    event = controller.step(action=name)
    message = "" if _ok(event) else _error(event)
    if "Invalid action" in message:
        return {"ok": False, "error": message}
    return {"ok": True, "error": ""}


def probe_actions(session, scene, names):
    """Call each script action once. A missing action is recorded, not raised."""
    found = {}
    for name in names:
        result = session.guard(scene, lambda controller, name=name: _call_action(controller, name))
        if not isinstance(result, dict):
            result = {"ok": False, "error": "unexpected result"}
        found[name] = result
    return found


def _actions_field(actions):
    missing = [
        name for name, result in actions.items()
        if isinstance(result, dict) and not result.get("ok") and "Invalid action" in str(result.get("error") or "")
    ]
    if not missing:
        return "ok"
    return ",".join(f"{name}:invalid" for name in missing)


def _restore_poses(controller, poses):
    event = controller.step(action="SetObjectPoses", objectPoses=poses, placeStationary=True)
    if not _ok(event):
        raise RuntimeError(_error(event))


def _reason_key(value):
    if isinstance(value, str):
        if value.startswith("pickup_failed"):
            return "pickup_failed"
        if value.startswith("put_failed"):
            return "put_failed"
        return value
    if _is_failure(value):
        return "timeout"
    return None


def _attempt_pair(controller, type_name, container_type, vocab, rng):
    min_px = int(vocab.get("min_bbox_px", 16))
    objects = controller.last_event.metadata["objects"]
    obj = next((item for item in objects if item.get("objectType") == type_name), None)
    container = next(
        (
            item for item in objects
            if item.get("objectType") == container_type and item.get("objectId") != (obj or {}).get("objectId")
        ),
        None,
    )
    if obj is None or container is None:
        return False
    event = controller.step(action="PickupObject", objectId=obj["objectId"], forceAction=True)
    if not _ok(event):
        return f"pickup_failed: {_error(event)}"
    event = controller.step(action="PutObject", objectId=container["objectId"], forceAction=True)
    if not _ok(event):
        return f"put_failed: {_error(event)}"
    moved = next(
        (item for item in controller.last_event.metadata["objects"] if item.get("objectId") == obj["objectId"]),
        None,
    )
    if not (moved and container["objectId"] in (moved.get("parentReceptacles") or [])):
        return "not_in_parent"
    positions = reachable_positions(controller)
    if not _sees(controller, rng, positions, moved["position"], [moved["objectId"]], min_px):
        return "not_visible"
    return True


def _containment_pair(controller, poses, type_name, container_type, vocab, rng):
    try:
        return _attempt_pair(controller, type_name, container_type, vocab, rng)
    finally:
        _restore_poses(controller, poses)


def probe_containment(session, scene, vocab, rng):
    opened = session.guard(scene, lambda controller: _open_scene(controller, scene))
    if _is_failure(opened):
        return {"_error": opened}
    poses, present = opened
    pickupable = [name for name in vocab.get("pickupable") or [] if name in present]
    containers = [name for name in CONTAINERS if name in present]
    table = {name: {} for name in pickupable}
    for type_name in pickupable:
        for container_type in containers:
            table[type_name][container_type] = session.guard(
                scene,
                lambda controller, type_name=type_name, container_type=container_type: _containment_pair(
                    controller, poses, type_name, container_type, vocab, rng
                ),
            )
    return table


def probe_spatial(controller, scene, vocab, rng):
    min_px = int(vocab.get("min_bbox_px", 16))
    near = float(vocab.get("near_threshold_m", 0.6))
    controller.reset(scene=scene)
    objects = list(controller.last_event.metadata["objects"])
    positions = reachable_positions(controller)
    found = defaultdict(set)
    for left in objects:
        for right in objects:
            if left.get("objectType") == right.get("objectType"):
                continue
            if horizontal_distance(left["position"], right["position"]) > near:
                continue
            if _sees(controller, rng, positions, left["position"], [left["objectId"], right["objectId"]], min_px):
                found[left["objectType"]].add(right["objectType"])
    return {type_name: sorted(refs) for type_name, refs in found.items()}


def probe_scene(session, scene, vocab, rng):
    session.restarts = 0
    started = time.monotonic()
    actions = probe_actions(session, scene, STEP_ACTIONS)
    containment = probe_containment(session, scene, vocab, rng)
    spatial = session.guard(scene, lambda controller: probe_spatial(controller, scene, vocab, rng))
    if _is_failure(spatial):
        spatial = {"_error": spatial}
    return {
        "actions": actions,
        "containment": containment,
        "spatial": spatial,
        "elapsed": time.monotonic() - started,
        "restarts": session.restarts,
    }


def _empty():
    return {"containment": {}, "spatial": {}, "actions": {}, "scenes_done": []}


def _load(path):
    if not path.is_file():
        return _empty()
    with path.open() as handle:
        data = json.load(handle)
    for key, value in _empty().items():
        data.setdefault(key, list(value) if isinstance(value, list) else dict(value))
    return data


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data))
    temporary.replace(path)


def _contain_counts(table):
    ok = 0
    tried = 0
    for containers in (table or {}).values():
        if not isinstance(containers, dict):
            continue
        for value in containers.values():
            tried += 1
            if value is True:
                ok += 1
    return ok, tried


def _spatial_count(spatial):
    total = 0
    for refs in (spatial or {}).values():
        if isinstance(refs, list):
            total += len(refs)
    return total


def _fail_reasons(table):
    counts = Counter()
    for containers in (table or {}).values():
        if not isinstance(containers, dict):
            continue
        for value in containers.values():
            key = _reason_key(value)
            if key:
                counts[key] += 1
    if not counts:
        return "none"
    return ",".join(f"{name}:{count}" for name, count in counts.most_common(3))


def _scene_line(scene, probed):
    ok, tried = _contain_counts(probed["containment"])
    return (
        f"SCENE {scene} secs={probed['elapsed']:.1f} contain_ok={ok}/{tried} "
        f"spatial={_spatial_count(probed['spatial'])} restarts={probed['restarts']} "
        f"fail_reasons={_fail_reasons(probed['containment'])} "
        f"actions={_actions_field(probed['actions'])}"
    )


def _summary(data):
    counts = defaultdict(int)
    for _scene, types in (data.get("containment") or {}).items():
        for type_name, containers in (types or {}).items():
            if not isinstance(containers, dict):
                continue
            for container, ok in containers.items():
                if ok is True:
                    counts[(type_name, container)] += 1
    spatial_pairs = 0
    for _scene, types in (data.get("spatial") or {}).items():
        spatial_pairs += _spatial_count(types)
    print("feasible containment pairs (type, container, scenes):")
    if not counts:
        print("  none")
    for (type_name, container), count in sorted(counts.items()):
        print(f"  {type_name} {container} {count}")
    print(f"spatial pairs: {spatial_pairs}")


def run(args):
    vocab = load_vocab(args.vocab)
    path = Path(args.out)
    data = _load(path)
    scenes = scene_ids(vocab, args.scenes, args.room)
    session = Session(args.platform, args.width, args.height, scenes[0] if scenes else "FloorPlan1")
    rng = random.Random(args.seed)
    try:
        for scene in scenes:
            if scene in data["scenes_done"]:
                print(f"skip {scene}", flush=True)
                continue
            probed = probe_scene(session, scene, vocab, rng)
            data["actions"][scene] = probed["actions"]
            data["containment"][scene] = probed["containment"]
            data["spatial"][scene] = probed["spatial"]
            data["scenes_done"].append(scene)
            print(_scene_line(scene, probed), flush=True)
            _save(path, data)
    finally:
        session.stop()
    _summary(data)


def parse_args():
    parser = argparse.ArgumentParser(description="Probe feasible containment and spatial options.")
    parser.add_argument("--scenes", nargs="*", default=None, help="Scene names. Default: every iTHOR scene in the vocab.")
    parser.add_argument("--room", choices=ROOMS, default=None, help="Probe one room. Cannot be combined with --scenes.")
    parser.add_argument("--out", default="feasibility.json")
    parser.add_argument("--vocab", default=str(Path(__file__).with_name("vocab.yaml")))
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--platform", default=None, help="AI2-THOR platform. Default: CloudRendering.")
    return parser.parse_args()


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
