"""Probe which attribute, containment, and spatial options a scene can actually host.

Does not run unless invoked. A full run needs a GPU and AI2-THOR; --help does not.

    python probe_feasibility.py --out feasibility.json

Scenes already present in the output file are skipped, so a stopped run can resume.
A hung simulator call is recorded for that sub-test, the controller is restarted,
and the probe continues with the next sub-test.
"""

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

from load_task import (
    ACTION_PHYSICS,
    ACTION_PLACE,
    horizontal_distance,
    load_vocab,
    make_controller,
    reachable_positions,
    search_pose,
    visible_enough,
)

CONTAINERS = ("Bowl", "Pot", "SinkBasin")
ACTION_ORDER = (ACTION_PLACE, ACTION_PHYSICS)


def scene_ids(vocab, chosen):
    if chosen:
        return list(chosen)
    ids = []
    for room in ("kitchen", "living", "bedroom", "bathroom"):
        ids.extend(vocab["rooms"][room]["scene_ids"])
    return ids


def _materials(obj):
    return sorted(obj.get("salientMaterials") or [])


def _by_type(objects):
    grouped = defaultdict(list)
    for obj in objects:
        grouped[obj.get("objectType")].append(obj)
    return grouped


def _top_center(obj):
    box = obj.get("axisAlignedBoundingBox") or {}
    center = box.get("center") or obj.get("position") or {"x": 0.0, "y": 0.0, "z": 0.0}
    size = box.get("size") or {"y": 0.0}
    return {
        "x": float(center["x"]),
        "y": float(center["y"]) + float(size.get("y") or 0.0) / 2.0,
        "z": float(center["z"]),
    }


def _error(event):
    return event.metadata.get("errorMessage") or "action failed"


def _ok(event):
    return bool(event.metadata.get("lastActionSuccess", False))


def _failure(exc):
    return {"ok": False, "error": str(exc)[:200]}


def _is_failure(value):
    return isinstance(value, dict) and value.get("ok") is False and "error" in value


def _action_result(event):
    if _ok(event):
        return {"ok": True, "error": ""}
    return {"ok": False, "error": _error(event)[:200]}


def _small_pickupable(objects):
    candidates = [obj for obj in objects if obj.get("pickupable")]
    if not candidates:
        return None

    def volume(obj):
        size = (obj.get("axisAlignedBoundingBox") or {}).get("size") or {}
        dims = [float(size.get(axis) or 0.0) for axis in ("x", "y", "z")]
        if not any(dims):
            return 1.0
        return dims[0] * dims[1] * dims[2]

    return min(candidates, key=volume)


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
        except (TimeoutError, RuntimeError) as exc:
            self.restart(scene)
            return _failure(exc)


def _test_place(controller, scene):
    controller.reset(scene=scene)
    obj = _small_pickupable(controller.last_event.metadata["objects"])
    if obj is None:
        return {"ok": False, "error": "no pickupable object"}
    pos = dict(obj["position"])
    pos["x"] = float(pos["x"]) + 0.1
    event = controller.step(action=ACTION_PLACE, objectId=obj["objectId"], position=pos)
    return _action_result(event)


def _test_physics(controller, scene):
    controller.reset(scene=scene)
    obj = _small_pickupable(controller.last_event.metadata["objects"])
    if obj is None:
        return {"ok": False, "error": "no pickupable object"}
    event = controller.step(action=ACTION_PHYSICS, timeStep=0.05)
    return _action_result(event)


def _attribute_census(controller, scene):
    controller.reset(scene=scene)
    grouped = _by_type(controller.last_event.metadata["objects"])
    return {name: [_materials(obj) for obj in group] for name, group in grouped.items()}


def _attribute_spawn(controller, scene, type_name):
    controller.reset(scene=scene)
    before = [obj for obj in controller.last_event.metadata["objects"] if obj.get("objectType") == type_name]
    entry = {"instances": [_materials(obj) for obj in before], "duplicates_differ": False}
    if not before:
        return entry
    original = _materials(before[0])
    before_ids = {obj["objectId"] for obj in before}
    event = controller.step(
        action="InitialRandomSpawn",
        randomSeed=1,
        forceVisible=False,
        numPlacementAttempts=5,
        placeStationary=True,
        numDuplicatesOfType=[{"objectType": type_name, "count": 1}],
    )
    if not _ok(event):
        entry["spawn_error"] = _error(event)[:200]
        entry["duplicates_differ"] = False
        return entry
    spawned = [
        obj for obj in controller.last_event.metadata["objects"]
        if obj.get("objectType") == type_name and obj.get("objectId") not in before_ids
    ]
    entry["duplicates_differ"] = any(_materials(obj) != original for obj in spawned)
    return entry


def probe_attributes(session, scene, vocab):
    census = session.guard(scene, lambda controller: _attribute_census(controller, scene))
    if _is_failure(census):
        return {"_error": census}
    attribute = {}
    for type_name, mats in census.items():
        if len(mats) < 2:
            continue
        attribute[type_name] = {"instances": list(mats), "duplicates_differ": False}
    for type_name in vocab.get("pickupable") or []:
        if type_name not in census:
            continue
        attribute[type_name] = session.guard(
            scene,
            lambda controller, type_name=type_name: _attribute_spawn(controller, scene, type_name),
        )
    return attribute


def _sees(controller, rng, positions, anchor, object_ids, min_px):
    def accept(event):
        return all(visible_enough(event, object_id, min_px) for object_id in object_ids)

    return search_pose(controller, rng, positions, accept, max_distance=1.0, anchor=anchor) is not None


def _present_pairs(controller, scene, vocab):
    controller.reset(scene=scene)
    present = _by_type(controller.last_event.metadata["objects"])
    pickupable = [name for name in vocab.get("pickupable") or [] if name in present]
    containers = [name for name in CONTAINERS if name in present]
    return pickupable, containers


def _containment_pair(controller, scene, type_name, container_type, vocab, rng):
    min_px = int(vocab.get("min_bbox_px", 16))
    controller.reset(scene=scene)
    objects = controller.last_event.metadata["objects"]
    obj = next((item for item in objects if item.get("objectType") == type_name), None)
    container = next((item for item in objects if item.get("objectType") == container_type), None)
    if obj is None or container is None:
        return False
    event = controller.step(action=ACTION_PLACE, objectId=obj["objectId"], position=_top_center(container))
    if not _ok(event):
        return False
    event = controller.step(action=ACTION_PHYSICS, timeStep=0.05)
    if not _ok(event):
        return False
    moved = next(
        (item for item in controller.last_event.metadata["objects"] if item.get("objectId") == obj["objectId"]),
        None,
    )
    inside = bool(moved and container["objectId"] in (moved.get("parentReceptacles") or []))
    positions = reachable_positions(controller)
    visible = inside and _sees(controller, rng, positions, moved["position"], [moved["objectId"]], min_px)
    return bool(inside and visible)


def probe_containment(session, scene, vocab, rng, place_ok):
    listed = session.guard(scene, lambda controller: _present_pairs(controller, scene, vocab))
    if _is_failure(listed):
        return {"_error": listed}
    pickupable, containers = listed
    table = {name: {} for name in pickupable}
    for type_name in pickupable:
        for container_type in containers:
            if type_name == container_type:
                table[type_name][container_type] = False
                continue
            if not place_ok:
                table[type_name][container_type] = {"ok": False, "reason": "place_action_failed"}
                continue
            table[type_name][container_type] = session.guard(
                scene,
                lambda controller, type_name=type_name, container_type=container_type: _containment_pair(
                    controller, scene, type_name, container_type, vocab, rng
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
    place = session.guard(scene, lambda controller: _test_place(controller, scene))
    physics = session.guard(scene, lambda controller: _test_physics(controller, scene))
    actions = {
        ACTION_PLACE: place if isinstance(place, dict) else {"ok": False, "error": "unexpected result"},
        ACTION_PHYSICS: physics if isinstance(physics, dict) else {"ok": False, "error": "unexpected result"},
    }
    attribute = probe_attributes(session, scene, vocab)
    containment = probe_containment(session, scene, vocab, rng, bool(actions[ACTION_PLACE].get("ok")))
    spatial = session.guard(scene, lambda controller: probe_spatial(controller, scene, vocab, rng))
    if _is_failure(spatial):
        spatial = {"_error": spatial}
    return {
        "attribute": attribute,
        "containment": containment,
        "spatial": spatial,
        "actions": actions,
        "elapsed": time.monotonic() - started,
        "restarts": session.restarts,
    }


def _empty():
    return {"attribute": {}, "containment": {}, "spatial": {}, "actions": {}, "scenes_done": []}


def _load(path):
    if not path.is_file():
        return _empty()
    with path.open() as handle:
        data = json.load(handle)
    for key, value in _empty().items():
        data.setdefault(key, value if not isinstance(value, dict) else dict(value))
    actions = data.get("actions") or {}
    per_scene = bool(actions) and all(
        isinstance(item, dict) and (ACTION_PLACE in item or ACTION_PHYSICS in item)
        for item in actions.values()
    )
    if not per_scene:
        data["actions"] = {}
    return data


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data))
    temporary.replace(path)


def _attr_pairs(attribute):
    count = 0
    for entry in (attribute or {}).values():
        if not isinstance(entry, dict):
            continue
        instances = entry.get("instances")
        if not isinstance(instances, list):
            continue
        if len({tuple(mats) for mats in instances}) >= 2:
            count += 1
    return count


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


def _scene_line(scene, probed):
    ok, tried = _contain_counts(probed["containment"])
    bits = ",".join(
        f"{name}:{'ok' if probed['actions'][name].get('ok') else 'fail'}"
        for name in ACTION_ORDER
    )
    return (
        f"SCENE {scene} secs={probed['elapsed']:.1f} attr={_attr_pairs(probed['attribute'])} "
        f"contain_ok={ok}/{tried} spatial={_spatial_count(probed['spatial'])} "
        f"actions={bits} restarts={probed['restarts']}"
    )


def _summary(data):
    attribute_pairs = 0
    for _scene, types in (data.get("attribute") or {}).items():
        attribute_pairs += _attr_pairs(types)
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
    print(f"feasible attribute (scene, type) pairs: {attribute_pairs}")
    print("feasible containment pairs (type, container, scenes):")
    if not counts:
        print("  none")
    for (type_name, container), count in sorted(counts.items()):
        print(f"  {type_name} {container} {count}")
    print(f"spatial pairs: {spatial_pairs}")
    print("actions:")
    for scene, results in (data.get("actions") or {}).items():
        if not isinstance(results, dict):
            continue
        for name in ACTION_ORDER:
            result = results.get(name) or {}
            if not isinstance(result, dict):
                continue
            status = "ok" if result.get("ok") else "fail"
            detail = result.get("error") or ""
            print(f"  {scene} {name}: {status} {detail}".rstrip())


def run(args):
    vocab = load_vocab(args.vocab)
    path = Path(args.out)
    data = _load(path)
    scenes = scene_ids(vocab, args.scenes)
    session = Session(args.platform, args.width, args.height, scenes[0] if scenes else "FloorPlan1")
    rng = random.Random(args.seed)
    try:
        for scene in scenes:
            if scene in data["scenes_done"]:
                print(f"skip {scene}", flush=True)
                continue
            probed = probe_scene(session, scene, vocab, rng)
            data["attribute"][scene] = probed["attribute"]
            data["containment"][scene] = probed["containment"]
            data["spatial"][scene] = probed["spatial"]
            data["actions"][scene] = probed["actions"]
            data["scenes_done"].append(scene)
            print(_scene_line(scene, probed), flush=True)
            _save(path, data)
    finally:
        session.stop()
    _summary(data)


def parse_args():
    parser = argparse.ArgumentParser(description="Probe feasible attribute, containment, and spatial options.")
    parser.add_argument("--scenes", nargs="*", default=None, help="Scene names. Default: every iTHOR scene in the vocab.")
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
