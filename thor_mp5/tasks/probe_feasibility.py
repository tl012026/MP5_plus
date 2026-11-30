"""Probe which attribute, containment, and spatial options a scene can actually host.

Does not run unless invoked. A full run needs a GPU and AI2-THOR; --help does not.

    python probe_feasibility.py --out feasibility.json

Scenes already present in the output file are skipped, so a stopped run can resume.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from load_task import (
    ACTION_PHYSICS,
    ACTION_PLACE,
    ACTION_REMOVE,
    horizontal_distance,
    load_vocab,
    make_controller,
    reachable_positions,
    search_pose,
    visible_enough,
)

CONTAINERS = ("Bowl", "Pot", "SinkBasin")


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


def probe_attributes(controller, scene, vocab):
    controller.reset(scene=scene)
    grouped = _by_type(controller.last_event.metadata["objects"])
    attribute = {}
    for type_name, group in grouped.items():
        if len(group) < 2:
            continue
        attribute[type_name] = {
            "instances": [_materials(obj) for obj in group],
            "duplicates_differ": False,
        }
    for type_name in vocab.get("pickupable") or []:
        if type_name not in grouped:
            continue
        controller.reset(scene=scene)
        before = [obj for obj in controller.last_event.metadata["objects"] if obj.get("objectType") == type_name]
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
        entry = attribute.setdefault(type_name, {"instances": [_materials(obj) for obj in before], "duplicates_differ": False})
        if not _ok(event):
            entry["spawn_error"] = _error(event)
            entry["duplicates_differ"] = False
            continue
        spawned = [
            obj for obj in controller.last_event.metadata["objects"]
            if obj.get("objectType") == type_name and obj.get("objectId") not in before_ids
        ]
        entry["duplicates_differ"] = any(_materials(obj) != original for obj in spawned)
    return attribute


def _sees(controller, rng, positions, anchor, object_ids, min_px):
    def accept(event):
        return all(visible_enough(event, object_id, min_px) for object_id in object_ids)

    return search_pose(controller, rng, positions, accept, max_distance=1.0, anchor=anchor) is not None


def probe_containment(controller, scene, vocab, rng):
    min_px = int(vocab.get("min_bbox_px", 16))
    controller.reset(scene=scene)
    present = _by_type(controller.last_event.metadata["objects"])
    pickupable = [name for name in vocab.get("pickupable") or [] if name in present]
    containers = [name for name in CONTAINERS if name in present]
    table = {name: {} for name in pickupable}
    for type_name in pickupable:
        for container_type in containers:
            if type_name == container_type:
                table[type_name][container_type] = False
                continue
            controller.reset(scene=scene)
            objects = controller.last_event.metadata["objects"]
            obj = next(item for item in objects if item.get("objectType") == type_name)
            container = next(item for item in objects if item.get("objectType") == container_type)
            event = controller.step(action=ACTION_PLACE, objectId=obj["objectId"], position=_top_center(container))
            if not _ok(event):
                table[type_name][container_type] = False
                continue
            event = controller.step(action=ACTION_PHYSICS, timeStep=0.05)
            if not _ok(event):
                table[type_name][container_type] = False
                continue
            moved = next(
                (item for item in controller.last_event.metadata["objects"] if item.get("objectId") == obj["objectId"]),
                None,
            )
            inside = bool(moved and container["objectId"] in (moved.get("parentReceptacles") or []))
            positions = reachable_positions(controller)
            visible = inside and _sees(controller, rng, positions, moved["position"], [moved["objectId"]], min_px)
            table[type_name][container_type] = bool(inside and visible)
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


def probe_actions(controller, scene):
    """Try the removal and placement actions once and keep the success or the error."""
    controller.reset(scene=scene)
    obj = next(
        (item for item in controller.last_event.metadata["objects"] if item.get("pickupable")),
        None,
    )
    results = {}
    if obj is None:
        results[ACTION_REMOVE] = {"ok": False, "error": "no pickupable object"}
        results[ACTION_PLACE] = {"ok": False, "error": "no pickupable object"}
        return results
    event = controller.step(action=ACTION_REMOVE, objectId=obj["objectId"])
    results[ACTION_REMOVE] = {"ok": _ok(event), "error": "" if _ok(event) else _error(event)}
    controller.reset(scene=scene)
    obj = next(item for item in controller.last_event.metadata["objects"] if item.get("pickupable"))
    pos = dict(obj["position"])
    pos["x"] = float(pos["x"]) + 0.1
    event = controller.step(action=ACTION_PLACE, objectId=obj["objectId"], position=pos)
    results[ACTION_PLACE] = {"ok": _ok(event), "error": "" if _ok(event) else _error(event)}
    return results


def probe_scene(controller, scene, vocab, rng):
    return {
        "attribute": probe_attributes(controller, scene, vocab),
        "containment": probe_containment(controller, scene, vocab, rng),
        "spatial": probe_spatial(controller, scene, vocab, rng),
    }


def _empty():
    return {"attribute": {}, "containment": {}, "spatial": {}, "actions": {}, "scenes_done": []}


def _load(path):
    if not path.is_file():
        return _empty()
    with path.open() as handle:
        data = json.load(handle)
    for key, value in _empty().items():
        data.setdefault(key, value)
    return data


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data))
    temporary.replace(path)


def _summary(data):
    attribute_pairs = 0
    for scene, types in (data.get("attribute") or {}).items():
        for _type_name, entry in (types or {}).items():
            sets = {tuple(mats) for mats in entry.get("instances") or []}
            if len(sets) >= 2:
                attribute_pairs += 1
    counts = defaultdict(int)
    for scene, types in (data.get("containment") or {}).items():
        for type_name, containers in (types or {}).items():
            for container, ok in (containers or {}).items():
                if ok:
                    counts[(type_name, container)] += 1
    spatial_pairs = 0
    for scene, types in (data.get("spatial") or {}).items():
        for _type_name, refs in (types or {}).items():
            spatial_pairs += len(refs or [])
    print(f"feasible attribute (scene, type) pairs: {attribute_pairs}")
    print("feasible containment pairs (type, container, scenes):")
    if not counts:
        print("  none")
    for (type_name, container), count in sorted(counts.items()):
        print(f"  {type_name} {container} {count}")
    print(f"spatial pairs: {spatial_pairs}")
    print("actions:")
    for name, result in (data.get("actions") or {}).items():
        status = "ok" if result.get("ok") else "fail"
        detail = result.get("error") or ""
        print(f"  {name}: {status} {detail}".rstrip())


def run(args):
    vocab = load_vocab(args.vocab)
    path = Path(args.out)
    data = _load(path)
    scenes = scene_ids(vocab, args.scenes)
    controller = make_controller(platform=args.platform, width=args.width, height=args.height)
    rng = random.Random(args.seed)
    try:
        for scene in scenes:
            if scene in data["scenes_done"]:
                print(f"skip {scene}", flush=True)
                continue
            print(f"probe {scene}", flush=True)
            probed = probe_scene(controller, scene, vocab, rng)
            data["attribute"][scene] = probed["attribute"]
            data["containment"][scene] = probed["containment"]
            data["spatial"][scene] = probed["spatial"]
            data["scenes_done"].append(scene)
            if not data["actions"]:
                data["actions"] = probe_actions(controller, scene)
            _save(path, data)
    finally:
        controller.stop()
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
