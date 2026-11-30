"""Generate v2 conditional object-search tasks for AI2-THOR.

    python generate_tasks.py --per-level 20 --seed 0 --feasibility feasibility.json --out tasks_v2.jsonl
    python generate_tasks.py --dry-run 8 --seed 0 --feasibility tests/fixtures/feasibility_fixture.json
    python generate_tasks.py --verify tasks_v2.jsonl

The first and third commands start AI2-THOR. --dry-run does not.
InitialRandomSpawn's count is the number of extra copies on top of objects already in the scene.
Objects beyond the target and its distractors are removed with RemoveFromScene.
"""

import argparse
import json
import math
import random
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from load_task import (  # noqa: E402
    ACTION_PHYSICS,
    ACTION_PLACE,
    ACTION_REMOVE,
    DIM_ORDER,
    RoleError,
    check_roles,
    find_by_id,
    horizontal_distance,
    instances_of,
    make_controller,
    metadata_visible,
    object_conditions,
    object_poses,
    on_surfaces_for,
    reachable_positions,
    receptacle_ids,
    ref_distances,
    same_type,
    search_pose,
    shut_in_closed,
    spatial_ambiguous,
    visible_enough,
)

ROOM_ORDER = ("kitchen", "bedroom", "living", "bathroom")
REDISTRIBUTE_ORDER = ("kitchen", "living", "bedroom", "bathroom")
OBJECT_DIMS = ("state", "support", "attribute", "spatial")
STATE_WORD = {
    "isOpen": "open",
    "isSliced": "sliced",
    "isDirty": "dirty",
    "isToggled": "turned on",
}


def load_named_vocab(path):
    with open(path) as handle:
        vocab = yaml.safe_load(handle)
    missing = [name for name, room in vocab["rooms"].items() if "scene_ids" not in room]
    if missing:
        raise SystemExit(f"vocab rooms missing scene_ids: {missing}")
    return vocab


def load_feasibility(path):
    with open(path) as handle:
        return json.load(handle)


def default_fixture():
    return Path(__file__).resolve().parent / "tests" / "fixtures" / "feasibility_fixture.json"


def level_can_fill(level, available):
    """True when some dim set for this scene and type can satisfy the level row."""
    level = int(level)
    if level == 1:
        return "state" in available or "support" in available
    pool = [dim for dim in OBJECT_DIMS if dim in available]
    if level == 2:
        return len(pool) >= 2
    if level == 3:
        return len(pool) >= 3 and ("attribute" in pool or "spatial" in pool)
    if level == 4:
        extras = [dim for dim in ("state", "support", "attribute") if dim in available]
        return "spatial" in available and len(extras) >= 2
    raise RuntimeError(f"unknown level {level}")


def room_can_fill(level, room, vocab, feas):
    info = vocab["rooms"][room]
    for scene in info["scene_ids"]:
        for target_type in info["targets"]:
            if level_can_fill(level, feasible_dims(scene, target_type, room, vocab, feas)):
                return True
    return False


def assign_level_quotas(per_level, vocab, feas):
    """Move an infeasible room's whole quota round-robin onto the feasible rooms.

    Recipient order is kitchen, living, bedroom, bathroom, skipping infeasible rooms.
    The level total stays ``per_level``. No feasible room raises SystemExit.
    """
    base = room_quotas(per_level, vocab)
    quotas = {}
    lines = []
    gifts = {}
    for level in (1, 2, 3, 4):
        feasible = [room for room in REDISTRIBUTE_ORDER if room_can_fill(level, room, vocab, feas)]
        if not feasible:
            raise SystemExit(f"no feasible room for level {level}")
        counts = {room: (base[room] if room in feasible else 0) for room in ROOM_ORDER}
        gifts[level] = {}
        for room in REDISTRIBUTE_ORDER:
            if room in feasible or base[room] == 0:
                continue
            given = {dest: 0 for dest in feasible}
            sequence = []
            for index in range(base[room]):
                dest = feasible[index % len(feasible)]
                given[dest] += 1
                counts[dest] += 1
                sequence.append(dest)
            gifts[level][room] = sequence
            parts = [f"{dest}:{given[dest]}" for dest in REDISTRIBUTE_ORDER if given.get(dest)]
            lines.append(
                f"QUOTA level={level} from={room} moved={base[room]} to={','.join(parts)}"
            )
        if sum(counts.values()) != per_level:
            raise SystemExit(f"level {level} quota sum {sum(counts.values())} != {per_level}")
        quotas[level] = counts
    return {"quotas": quotas, "lines": lines, "gifts": gifts}


def room_quotas(per_level, vocab):
    base = vocab["level_room_counts"]
    total = sum(int(base[room]) for room in ROOM_ORDER)
    if per_level == total:
        return {room: int(base[room]) for room in ROOM_ORDER}
    raw = {room: per_level * int(base[room]) / total for room in ROOM_ORDER}
    floors = {room: int(raw[room]) for room in ROOM_ORDER}
    left = per_level - sum(floors.values())
    ranked = sorted(ROOM_ORDER, key=lambda room: (raw[room] - floors[room], int(base[room])), reverse=True)
    for room in ranked[:left]:
        floors[room] += 1
    return floors


def phrase(name):
    parts = []
    chunk = ""
    for char in str(name):
        if char.isupper() and chunk:
            parts.append(chunk)
            chunk = char
        else:
            chunk += char
    if chunk:
        parts.append(chunk)
    return " ".join(part.lower() for part in parts)


def article(text):
    return "an" if str(text)[:1].lower() in "aeiou" else "a"


def material_rows(vocab):
    return list(vocab.get("materials") or [])


def material_names(vocab):
    return [row["name"] for row in material_rows(vocab)]


def material_adjective(vocab, name):
    if vocab is None:
        vocab = load_named_vocab(Path(__file__).with_name("vocab.yaml"))
    for row in material_rows(vocab):
        if row["name"] == name:
            return row["adjective"]
    raise RuntimeError(f"no adjective for {name}")


def excluded_ref_types(vocab, target_type):
    """Spatial references are never the target, a support surface, or a container."""
    banned = {target_type}
    banned.update(vocab.get("containers") or [])
    for room in vocab["rooms"].values():
        banned.update(room.get("open_surfaces") or [])
    return banned


def spatial_ref_types(scene, target_type, vocab, feas):
    banned = excluded_ref_types(vocab, target_type)
    refs = []
    for ref in _entry(feas, "spatial", scene, target_type) or []:
        if ref in banned or ref in refs:
            continue
        refs.append(ref)
    return refs


def attribute_values(entry, vocab):
    """Allowed materials that some recorded instances have and others lack."""
    instances = [list(item) for item in (entry or {}).get("instances") or []]
    usable = []
    for name in material_names(vocab):
        present = [name in mats for mats in instances]
        if present and any(present) and not all(present):
            usable.append(name)
    return usable


def _has_material(obj, material):
    return material in (obj.get("salientMaterials") or [])


def condition_phrase(cond):
    dim = cond["dim"]
    if dim == "state":
        return f"that is {STATE_WORD[cond['field']]}"
    if dim == "support":
        where = "on" if cond["rel"] == "on" else "in"
        return f"{where} the {phrase(cond['receptacle'])}"
    if dim == "spatial":
        return f"next to the {phrase(cond['ref_type'])}"
    if dim == "context":
        return ", with the lights off"
    raise RuntimeError(f"unknown dim {dim}")


def fixed_question(target_type, cond):
    name = phrase(target_type)
    dim = cond["dim"]
    if dim == "state":
        return f"Is the {name} {STATE_WORD[cond['field']]}?"
    if dim == "support":
        rel = "on" if cond["rel"] == "on" else "in"
        surface = phrase(cond["receptacle"])
        return f"Is the {name} {rel} {article(surface)} {surface}?"
    if dim == "attribute":
        return f"Is the {name} made of {str(cond['value']).lower()}?"
    if dim == "spatial":
        ref = phrase(cond["ref_type"])
        return f"Is the {name} next to {article(ref)} {ref}?"
    if dim == "context":
        return "Are the lights in the room off?"
    raise RuntimeError(f"unknown dim {dim}")


def render_instruction(target_type, conditions, vocab=None):
    by_dim = {cond["dim"]: cond for cond in conditions}
    noun = phrase(target_type)
    if "attribute" in by_dim:
        noun = material_adjective(vocab, by_dim["attribute"]["value"]) + " " + noun
    sentence = f"Find the {noun}"
    for dim in ("state", "support", "spatial"):
        if dim in by_dim:
            sentence += " " + condition_phrase(by_dim[dim])
    if "context" in by_dim:
        sentence += ", with the lights off"
    return sentence + "."


def render_questions(target_type, conditions):
    ordered = sorted(conditions, key=lambda cond: DIM_ORDER.index(cond["dim"]))
    return [fixed_question(target_type, cond) for cond in ordered]


def _entry(feas, section, scene, type_name):
    return ((feas.get(section) or {}).get(scene) or {}).get(type_name)


def feasible_dims(scene, target_type, room, vocab, feas):
    dims = set()
    if target_type in (vocab.get("states") or {}):
        dims.add("state")
    surfaces = on_surfaces_for(room, vocab)
    containers = [
        name for name in vocab.get("containers") or ()
        if (_entry(feas, "containment", scene, target_type) or {}).get(name)
    ]
    if len(surfaces) >= 2 or containers:
        dims.add("support")
    if attribute_values(_entry(feas, "attribute", scene, target_type), vocab):
        dims.add("attribute")
    if spatial_ref_types(scene, target_type, vocab, feas):
        dims.add("spatial")
    return dims


def choose_dims(rng, level, available):
    """Return a list of dim names, or None when this scene and type cannot fill the level."""
    level = int(level)
    if level == 1:
        pool = [dim for dim in ("state", "support") if dim in available]
        if not pool:
            return None
        return [rng.choice(pool)]
    if level == 2:
        pool = [dim for dim in OBJECT_DIMS if dim in available]
        if len(pool) < 2:
            return None
        return rng.sample(pool, 2)
    if level == 3:
        pool = [dim for dim in OBJECT_DIMS if dim in available]
        if len(pool) < 3:
            return None
        options = [combo for combo in combinations(pool, 3) if "attribute" in combo or "spatial" in combo]
        if not options:
            return None
        return list(rng.choice(options))
    if level == 4:
        if "spatial" not in available:
            return None
        extras = [dim for dim in ("state", "support", "attribute") if dim in available]
        if len(extras) < 2:
            return None
        if len(extras) >= 3 and rng.random() < 0.5:
            picked = list(extras)
        else:
            picked = rng.sample(extras, 2)
        return picked + ["spatial", "context"]
    raise RuntimeError(f"unknown level {level}")


def _support_choices(scene, target_type, room, vocab, feas):
    choices = []
    surfaces = on_surfaces_for(room, vocab)
    if len(surfaces) >= 2:
        choices.append(("on", surfaces))
    containers = [
        name for name in vocab.get("containers") or ()
        if (_entry(feas, "containment", scene, target_type) or {}).get(name)
    ]
    if containers:
        choices.append(("in", containers))
    return choices


def fill_conditions(rng, dims, scene, target_type, room, vocab, feas):
    chosen = set(dims)
    conditions = []
    if "state" in chosen:
        spec = vocab["states"][target_type]
        conditions.append({
            "dim": "state",
            "type": target_type,
            "field": spec["property"],
            "value": True,
        })
    if "support" in chosen:
        choices = _support_choices(scene, target_type, room, vocab, feas)
        if not choices:
            return None
        rel, options = rng.choice(choices)
        conditions.append({"dim": "support", "rel": rel, "receptacle": rng.choice(list(options))})
    if "attribute" in chosen:
        choices = attribute_values(_entry(feas, "attribute", scene, target_type), vocab)
        if not choices:
            return None
        conditions.append({
            "dim": "attribute",
            "field": "salientMaterials",
            "value": rng.choice(choices),
        })
    if "spatial" in chosen:
        refs = spatial_ref_types(scene, target_type, vocab, feas)
        if not refs:
            return None
        conditions.append({
            "dim": "spatial",
            "rel": "next_to",
            "ref_type": rng.choice(list(refs)),
            "max_dist": float(vocab["near_threshold_m"]),
        })
    if "context" in chosen:
        conditions.append({"dim": "context", "field": "lights", "value": "off"})
    conditions.sort(key=lambda cond: DIM_ORDER.index(cond["dim"]))
    return conditions


def sample_spec(rng, level, room, vocab, feas):
    info = vocab["rooms"][room]
    scenes = list(info["scene_ids"])
    rng.shuffle(scenes)
    types = list(info["targets"])
    rng.shuffle(types)
    for scene in scenes:
        for target_type in types:
            available = feasible_dims(scene, target_type, room, vocab, feas)
            dims = choose_dims(rng, level, available)
            if not dims:
                continue
            conditions = fill_conditions(rng, dims, scene, target_type, room, vocab, feas)
            if not conditions:
                continue
            return {
                "schema": "v2",
                "level": int(level),
                "room": room,
                "scene": scene,
                "target_type": target_type,
                "conditions": conditions,
                "instruction": render_instruction(target_type, conditions, vocab),
                "fixed_questions": render_questions(target_type, conditions),
                "open_surfaces": on_surfaces_for(room, vocab),
                "closed_containers": list(vocab["closed_containers"]),
                "near_threshold_m": float(vocab["near_threshold_m"]),
                "max_steps": int(vocab.get("max_steps", 250)),
            }
    raise RuntimeError(f"no feasible L{level} spec in {room}")


def spec_obeys_level(spec):
    conditions = spec["conditions"]
    dims = [cond["dim"] for cond in conditions]
    if len(dims) != len(set(dims)):
        return False
    if dims != sorted(dims, key=DIM_ORDER.index):
        return False
    if "context" in dims and dims[-1] != "context":
        return False
    support = [cond for cond in conditions if cond["dim"] == "support"]
    if len(support) > 1:
        return False
    level = int(spec["level"])
    n = len(conditions)
    if level == 1:
        return n == 1 and dims[0] in ("state", "support")
    if level == 2:
        return n == 2 and set(dims) <= set(OBJECT_DIMS)
    if level == 3:
        return n == 3 and ("attribute" in dims or "spatial" in dims) and "context" not in dims
    if level == 4:
        return n in (4, 5) and "spatial" in dims and "context" in dims
    return False


def _top_center(obj):
    box = obj.get("axisAlignedBoundingBox") or {}
    center = box.get("center") or obj.get("position") or {"x": 0, "y": 0, "z": 0}
    size = box.get("size") or {"x": 0, "y": 0, "z": 0}
    return {
        "x": float(center["x"]),
        "y": float(center["y"]) + float(size.get("y") or 0) / 2.0,
        "z": float(center["z"]),
    }


def _shift(pos, dx, dz):
    return {"x": pos["x"] + dx, "y": pos["y"], "z": pos["z"] + dz}


def _objects_of_type(objects, type_name):
    return [obj for obj in objects if obj.get("objectType") == type_name]


def _place_near(refs, y_pos):
    origin = refs[0]["position"]
    for dist in (0.3, 0.4, 0.5):
        for step in range(16):
            angle = step * math.pi / 8.0
            pos = {
                "x": float(origin["x"]) + dist * math.cos(angle),
                "y": y_pos,
                "z": float(origin["z"]) + dist * math.sin(angle),
            }
            dists = []
            for ref in refs:
                dists.append(horizontal_distance(pos, ref["position"]))
            if dists and min(dists) <= 0.6 and not any(spatial_ambiguous(d) for d in dists):
                return pos
    return None


def _place_far(refs, y_pos):
    origin = refs[0]["position"]
    for dist in (1.2, 1.6, 2.0, 2.5):
        for step in range(16):
            angle = step * math.pi / 8.0
            pos = {
                "x": float(origin["x"]) + dist * math.cos(angle),
                "y": y_pos,
                "z": float(origin["z"]) + dist * math.sin(angle),
            }
            dists = [horizontal_distance(pos, ref["position"]) for ref in refs]
            if dists and all(d >= 1.0 for d in dists):
                return pos
    return None


def plan_state_actions(assigned, state_cond, state_index, vocab):
    """Actions that make every role match the state column. None when a value cannot be set."""
    if not state_cond:
        return []
    spec = vocab["states"][state_cond["type"]]
    actions = []
    for index, obj in assigned:
        want = False if index == state_index else bool(state_cond["value"])
        have = bool(obj.get(spec["property"]))
        if have == want:
            continue
        action = spec["true_action"] if want else spec["false_action"]
        if not action:
            return None
        actions.append({"objectName": obj.get("name"), "action": action})
    return actions


def _attribute_pools(usable, attribute_cond, need_satisfying):
    if not attribute_cond:
        return usable, []
    material = attribute_cond["value"]
    same = [obj for obj in usable if _has_material(obj, material)]
    other = [obj for obj in usable if not _has_material(obj, material)]
    if len(same) < need_satisfying or not other:
        return None
    return same, other


def _assign(usable, conditions, block_other_ids=None):
    """Pair instances with the target (index None) and each object-condition distractor.

    Spawned copies are kept out of the other-material pool when the probe says
    duplicates do not change materials.
    """
    wanted = object_conditions(conditions)
    attribute = next((cond for _, cond in wanted if cond["dim"] == "attribute"), None)
    attribute_index = next((index for index, cond in wanted if cond["dim"] == "attribute"), None)
    blocked = set(block_other_ids or ())
    if attribute is not None and blocked:
        usable_for_other = [obj for obj in usable if obj.get("objectId") not in blocked]
        # Satisfying copies may still be spawned; only the contrasting material must be native.
        material = attribute["value"]
        same = [obj for obj in usable if _has_material(obj, material)]
        other = [obj for obj in usable_for_other if not _has_material(obj, material)]
        if len(same) < len(wanted) or not other:
            return None
    else:
        pools = _attribute_pools(usable, attribute, len(wanted))
        if pools is None:
            return None
        same, other = pools
    assigned = []
    if attribute is None:
        if len(usable) < 1 + len(wanted):
            return None
        chosen = list(usable[: 1 + len(wanted)])
        assigned.append((None, chosen[0]))
        for slot, obj in zip(wanted, chosen[1:]):
            assigned.append((slot[0], obj))
        return assigned
    assigned.append((None, same[0]))
    cursor = 1
    for index, _cond in wanted:
        if index == attribute_index:
            assigned.append((index, other[0]))
        else:
            assigned.append((index, same[cursor]))
            cursor += 1
    return assigned


def _step_ok(event, what):
    if not event.metadata.get("lastActionSuccess", False):
        message = event.metadata.get("errorMessage") or "action failed"
        raise RoleError(f"{what}: {message}")
    return event


def _remove_extras(controller, keep_ids):
    removed = []
    for obj in list(controller.last_event.metadata["objects"]):
        if obj.get("objectId") in keep_ids:
            continue
        if not same_type(obj, controller._mp5_target_type):
            continue
        event = controller.step(action=ACTION_REMOVE, objectId=obj["objectId"])
        _step_ok(event, ACTION_REMOVE)
        removed.append(obj["objectId"])
    return removed


def _receptacle(objects, type_name, skip_ids):
    for obj in objects:
        if obj.get("objectType") == type_name and obj.get("objectId") not in skip_ids:
            return obj
    return None


def _apply_positions(controller, positions, conditions):
    for object_id, pos in positions.items():
        event = controller.step(action=ACTION_PLACE, objectId=object_id, position=pos)
        _step_ok(event, ACTION_PLACE)
    event = controller.step(action=ACTION_PHYSICS, timeStep=0.05)
    if not event.metadata.get("lastActionSuccess", False):
        raise RoleError(event.metadata.get("errorMessage") or f"{ACTION_PHYSICS} failed")
    support = next((cond for cond in conditions if cond["dim"] == "support" and cond["rel"] == "in"), None)
    if support:
        objects = controller.last_event.metadata["objects"]
        # The caller checks roles after state actions; a missing parent fails that check.


def _lights_off(conditions):
    return any(cond.get("dim") == "context" and cond.get("value") == "off" for cond in conditions)


def set_lights(controller, lights_off):
    switches = [obj for obj in controller.last_event.metadata["objects"] if obj.get("objectType") == "LightSwitch"]
    if lights_off:
        if not switches:
            raise RoleError("scene has no LightSwitch")
        for obj in switches:
            if obj.get("isToggled"):
                event = controller.step(action="ToggleObjectOff", objectId=obj["objectId"], forceAction=True)
                _step_ok(event, "ToggleObjectOff")
    return lights_off


def _candidate_pose(controller, rng, positions, obj, conditions, min_px):
    spatial = next((cond for cond in conditions if cond["dim"] == "spatial"), None)

    def accept(event):
        if not visible_enough(event, obj["objectId"], min_px):
            return False
        if spatial and obj.get("objectId") == controller._mp5_target_id:
            objects = event.metadata["objects"]
            anchor = find_by_id(objects, obj["objectId"])
            if anchor is None:
                return False
            ok = False
            for ref in objects:
                if ref.get("objectType") != spatial["ref_type"]:
                    continue
                if horizontal_distance(ref["position"], anchor["position"]) > float(spatial.get("max_dist", 0.6)):
                    continue
                if visible_enough(event, ref["objectId"], min_px):
                    ok = True
                    break
            if not ok:
                return False
        return True

    pose = search_pose(
        controller, rng, positions, accept,
        max_distance=1.0, anchor=obj["position"],
    )
    if pose is None:
        raise RoleError(f"no visible pose within 1 m of {obj.get('objectId')}")
    return pose


def _start_pose(controller, rng, positions, target, candidate_ids, start_m):
    def accept(event):
        return not any(metadata_visible(event, object_id) for object_id in candidate_ids)

    pose = search_pose(
        controller, rng, positions, accept,
        min_distance=start_m, anchor=target["position"],
    )
    if pose is None:
        raise RoleError("no start pose hides every candidate")
    return pose


def spawn_kwargs(spec, objects, seed, need):
    have = len([obj for obj in instances_of(objects, spec["target_type"]) if not shut_in_closed(obj, objects, spec["closed_containers"])])
    if have > need:
        extra = 0
    else:
        extra = need - have
    duplicates = [{"objectType": spec["target_type"], "count": extra}] if extra else []
    return {
        "randomSeed": int(seed),
        "numDuplicatesOfType": duplicates,
        "excludedReceptacleTypes": list(spec["closed_containers"]),
        "numPlacementAttempts": 5,
    }


def try_once(controller, spec, seed, rng, vocab, feas):
    controller.reset(scene=spec["scene"])
    controller._mp5_target_type = spec["target_type"]
    before = controller.last_event.metadata["objects"]
    need = 1 + len(object_conditions(spec["conditions"]))
    spawn = spawn_kwargs(spec, before, seed, need)
    if spawn["numDuplicatesOfType"]:
        event = controller.step(
            action="InitialRandomSpawn",
            randomSeed=spawn["randomSeed"],
            forceVisible=False,
            numPlacementAttempts=spawn["numPlacementAttempts"],
            placeStationary=True,
            numDuplicatesOfType=spawn["numDuplicatesOfType"],
            excludedReceptacles=receptacle_ids(before, spec["closed_containers"]),
        )
        _step_ok(event, "InitialRandomSpawn")
    objects = controller.last_event.metadata["objects"]
    spawned_ids = {obj["objectId"] for obj in instances_of(objects, spec["target_type"])} - {
        obj["objectId"] for obj in instances_of(before, spec["target_type"])
    }
    attribute = next((cond for cond in spec["conditions"] if cond["dim"] == "attribute"), None)
    entry = _entry(feas, "attribute", spec["scene"], spec["target_type"]) if attribute else None
    block_other = spawned_ids if attribute and not (entry or {}).get("duplicates_differ") else set()
    usable = [
        obj for obj in instances_of(objects, spec["target_type"])
        if not shut_in_closed(obj, objects, spec["closed_containers"])
    ]
    assigned = _assign(usable, spec["conditions"], block_other)
    if assigned is None:
        raise RoleError("instances cannot fill the target and distractors")
    keep = {obj["objectId"] for _, obj in assigned}
    removed = _remove_extras(controller, keep)
    objects = controller.last_event.metadata["objects"]
    fresh = []
    for index, obj in assigned:
        current = find_by_id(objects, obj["objectId"])
        if current is None:
            raise RoleError(f"lost {obj.get('objectId')} before placement")
        fresh.append((index, current))
    positions = _layout_on_surfaces(fresh, spec["conditions"], objects, spec["open_surfaces"])
    _apply_positions(controller, positions, spec["conditions"])
    state = next((cond for cond in spec["conditions"] if cond["dim"] == "state"), None)
    state_index = next((index for index, cond in object_conditions(spec["conditions"]) if cond["dim"] == "state"), None)
    current_assigned = []
    for index, obj in fresh:
        current = find_by_id(controller.last_event.metadata["objects"], obj["objectId"])
        if current is None:
            raise RoleError(f"lost {obj.get('objectId')} after placement")
        current_assigned.append((index, current))
    actions = plan_state_actions(current_assigned, state, state_index, vocab)
    if actions is None:
        raise RoleError("cannot set the required object state")
    for act in actions:
        obj = next(item for item in controller.last_event.metadata["objects"] if item.get("name") == act["objectName"])
        event = controller.step(action=act["action"], objectId=obj["objectId"], forceAction=True)
        _step_ok(event, act["action"])
    lights_off = set_lights(controller, _lights_off(spec["conditions"]))
    labeled = check_roles(controller.last_event.metadata["objects"], {
        **spec,
        "task_id": spec.get("task_id", spec["target_type"]),
    }, vocab)
    pose_event = controller.step(action="GetObjectPoses")
    poses = object_poses(pose_event if pose_event.metadata.get("lastActionSuccess") else controller.last_event)
    objects = controller.last_event.metadata["objects"]
    positions_reach = reachable_positions(controller)
    if not positions_reach:
        raise RoleError("no reachable positions")
    min_px = int(vocab.get("min_bbox_px", 16))
    controller._mp5_target_id = labeled["target_id"]
    candidate_poses = {}
    for object_id in [labeled["target_id"]] + [item["object_id"] for item in labeled["distractors"]]:
        obj = find_by_id(objects, object_id)
        candidate_poses[object_id] = _candidate_pose(controller, rng, positions_reach, obj, spec["conditions"], min_px)
    target = find_by_id(controller.last_event.metadata["objects"], labeled["target_id"])
    start = _start_pose(
        controller, rng, positions_reach, target,
        [labeled["target_id"]] + [item["object_id"] for item in labeled["distractors"]],
        float(vocab.get("start_distance_m", 2.0)),
    )
    task = {
        "schema": "v2",
        "task_id": spec["task_id"],
        "level": spec["level"],
        "scene": spec["scene"],
        "room": spec["room"],
        "target_type": spec["target_type"],
        "conditions": spec["conditions"],
        "instruction": spec["instruction"],
        "fixed_questions": spec["fixed_questions"],
        "target_id": labeled["target_id"],
        "distractors": labeled["distractors"],
        "setup": {
            "object_poses": poses,
            "state_actions": actions,
            "removed_ids": removed,
            "lights_off": lights_off,
            "spawn": spawn,
        },
        "start_pose": start,
        "candidate_poses": candidate_poses,
        "max_steps": spec["max_steps"],
        "seed": int(seed),
    }
    check_roles(controller.last_event.metadata["objects"], task, vocab)
    return task


def _layout_on_surfaces(assigned, conditions, objects, on_surfaces):
    """Place each role on the receptacle the condition requires, then apply spatial offsets."""
    wanted = dict(object_conditions(conditions))
    support = next(((index, cond) for index, cond in wanted.items() if cond["dim"] == "support"), None)
    spatial = next(((index, cond) for index, cond in wanted.items() if cond["dim"] == "spatial"), None)
    refs = _objects_of_type(objects, spatial[1]["ref_type"]) if spatial else []
    if spatial and not refs:
        raise RoleError(f"no {spatial[1]['ref_type']} to stand next to")
    positions = {}
    for index, obj in assigned:
        host = None
        if support and (index != support[0]):
            host = _receptacle(objects, support[1]["receptacle"], set())
        elif support and support[1]["rel"] == "on":
            for kind in on_surfaces:
                if kind == support[1]["receptacle"]:
                    continue
                host = _receptacle(objects, kind, set())
                if host:
                    break
        elif support and support[1]["rel"] == "in":
            for kind in on_surfaces:
                host = _receptacle(objects, kind, set())
                if host:
                    break
        else:
            for kind in on_surfaces:
                host = _receptacle(objects, kind, set())
                if host:
                    break
        if host is None:
            raise RoleError("no receptacle for placement")
        base = _shift(_top_center(host), 0.05 * len(positions), 0.0)
        if spatial:
            if index == spatial[0]:
                pos = _place_far(refs, base["y"])
            else:
                pos = _place_near(refs, base["y"])
            if pos is None:
                raise RoleError("no spatial position outside the ambiguity band")
            base = pos
        else:
            base = _shift(base, 0.04 * len(positions), 0.0)
        positions[obj["objectId"]] = base
    return positions


def realize(controller, spec, rng, max_retries, vocab, feas):
    last = ""
    retries = 0
    for _ in range(max_retries):
        seed = rng.randrange(1, 2 ** 31 - 1)
        try:
            return try_once(controller, spec, seed, rng, vocab, feas), retries, ""
        except RoleError as exc:
            retries += 1
            last = str(exc)
    return None, retries, last


def write_summary(path, per_level, lines):
    body = ["# Task generation summary", "", f"Requested {per_level} tasks per level.", ""]
    if lines:
        body.extend(lines)
    else:
        body.append("No quota moves.")
    body.append("")
    path.write_text("\n".join(body) + "\n")


def generate(args, vocab, feas):
    plan = assign_level_quotas(args.per_level, vocab, feas)
    for line in plan["lines"]:
        print(line, flush=True)
    quotas = plan["quotas"]
    rng = random.Random(args.seed)
    controller = make_controller(platform=args.platform, width=args.width, height=args.height)
    tasks = []
    dropped = 0
    drop_notes = Counter()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        for level in (1, 2, 3, 4):
            counts = {room: 0 for room in ROOM_ORDER}
            for room in ROOM_ORDER:
                while counts[room] < quotas[level][room]:
                    spec = sample_spec(rng, level, room, vocab, feas)
                    spec["task_id"] = f"L{level}-{room}-{counts[room]:02d}"
                    task, used, last = realize(controller, spec, rng, args.max_retries, vocab, feas)
                    if task is None:
                        dropped += 1
                        drop_notes[last or "unknown"] += 1
                        print(f"drop {spec['task_id']} after {used} tries: {last}", flush=True)
                        if dropped > args.max_drops:
                            raise SystemExit(f"stopped after {dropped} dropped specs")
                        continue
                    tasks.append(task)
                    counts[room] += 1
                    print(f"ok {task['task_id']} {task['scene']} {task['instruction']}", flush=True)
    finally:
        controller.stop()
    with out.open("w") as handle:
        for task in tasks:
            handle.write(json.dumps(task) + "\n")
    summary = out.with_name(out.stem + "_summary.md")
    write_summary(summary, args.per_level, plan["lines"])
    print(f"wrote {out} ({len(tasks)} tasks)", flush=True)
    if len(tasks) != args.per_level * 4:
        raise SystemExit(f"incomplete: {len(tasks)} tasks, wanted {args.per_level * 4}")


def dry_run(args, vocab, feas):
    rng = random.Random(args.seed)
    for index in range(args.dry_run):
        level = (index % 4) + 1
        room = ROOM_ORDER[(index // 4) % 4]
        spec = sample_spec(rng, level, room, vocab, feas)
        print(json.dumps({
            "level": spec["level"],
            "room": spec["room"],
            "target_type": spec["target_type"],
            "conditions": spec["conditions"],
            "instruction": spec["instruction"],
            "fixed_questions": spec["fixed_questions"],
        }))


def verify(args, vocab):
    from load_task import load_task

    path = Path(args.verify)
    tasks = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not tasks:
        raise SystemExit(f"{path} has no tasks")
    controller = make_controller(scene=tasks[0]["scene"], platform=args.platform, width=args.width, height=args.height)
    try:
        for index, task in enumerate(tasks, start=1):
            load_task(controller, task, vocab)
            print(f"ok {index}/{len(tasks)} {task['task_id']}", flush=True)
    finally:
        controller.stop()


def parse_args():
    parser = argparse.ArgumentParser(description="Generate or verify v2 AI2-THOR conditional search tasks.")
    parser.add_argument("--per-level", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="tasks_v2.jsonl")
    parser.add_argument("--vocab", default=str(Path(__file__).with_name("vocab.yaml")))
    parser.add_argument("--feasibility", default="", help="feasibility.json from the probe. Required except for --dry-run.")
    parser.add_argument("--max-retries", type=int, default=30)
    parser.add_argument("--max-drops", type=int, default=200)
    parser.add_argument("--platform", default=None, help="AI2-THOR platform. Default: CloudRendering.")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--dry-run", type=int, default=0, metavar="N",
                        help="Print N sampled task specs and exit. Does not start AI2-THOR.")
    parser.add_argument("--verify", default="", metavar="FILE",
                        help="Restore every v2 task in FILE and re-check it.")
    return parser.parse_args()


def main():
    args = parse_args()
    vocab = load_named_vocab(args.vocab)
    if args.dry_run:
        feas_path = args.feasibility or str(default_fixture())
        dry_run(args, vocab, load_feasibility(feas_path))
        return
    if args.verify:
        verify(args, vocab)
        return
    if not args.feasibility:
        raise SystemExit("--feasibility is required")
    generate(args, vocab, load_feasibility(args.feasibility))


if __name__ == "__main__":
    main()
