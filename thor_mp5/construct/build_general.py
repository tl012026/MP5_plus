"""Conditional-target tasks for kitchen, living room, bedroom, and bathroom.

The acceptance check follows the package view finder. Callers keep a task only
when find_view returns a frame; that frame is not reused afterwards.
"""

import itertools
import math
import re
import sys
from pathlib import Path

KITCHEN_TYPES = ("Mug", "Cup", "Bowl")
KIND_ORDER = ("open", "on", "dirty", "filled", "support", "near")
NEAR = 0.20
FAR = 0.70
FLIP_MIN = 0.04
PARENT_PX = 400
VIEW_PX = 1500

SCENES = {
    "kitchen": [f"FloorPlan{i}" for i in range(1, 31)],
    "living": [f"FloorPlan{i}" for i in range(201, 231)],
    "bedroom": [f"FloorPlan{i}" for i in range(301, 331)],
    "bathroom": [f"FloorPlan{i}" for i in range(401, 431)],
}

# key, receptacle types, fixed phrase word (None = use the chosen type's word)
SUPPORT = {
    "kitchen": (
        ("counter", ("CounterTop",), "counter"),
        ("sink", ("SinkBasin", "Sink"), "sink"),
    ),
    "living": (
        ("sofa", ("Sofa",), "sofa"),
        ("table", ("CoffeeTable", "SideTable", "DiningTable", "TVStand"), None),
    ),
    "bedroom": (
        ("bed", ("Bed",), "bed"),
        ("desk", ("Desk", "Dresser", "SideTable"), None),
    ),
    "bathroom": (
        ("counter", ("CounterTop",), "counter"),
        ("fixture", ("Toilet", "Shelf"), None),
    ),
}

ANCHORS = {
    "kitchen": ("Toaster", "CoffeeMachine", "Microwave", "StoveBurner"),
    "living": ("Television", "FloorLamp", "HousePlant"),
    "bedroom": ("DeskLamp", "AlarmClock", "FloorLamp"),
    "bathroom": ("Toilet", "Faucet", "SoapBottle"),
}

_MC = None


def load_package():
    global _MC
    if _MC is not None:
        return _MC
    pkg = Path(__file__).resolve().parents[1] / "make_construct_pkg"
    sys.path.insert(0, str(pkg))
    saved = sys.argv[:]
    sys.argv = [sys.argv[0]]
    import make_construct as mc
    sys.argv = saved
    _MC = mc
    return mc


def type_word(name):
    text = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", str(name))
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    return text.lower()


def state_kinds(obj):
    found = []
    if obj.get("openable") and obj.get("pickupable"):
        found.append("open")
    if obj.get("toggleable") and obj.get("pickupable"):
        found.append("on")
    if obj.get("dirtyable"):
        found.append("dirty")
    if obj.get("canFillWithLiquid"):
        found.append("filled")
    return found


def _aabb_side(obj):
    size = (obj.get("axisAlignedBoundingBox") or {}).get("size") or {}
    if not size:
        return None
    return max(float(size.get("x", 0)), float(size.get("y", 0)), float(size.get("z", 0)))


def candidate_types(room, objects):
    if room == "kitchen":
        present = {obj["objectType"] for obj in objects}
        return [name for name in KITCHEN_TYPES if name in present]
    found = []
    seen = set()
    for obj in objects:
        name = obj.get("objectType")
        if not name or name in seen or not obj.get("pickupable"):
            continue
        if state_kinds(obj) or (room == "bathroom" and _aabb_side(obj) is not None and 0.05 <= _aabb_side(obj) <= 0.4):
            seen.add(name)
            found.append(name)
    return found


def _support_row(room, key):
    for row in SUPPORT[room]:
        if row[0] == key:
            return row
    raise KeyError(key)


def support_classes_present(room, objects):
    present = {obj.get("objectType") for obj in objects}
    return [key for key, names, _word in SUPPORT[room] if present & set(names)]


def support_kind_available(room, objects):
    return len(support_classes_present(room, objects)) >= 2


def anchors_present(room, objects, target_type):
    present = {obj.get("objectType") for obj in objects}
    return [name for name in ANCHORS[room] if name in present and name != target_type]


def legal_combos(level, available):
    avail = [kind for kind in KIND_ORDER if kind in set(available)]
    if int(level) == 1:
        return [[]]
    need = int(level) - 1
    if need < 1 or need > len(avail):
        return []
    combos = []
    for combo in itertools.combinations(avail, need):
        chosen = set(combo)
        if "support" in chosen and "near" in chosen:
            continue
        states = chosen & {"open", "on", "dirty", "filled"}
        if ("open" in states or "on" in states) and len(states) > 1:
            continue
        combos.append(list(combo))
    return combos


def phrase_parts(kinds, req, anchor):
    parts = []
    for kind in kinds or []:
        if kind == "filled":
            parts.append("is filled with liquid" if req[kind] else "is empty")
        elif kind == "dirty":
            parts.append("is dirty" if req[kind] else "is clean")
        elif kind == "open":
            parts.append("is open" if req[kind] else "is closed")
        elif kind == "on":
            parts.append("is turned on" if req[kind] else "is turned off")
        elif kind == "support":
            if req.get("support") == "sink":
                parts.append("is in the sink")
            else:
                parts.append("is on the " + req["support_word"])
        elif kind == "near":
            parts.append("is next to the " + type_word(anchor))
    return parts


def joined_phrases(parts):
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    glue = ", and " if len(parts) > 2 else " and "
    return ", ".join(parts[:-1]) + glue + parts[-1]


def instruction_text(type_name, kinds, req, anchor):
    obj = joined_phrases(phrase_parts(kinds, req, anchor))
    text = "Find the " + type_word(type_name)
    if obj:
        text += " that " + obj
    return text + "."


def task_text_for(instruction):
    return instruction + " It must be within about 1.5 meters of you."


def _types_present(objects, names):
    present = {obj.get("objectType") for obj in objects}
    return [name for name in names if name in present]


def _assignment(room, objects, class_key, rng, narrow):
    _key, names, fixed = _support_row(room, class_key)
    present = _types_present(objects, names)
    if not present:
        return None
    if fixed or not narrow:
        word = fixed or type_word(present[0])
        return {"key": class_key, "types": present, "word": word}
    chosen = rng.choice(present)
    return {"key": class_key, "types": [chosen], "word": type_word(chosen)}


def _parent_types(sim, obj):
    by_id = {item["objectId"]: item for item in sim.objs}
    return [by_id[pid]["objectType"] for pid in (obj.get("parentReceptacles") or []) if pid in by_id]


def _support_key(room, parent_types):
    for key, names, _word in SUPPORT[room]:
        if any(name in names for name in parent_types):
            return key
    return "other"


def _spawn_points(sim, type_names):
    points = []
    wanted = set(type_names)
    for obj in sim.objs:
        if obj["objectType"] not in wanted:
            continue
        got = sim.step(
            "GetSpawnCoordinatesAboveReceptacle", objectId=obj["objectId"], anywhere=True,
        ).metadata.get("actionReturn") or []
        points.extend(got)
    return points


def _apply_states(sim, oid, spec, rng):
    if "dirty" in spec:
        sim.step("DirtyObject" if spec["dirty"] else "CleanObject", objectId=oid, forceAction=True)
    if "filled" in spec:
        if spec["filled"]:
            sim.step(
                "FillObjectWithLiquid", objectId=oid,
                fillLiquid=rng.choice(("water", "coffee")), forceAction=True,
            )
        else:
            sim.step("EmptyLiquidFromObject", objectId=oid, forceAction=True)
    if "open" in spec:
        sim.step("OpenObject" if spec["open"] else "CloseObject", objectId=oid, forceAction=True)
    if "on" in spec:
        sim.step("ToggleObjectOn" if spec["on"] else "ToggleObjectOff", objectId=oid, forceAction=True)


def _state_ok(obj, spec):
    if "dirty" in spec and obj.get("isDirty") != spec["dirty"]:
        return False
    if "filled" in spec and obj.get("isFilledWithLiquid") != spec["filled"]:
        return False
    if "open" in spec and obj.get("isOpen") != spec["open"]:
        return False
    if "on" in spec and obj.get("isToggled") != spec["on"]:
        return False
    return True


def build(sim, room, scene, level, rng):
    """Return (task, reason). reason is 'ok' when the task was built."""
    mc = load_package()
    level = int(level)
    sim.c.reset(scene=scene)
    if room == "kitchen":
        ttype = rng.choice(KITCHEN_TYPES)
    else:
        options = candidate_types(room, sim.objs)
        if not options:
            return None, "no_type"
        ttype = rng.choice(options)
    sim.step(
        "InitialRandomSpawn", randomSeed=rng.randrange(10 ** 6), forceVisible=True,
        placeStationary=True, numPlacementAttempts=10,
        numDuplicatesOfType=[{"objectType": ttype, "count": level + 1}],
    )
    inst = [obj["objectId"] for obj in sim.objs if obj["objectType"] == ttype]
    if len(inst) < level:
        return None, f"only_{len(inst)}_{ttype}"
    use, extra = inst[:level], inst[level:]
    for oid in extra:
        sim.step("DisableObject", objectId=oid)
    flags = state_kinds(sim.get(use[0]))
    available = set(flags)
    classes = support_classes_present(room, sim.objs)
    if support_kind_available(room, sim.objs):
        available.add("support")
    anchor_names = anchors_present(room, sim.objs, ttype)
    if anchor_names:
        available.add("near")
    combos = legal_combos(level, available)
    if not combos:
        return None, "no_combo"
    if not classes:
        return None, "no_support"
    kinds = list(rng.choice(combos))
    if "support" in kinds:
        order = classes[:]
        rng.shuffle(order)
        target_key, other_key = order[0], order[1]
    else:
        target_key, other_key = classes[0], None
    target_place = _assignment(room, sim.objs, target_key, rng, narrow=True)
    if target_place is None:
        return None, "no_support"
    other_place = _assignment(room, sim.objs, other_key, rng, narrow=False) if other_key else None
    anchor = rng.choice(anchor_names) if "near" in kinds else None
    anchor_obj = next((obj for obj in sim.objs if obj["objectType"] == anchor), None) if anchor else None
    req = {}
    if "open" in kinds:
        req["open"] = rng.random() < 0.5
    if "on" in kinds:
        req["on"] = rng.random() < 0.5
    if "dirty" in kinds:
        req["dirty"] = rng.random() < 0.5
    if "filled" in kinds:
        req["filled"] = rng.random() < 0.5
    if "support" in kinds:
        req["support"] = target_place["key"]
        req["support_word"] = target_place["word"]
    if "near" in kinds:
        req["near"] = True
    base = {"support_key": target_place["key"], "support_types": list(target_place["types"]), "near": True if "near" in kinds else None}
    for flag, field in (("open", "open"), ("on", "on"), ("dirty", "dirty"), ("filled", "filled")):
        if flag in flags:
            base[field] = req[field] if flag in kinds else (rng.random() < 0.5)
    roles = ["target"] + [f"d_{kind}" for kind in kinds]
    spec = {"target": dict(base)}
    for kind in kinds:
        flipped = dict(base)
        if kind == "support" and other_place is not None:
            flipped["support_key"] = other_place["key"]
            flipped["support_types"] = list(other_place["types"])
        elif kind == "near":
            flipped["near"] = False
        elif kind in flipped:
            flipped[kind] = not flipped[kind]
        spec[f"d_{kind}"] = flipped
    if anchor_obj:
        center = anchor_obj["position"]
    else:
        pool = _spawn_points(sim, target_place["types"])
        if not pool:
            return None, "no_support_points"
        center = rng.choice(pool)
    placed = {}
    role_ids = {}
    for role, oid in zip(roles, use):
        info = spec[role]
        pool = _spawn_points(sim, info["support_types"])
        if info["near"] is True:
            pool = [point for point in pool if 0.12 <= mc.hdist(point, center) <= 0.45]
        elif info["near"] is False:
            pool = [point for point in pool if 0.9 <= mc.hdist(point, center) <= 1.6]
        else:
            pool = [point for point in pool if mc.hdist(point, center) <= 0.9]
        pool = [point for point in pool if all(mc.hdist(point, other) >= 0.25 for other in placed.values())]
        rng.shuffle(pool)
        landed = False
        for point in pool[:40]:
            if sim.step("PlaceObjectAtPoint", objectId=oid, position=point).metadata["lastActionSuccess"]:
                placed[role] = sim.get(oid)["position"]
                landed = True
                break
        if not landed:
            return None, f"place_failed_{role}"
        role_ids[role] = oid
    for role, oid in role_ids.items():
        _apply_states(sim, oid, spec[role], rng)
    sim.step("Pass")
    for role, oid in role_ids.items():
        obj = sim.get(oid)
        info = spec[role]
        if not _state_ok(obj, info):
            return None, "state_mismatch"
        if _support_key(room, _parent_types(sim, obj)) != info["support_key"]:
            return None, f"support_mismatch_{role}"
        if info["support_types"] and not any(name in info["support_types"] for name in _parent_types(sim, obj)):
            return None, f"support_mismatch_{role}"
        if anchor and info["near"] is not None:
            gaps = [mc.gap(obj, other) for other in sim.objs if other["objectType"] == anchor]
            if not gaps:
                return None, f"near_mismatch_{role}"
            distance = min(gaps)
            if info["near"] and distance > NEAR:
                return None, f"near_mismatch_{role}"
            if info["near"] is False and distance < FAR:
                return None, f"near_mismatch_{role}"
    violates = {role: role.split("_", 1)[1] for role in roles if role != "target"}
    instruction = instruction_text(ttype, kinds, req, anchor)
    task = {
        "room": room,
        "scene": scene,
        "level": level,
        "type": ttype,
        "kinds": kinds,
        "req": req,
        "anchor": anchor,
        "roles": role_ids,
        "violates": violates,
        "spec": spec,
        "instruction": instruction,
        "task_text": task_text_for(instruction),
    }
    return task, "ok"


def _flip(sim, oid, kind, view):
    import numpy as np
    obj = sim.get(oid)
    if kind == "dirty":
        first, second = ("CleanObject", "DirtyObject") if obj.get("isDirty") else ("DirtyObject", "CleanObject")
        sim.step(first, objectId=oid, forceAction=True)
        image = sim.step("Teleport", **view).frame.copy()
        sim.step(second, objectId=oid, forceAction=True)
    elif kind == "filled":
        liquid = obj.get("fillLiquid") or "water"
        if obj.get("isFilledWithLiquid"):
            sim.step("EmptyLiquidFromObject", objectId=oid, forceAction=True)
            image = sim.step("Teleport", **view).frame.copy()
            sim.step("FillObjectWithLiquid", objectId=oid, fillLiquid=liquid, forceAction=True)
        else:
            sim.step("FillObjectWithLiquid", objectId=oid, fillLiquid="water", forceAction=True)
            image = sim.step("Teleport", **view).frame.copy()
            sim.step("EmptyLiquidFromObject", objectId=oid, forceAction=True)
    elif kind == "open":
        first, second = ("CloseObject", "OpenObject") if obj.get("isOpen") else ("OpenObject", "CloseObject")
        sim.step(first, objectId=oid, forceAction=True)
        image = sim.step("Teleport", **view).frame.copy()
        sim.step(second, objectId=oid, forceAction=True)
    else:
        first, second = ("ToggleObjectOff", "ToggleObjectOn") if obj.get("isToggled") else ("ToggleObjectOn", "ToggleObjectOff")
        sim.step(first, objectId=oid, forceAction=True)
        image = sim.step("Teleport", **view).frame.copy()
        sim.step(second, objectId=oid, forceAction=True)
    return image


def find_view(sim, task, rng):
    """Package visibility check. Returns the view frame, or None."""
    import numpy as np
    mc = load_package()
    width, height = mc.W, mc.H
    roles = task["roles"]
    positions = [sim.get(oid)["position"] for oid in roles.values()]
    if task.get("anchor"):
        positions.append(next(obj["position"] for obj in sim.objs if obj["objectType"] == task["anchor"]))
    center = {axis: float(np.mean([point[axis] for point in positions])) for axis in "xyz"}
    reachable = sim.step("GetReachablePositions").metadata["actionReturn"]
    candidates = [point for point in reachable if 0.6 <= mc.hdist(point, center) <= 1.8]
    candidates.sort(key=lambda point: mc.hdist(point, center) + rng.random() * 0.4)
    for point in candidates[:25]:
        distance = mc.hdist(point, center)
        yaw = math.degrees(math.atan2(center["x"] - point["x"], center["z"] - point["z"]))
        horizon = max(0, min(60, math.degrees(math.atan2(1.576 - center["y"], distance))))
        view = dict(position=point, rotation=dict(x=0, y=yaw, z=0), horizon=horizon, standing=True)
        event = sim.step("Teleport", **view)
        if not event.metadata["lastActionSuccess"]:
            continue
        masks = event.instance_masks or {}
        boxes = {}
        ok = True
        for role, oid in roles.items():
            mask = masks.get(oid)
            if mask is None or int(mask.sum()) < VIEW_PX:
                ok = False
                break
            ys, xs = np.nonzero(mask)
            box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
            if not (box[0] > 2 and box[1] > 2 and box[2] < width - 3 and box[3] < height - 3):
                ok = False
                break
            boxes[role] = box
        if not ok:
            continue
        values = list(boxes.values())
        if any(mc.iou(a, b) > 0.05 for a, b in itertools.combinations(values, 2)):
            continue
        by_type = {}
        for oid, mask in masks.items():
            matched = next((obj for obj in sim.objs if obj["objectId"] == oid), None)
            if matched:
                by_type[matched["objectType"]] = by_type.get(matched["objectType"], 0) + int(mask.sum())
        if task.get("anchor") and by_type.get(task["anchor"], 0) < PARENT_PX:
            continue
        for role, oid in roles.items():
            obj = sim.get(oid)
            parent_ids = obj.get("parentReceptacles") or []
            parent = next((pid for pid in parent_ids if int((masks.get(pid).sum() if masks.get(pid) is not None else 0)) >= PARENT_PX), None)
            if parent is None:
                ok = False
                break
            if "support" in task["kinds"]:
                parent_type = next(item["objectType"] for item in sim.objs if item["objectId"] == parent)
                if parent_type not in task["spec"][role]["support_types"]:
                    ok = False
                    break
                parent_mask = masks.get(parent)
                role_mask = masks[oid]
                hits = total = 0
                x1, _y1, x2, _y2 = boxes[role]
                for column in range(x1, x2 + 1, 2):
                    rows = np.nonzero(role_mask[:, column])[0]
                    if len(rows) == 0 or rows.max() + 6 >= height:
                        continue
                    total += 1
                    hits += bool(parent_mask is not None and parent_mask[rows.max() + 6, column])
                if total == 0 or hits / total < 0.5:
                    ok = False
                    break
        if not ok:
            continue
        base = event.frame.copy()
        for kind in task["kinds"]:
            if kind not in ("open", "on", "dirty", "filled"):
                continue
            fractions = []
            for oid in roles.values():
                other = _flip(sim, oid, kind, view)
                sim.step("Teleport", **view)
                changed = np.abs(base.astype(int) - other.astype(int)).max(axis=2) > 25
                mask = masks[oid]
                fractions.append(float(changed[mask].mean()) if int(mask.sum()) else 0.0)
            if min(fractions) < FLIP_MIN:
                ok = False
                break
        if not ok:
            continue
        event = sim.step("Teleport", **view)
        if np.abs(event.frame.astype(int) - base.astype(int)).max(axis=2).__gt__(25).mean() > 0.002:
            continue
        return base
    return None
