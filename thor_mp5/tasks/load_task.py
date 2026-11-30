"""Restore one v2 task into a running AI2-THOR controller and re-check it.

    from load_task import make_controller, load_task
    controller = make_controller()
    load_task(controller, task)

v1 records are rejected. Roles are the target plus one same-type distractor per
object-level condition. Other same-type instances stay in the scene and must
violate at least one object-level condition. Context (lights) has no distractor.
"""

import os
from pathlib import Path

import yaml

CLOSED_FALLBACK = ("Fridge", "Cabinet", "Drawer", "Microwave", "Box", "Safe")
CONTAINERS = ("Bowl", "Pot", "SinkBasin")
NEAR_M = 0.6
FAR_M = 1.0
MIN_BBOX_PX = 16
START_DISTANCE_M = 2.0
VISIBILITY_M = 1.0
YAWS = (0, 90, 180, 270)

ACTION_PICKUP = "PickupObject"
ACTION_PUT = "PutObject"

# Every controller.step action the task scripts issue, in check order.
STEP_ACTIONS = (
    "InitialRandomSpawn",
    ACTION_PICKUP,
    ACTION_PUT,
    "SetObjectPoses",
    "GetReachablePositions",
    "Teleport",
    "OpenObject",
    "CloseObject",
    "SliceObject",
    "DirtyObject",
    "CleanObject",
    "ToggleObjectOn",
    "ToggleObjectOff",
)

DIM_ORDER = ("state", "support", "spatial", "context")


class RoleError(RuntimeError):
    pass


def make_controller(scene="FloorPlan1", platform=None, width=512, height=512, server_timeout=30):
    """Headless AI2-THOR. Default platform is CloudRendering (override with AI2THOR_PLATFORM)."""
    from ai2thor.controller import Controller

    platform = platform or os.environ.get("AI2THOR_PLATFORM", "CloudRendering")
    return Controller(
        platform=platform,
        scene=scene,
        width=int(width),
        height=int(height),
        fieldOfView=90,
        gridSize=0.25,
        snapToGrid=True,
        rotateStepDegrees=90,
        visibilityDistance=1.5,
        renderDepthImage=False,
        renderInstanceSegmentation=True,
        server_timeout=int(server_timeout),
    )


def reset_scene(controller, scene):
    controller.reset(scene=scene)
    return controller.last_event


def load_vocab(path=None):
    path = Path(path) if path else Path(__file__).with_name("vocab.yaml")
    with open(path) as handle:
        return yaml.safe_load(handle)


def same_type(obj, target_type):
    kind = obj.get("objectType") or ""
    return kind == target_type or kind == f"{target_type}Sliced"


def _by_id(objects):
    return {o["objectId"]: o for o in objects if o.get("objectId")}


def parent_objects(obj, by_id):
    return [by_id[i] for i in (obj.get("parentReceptacles") or []) if i in by_id]


def parent_types(obj, objects):
    by_id = _by_id(objects)
    return [p.get("objectType") for p in parent_objects(obj, by_id)]


def has_parent_type(obj, objects, receptacle_type):
    return receptacle_type in parent_types(obj, objects)


def shut_in_closed(obj, objects, closed_containers):
    by_id = _by_id(objects)
    for parent in parent_objects(obj, by_id):
        if parent.get("objectType") in closed_containers and not parent.get("isOpen"):
            return True
    return False


def on_open_surface(obj, objects, open_surfaces, closed_containers):
    """True when a parent is an open surface and no parent is a shut container."""
    if shut_in_closed(obj, objects, closed_containers):
        return False
    return any(kind in open_surfaces for kind in parent_types(obj, objects))


def horizontal_distance(a, b):
    dx = float(a["x"]) - float(b["x"])
    dz = float(a["z"]) - float(b["z"])
    return (dx * dx + dz * dz) ** 0.5


def spatial_target_ok(distance, max_dist=NEAR_M):
    return distance is not None and float(distance) <= float(max_dist)


def spatial_distractor_ok(distance, far=FAR_M):
    return distance is not None and float(distance) >= float(far)


def spatial_ambiguous(distance, max_dist=NEAR_M, far=FAR_M):
    return distance is not None and float(max_dist) < float(distance) < float(far)


def ref_distances(obj, objects, ref_type):
    refs = [o for o in objects if o.get("objectType") == ref_type]
    if not refs:
        return []
    return [horizontal_distance(obj["position"], ref["position"]) for ref in refs]


def nearest_ref_distance(obj, objects, ref_type):
    dists = ref_distances(obj, objects, ref_type)
    if not dists:
        return None
    return min(dists)


def reject_attribute(conditions):
    for cond in conditions or []:
        if isinstance(cond, dict) and cond.get("dim") == "attribute":
            raise RoleError("attribute conditions are not supported")


def object_conditions(conditions):
    reject_attribute(conditions)
    return [(index, cond) for index, cond in enumerate(conditions) if cond.get("dim") != "context"]


def on_surfaces_for(room, vocab):
    raw = list(vocab["rooms"][room]["open_surfaces"])
    return [name for name in raw if name != "SinkBasin"]


def _support_holds(obj, objects, cond):
    return has_parent_type(obj, objects, cond["receptacle"])


def _support_violation_ok(obj, objects, cond, on_surfaces):
    kinds = parent_types(obj, objects)
    if cond["rel"] == "on":
        if cond["receptacle"] in kinds:
            return False
        return any(kind in on_surfaces and kind != cond["receptacle"] for kind in kinds)
    if cond["rel"] == "in":
        if any(kind in CONTAINERS for kind in kinds):
            return False
        return any(kind in on_surfaces for kind in kinds)
    return False


def condition_holds(obj, objects, cond):
    dim = cond["dim"]
    if dim == "context":
        return True
    if dim == "state":
        return bool(obj.get(cond["field"])) == bool(cond["value"])
    if dim == "support":
        return _support_holds(obj, objects, cond)
    if dim == "attribute":
        raise RoleError("attribute conditions are not supported")
    if dim == "spatial":
        dist = nearest_ref_distance(obj, objects, cond["ref_type"])
        return spatial_target_ok(dist, cond.get("max_dist", NEAR_M))
    raise RoleError(f"unknown condition dim {dim}")


def violation_ok(obj, objects, cond, on_surfaces, far=FAR_M):
    """The distractor breaks this one condition in the way the spec requires."""
    dim = cond["dim"]
    if dim == "state":
        return bool(obj.get(cond["field"])) != bool(cond["value"])
    if dim == "support":
        return _support_violation_ok(obj, objects, cond, on_surfaces)
    if dim == "attribute":
        raise RoleError("attribute conditions are not supported")
    if dim == "spatial":
        dists = ref_distances(obj, objects, cond["ref_type"])
        return bool(dists) and all(spatial_distractor_ok(dist, far) for dist in dists)
    return False


def instances_of(objects, target_type):
    return [obj for obj in objects if same_type(obj, target_type)]


def _require_v2(task):
    if task.get("schema") != "v2":
        raise RoleError("expected a v2 task (schema 'v2'); v1 records are not supported")
    if not isinstance(task.get("conditions"), list):
        raise RoleError("v2 conditions must be a list")


def check_roles(objects, task, vocab=None):
    """Check target, distractors, extras, uniqueness, and the spatial ambiguity band.

    Returns {"target_id", "distractors", "extras"}. Distractors are one per
    object-level condition. Extras are every other same-type instance; each must
    violate at least one of those conditions.
    """
    _require_v2(task)
    vocab = vocab or load_vocab()
    conditions = task["conditions"]
    reject_attribute(conditions)
    target_type = task["target_type"]
    room = task["room"]
    on_surfaces = on_surfaces_for(room, vocab)
    closed = task.get("closed_containers") or list(vocab.get("closed_containers") or CLOSED_FALLBACK)
    far = float(vocab.get("spatial_far_m", FAR_M))
    group = instances_of(objects, target_type)
    wanted = object_conditions(conditions)
    for obj in group:
        if shut_in_closed(obj, objects, closed):
            raise RoleError(f"{obj.get('objectId')} is inside a closed container")

    for cond in conditions:
        if cond.get("dim") != "spatial":
            continue
        for obj in group:
            if any(spatial_ambiguous(dist, cond.get("max_dist", NEAR_M), far) for dist in ref_distances(obj, objects, cond["ref_type"])):
                raise RoleError(f"{obj.get('objectId')} is in the spatial ambiguity band")

    winners = [obj for obj in group if all(condition_holds(obj, objects, cond) for _, cond in wanted)]
    if len(winners) != 1:
        raise RoleError(
            f"{task.get('task_id', target_type)}: {len(winners)} instances satisfy every condition"
        )
    target = winners[0]
    distractors = []
    used = {target.get("objectId")}
    for index, cond in wanted:
        match = None
        for obj in group:
            if obj.get("objectId") in used:
                continue
            others_ok = all(
                condition_holds(obj, objects, other)
                for other_index, other in wanted
                if other_index != index
            )
            if others_ok and violation_ok(obj, objects, cond, on_surfaces, far):
                match = obj
                break
        if match is None:
            raise RoleError(f"no distractor violates only condition {index} ({cond['dim']})")
        used.add(match.get("objectId"))
        distractors.append({"object_id": match.get("objectId"), "violates": index})
    extras = []
    for obj in group:
        if obj.get("objectId") in used:
            continue
        violated = [
            index for index, cond in wanted
            if violation_ok(obj, objects, cond, on_surfaces, far)
        ]
        if not violated:
            raise RoleError(f"{obj.get('objectId')} is an extra that violates no object-level condition")
        extras.append({"object_id": obj.get("objectId"), "violates": violated})
    extras.sort(key=lambda item: item["object_id"])
    if "extras" in task and task["extras"] != extras:
        raise RoleError("recorded extras do not match the scene")

    for cond in conditions:
        if cond.get("dim") == "context" and cond.get("value") == "off":
            switches = [obj for obj in objects if obj.get("objectType") == "LightSwitch"]
            if not switches or any(obj.get("isToggled") for obj in switches):
                raise RoleError("lights are not off")
    return {"target_id": target.get("objectId"), "distractors": distractors, "extras": extras}


def bbox_shorter_side(box):
    cmin, rmin, cmax, rmax = (int(v) for v in box)
    return min(cmax - cmin + 1, rmax - rmin + 1)


def detection_box(event, object_id):
    dets = getattr(event, "instance_detections2D", None) or {}
    try:
        box = dets[object_id]
    except Exception:
        return None
    if not box or len(box) != 4:
        return None
    return box


def visible_enough(event, object_id, min_px=MIN_BBOX_PX):
    obj = _by_id(event.metadata.get("objects") or []).get(object_id)
    if obj is None or not obj.get("visible"):
        return False
    box = detection_box(event, object_id)
    if box is None:
        return False
    return bbox_shorter_side(box) >= int(min_px)


def metadata_visible(event, object_id):
    obj = _by_id(event.metadata.get("objects") or []).get(object_id)
    return bool(obj and obj.get("visible"))


def reachable_positions(controller):
    event = controller.step(action="GetReachablePositions")
    return list(event.metadata.get("actionReturn") or [])


def teleport(controller, position, yaw, horizon=30):
    return controller.step(
        action="Teleport",
        position=position,
        rotation={"x": 0, "y": int(yaw), "z": 0},
        horizon=horizon,
        standing=True,
    )


def pose_record(position, yaw, horizon=30):
    return {
        "position": {"x": float(position["x"]), "y": float(position["y"]), "z": float(position["z"])},
        "rotation": {"x": 0, "y": int(yaw), "z": 0},
        "horizon": int(horizon),
        "standing": True,
    }


def search_pose(controller, rng, positions, accept, max_distance=None, min_distance=None, anchor=None):
    """First reachable pose accepted by `accept(event)`. Distances are horizontal."""
    order = list(positions)
    rng.shuffle(order)
    yaws = list(YAWS)
    for pos in order:
        if anchor is not None and max_distance is not None:
            if horizontal_distance(pos, anchor) > float(max_distance):
                continue
        if anchor is not None and min_distance is not None:
            if horizontal_distance(pos, anchor) < float(min_distance):
                continue
        rng.shuffle(yaws)
        for yaw in yaws:
            event = teleport(controller, pos, yaw)
            if not event.metadata.get("lastActionSuccess", False):
                continue
            if accept(event):
                return pose_record(pos, yaw)
    return None


def object_poses(event):
    """Pose list for SetObjectPoses, taken from the last event's object metadata."""
    poses = []
    for obj in event.metadata.get("objects") or []:
        if not (obj.get("pickupable") or obj.get("moveable")):
            continue
        poses.append({
            "objectName": obj["name"],
            "position": obj["position"],
            "rotation": obj["rotation"],
        })
    return poses


def find_by_name(objects, object_name):
    for obj in objects:
        if obj.get("name") == object_name or obj.get("objectId") == object_name:
            return obj
    return None


def find_by_id(objects, object_id):
    for obj in objects:
        if obj.get("objectId") == object_id:
            return obj
    return None


def receptacle_ids(objects, types):
    return sorted(o["objectId"] for o in objects if o.get("objectType") in types)


def _require(event, what):
    if not event.metadata.get("lastActionSuccess", False):
        message = event.metadata.get("errorMessage") or "action failed"
        raise RuntimeError(f"{what}: {message}")
    return event


def _candidate_ids(task):
    ids = [task["target_id"]]
    ids.extend(item["object_id"] for item in task.get("distractors") or [])
    return ids


def _spatial_ref_visible(event, ref_type, anchor, max_dist):
    objects = event.metadata.get("objects") or []
    for obj in objects:
        if obj.get("objectType") != ref_type:
            continue
        if horizontal_distance(obj["position"], anchor) > float(max_dist):
            continue
        if visible_enough(event, obj["objectId"]):
            return True
    return False


def check_viewpoints(controller, task, vocab=None):
    """Re-teleport to each stored pose and check visibility, bbox, and the start pose."""
    _require_v2(task)
    vocab = vocab or load_vocab()
    min_px = int(vocab.get("min_bbox_px", MIN_BBOX_PX))
    visibility_m = float(vocab.get("visibility_m", VISIBILITY_M))
    start_m = float(vocab.get("start_distance_m", START_DISTANCE_M))
    objects = controller.last_event.metadata["objects"]
    target = find_by_id(objects, task["target_id"])
    if target is None:
        raise RoleError(f"target {task['target_id']} is missing")
    start = task["start_pose"]
    if horizontal_distance(start["position"], target["position"]) < start_m:
        raise RoleError("start pose is closer than 2 m to the target")
    event = teleport(controller, start["position"], start["rotation"]["y"], start.get("horizon", 30))
    _require(event, f"{task.get('task_id')} start Teleport")
    for object_id in _candidate_ids(task):
        if metadata_visible(event, object_id):
            raise RoleError(f"{object_id} is visible from the start pose")

    spatial = next((cond for cond in task["conditions"] if cond.get("dim") == "spatial"), None)
    for object_id, pose in (task.get("candidate_poses") or {}).items():
        obj = find_by_id(controller.last_event.metadata["objects"], object_id)
        if obj is None:
            raise RoleError(f"candidate {object_id} is missing")
        if horizontal_distance(pose["position"], obj["position"]) > visibility_m:
            raise RoleError(f"stored pose for {object_id} is more than 1 m away")
        event = teleport(controller, pose["position"], pose["rotation"]["y"], pose.get("horizon", 30))
        _require(event, f"{task.get('task_id')} candidate Teleport")
        if not visible_enough(event, object_id, min_px):
            raise RoleError(f"{object_id} is not visible enough from its pose")
        if spatial and object_id == task["target_id"]:
            if not _spatial_ref_visible(event, spatial["ref_type"], obj["position"], spatial.get("max_dist", NEAR_M)):
                raise RoleError("the spatial reference is not visible with the target")
    teleport(controller, start["position"], start["rotation"]["y"], start.get("horizon", 30))


def load_task(controller, task, vocab=None):
    """Reset the scene, replay state, restore poses, lights, and the start pose.

    Raises RoleError when the metadata or the stored viewpoints do not match the task.
    """
    _require_v2(task)
    vocab = vocab or load_vocab()
    reject_attribute(task.get("conditions"))
    reset_scene(controller, task["scene"])
    setup = task["setup"]
    spawn = setup.get("spawn")
    if spawn and spawn.get("numDuplicatesOfType"):
        exclude = receptacle_ids(
            controller.last_event.metadata["objects"],
            spawn.get("excludedReceptacleTypes") or list(vocab.get("closed_containers") or CLOSED_FALLBACK),
        )
        event = controller.step(
            action="InitialRandomSpawn",
            randomSeed=int(spawn["randomSeed"]),
            forceVisible=False,
            numPlacementAttempts=int(spawn.get("numPlacementAttempts", 5)),
            placeStationary=True,
            numDuplicatesOfType=list(spawn.get("numDuplicatesOfType") or []),
            excludedReceptacles=exclude,
        )
        _require(event, f"{task['task_id']} InitialRandomSpawn")
    for act in setup.get("state_actions") or []:
        obj = find_by_name(controller.last_event.metadata["objects"], act["objectName"])
        if obj is None:
            raise RuntimeError(f"{task['task_id']}: {act['objectName']} is missing before {act['action']}")
        event = controller.step(action=act["action"], objectId=obj["objectId"], forceAction=True)
        _require(event, f"{task['task_id']} {act['action']}")
    event = controller.step(
        action="SetObjectPoses",
        objectPoses=setup["object_poses"],
        placeStationary=True,
    )
    _require(event, f"{task['task_id']} SetObjectPoses")
    if setup.get("lights_off"):
        for obj in controller.last_event.metadata["objects"]:
            if obj.get("objectType") != "LightSwitch" or not obj.get("isToggled"):
                continue
            event = controller.step(action="ToggleObjectOff", objectId=obj["objectId"], forceAction=True)
            _require(event, f"{task['task_id']} ToggleObjectOff")
    check_roles(controller.last_event.metadata["objects"], task, vocab)
    check_viewpoints(controller, task, vocab)
    return controller.last_event
