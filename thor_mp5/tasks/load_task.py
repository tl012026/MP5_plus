"""Load one v3 episode into AI2-THOR and check it against the scene metadata.

Objects stay where the scene put them. The only changes are a state action on the
target and the room lights.
"""

import os
from pathlib import Path

import yaml

CLOSED_FALLBACK = ("Fridge", "Cabinet", "Drawer", "Microwave", "Box", "Safe")
CONTAINERS = ("Bowl", "Pot", "SinkBasin")
NEAR_M = 0.6
FAR_M = 1.0
START_DISTANCE_M = 2.0
VISIBILITY_M = 1.0
YAWS = (0, 90, 180, 270)

DIM_ORDER = ("state", "support", "spatial", "context")

ACTION_EFFECT = {
    "OpenObject": ("isOpen", True),
    "CloseObject": ("isOpen", False),
    "SliceObject": ("isSliced", True),
    "DirtyObject": ("isDirty", True),
    "CleanObject": ("isDirty", False),
    "ToggleObjectOn": ("isToggled", True),
    "ToggleObjectOff": ("isToggled", False),
}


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


def on_surfaces_for(room, vocab):
    raw = list(vocab["rooms"][room]["open_surfaces"])
    return [name for name in raw if name != "SinkBasin"]


def condition_holds(obj, objects, cond, lights_off=False):
    dim = cond["dim"]
    if dim == "context":
        return bool(lights_off) == (cond.get("value") == "off")
    if dim == "state":
        return bool(obj.get(cond["field"])) == bool(cond["value"])
    if dim == "support":
        return has_parent_type(obj, objects, cond["receptacle"])
    if dim == "attribute":
        raise RoleError("attribute conditions are not supported")
    if dim == "spatial":
        dist = nearest_ref_distance(obj, objects, cond["ref_type"])
        return spatial_target_ok(dist, cond.get("max_dist", NEAR_M))
    raise RoleError(f"unknown condition dim {dim}")


def violation_indices(obj, objects, conditions, lights_off):
    return [
        index for index, cond in enumerate(conditions)
        if not condition_holds(obj, objects, cond, lights_off)
    ]


def require_v3(episode):
    if episode.get("schema") != "v3":
        raise RoleError("expected a v3 episode")
    if not isinstance(episode.get("conditions"), list):
        raise RoleError("v3 conditions must be a list")


def project_target(objects, episode):
    """Copy metadata and apply the target's state actions. Lights are a flag."""
    target_id = episode["target_id"]
    actions = episode["setup"]["state_actions"]
    projected = []
    for obj in objects:
        obj = dict(obj)
        if obj.get("objectId") == target_id:
            for act in actions:
                if act.get("objectName") not in (obj.get("name"), obj.get("objectId")):
                    continue
                field, value = ACTION_EFFECT[act["action"]]
                obj[field] = value
        projected.append(obj)
    return projected


def _group(objects, target_type, vocab):
    closed = list(vocab.get("closed_containers") or CLOSED_FALLBACK)
    return [
        obj for obj in objects
        if same_type(obj, target_type) and not shut_in_closed(obj, objects, closed)
    ]


def assess(objects, episode, vocab):
    """Check one episode. Returns the others list the record must store.

    A positive episode is satisfied by the target only. A negative episode is
    satisfied by nobody, and the target fails exactly the recorded condition.
    Every other same-type instance violates at least one condition.
    """
    require_v3(episode)
    lights_off = bool(episode["setup"]["lights_off"])
    conditions = episode["conditions"]
    target = next(obj for obj in objects if obj.get("objectId") == episode["target_id"])
    group = _group(objects, episode["target_type"], vocab)
    polarity = episode["polarity"]
    failed = violation_indices(target, objects, conditions, lights_off)
    if polarity == "pos":
        if failed:
            raise RoleError("positive target fails a condition")
    elif polarity == "neg":
        violated = episode["violated"]
        if failed != [violated]:
            raise RoleError("negative target must fail exactly the chosen condition")
    else:
        raise RoleError(f"unknown polarity {polarity}")
    others = []
    for obj in group:
        if obj.get("objectId") == target.get("objectId"):
            continue
        indices = violation_indices(obj, objects, conditions, lights_off)
        if not indices:
            raise RoleError(f"{obj.get('objectId')} satisfies the episode")
        others.append({"object_id": obj.get("objectId"), "violates": indices})
    others.sort(key=lambda item: item["object_id"])
    if episode.get("others") is not None and episode["others"] != others:
        raise RoleError("recorded others do not match the scene")
    if polarity == "neg":
        winners = [
            obj for obj in group
            if not violation_indices(obj, objects, conditions, lights_off)
        ]
        if winners:
            raise RoleError("negative episode is satisfied")
    return others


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


def _require(event, what):
    if not event.metadata.get("lastActionSuccess", False):
        message = event.metadata.get("errorMessage") or "action failed"
        raise RuntimeError(f"{what}: {message}")
    return event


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


def pose_record(position, yaw=0, horizon=30):
    return {
        "position": {"x": float(position["x"]), "y": float(position["y"]), "z": float(position["z"])},
        "rotation": {"x": 0, "y": int(yaw), "z": 0},
        "horizon": int(horizon),
        "standing": True,
    }


def _set_lights(controller, lights_off):
    for obj in list(controller.last_event.metadata["objects"]):
        if obj.get("objectType") != "LightSwitch":
            continue
        is_on = bool(obj.get("isToggled"))
        if lights_off and is_on:
            event = controller.step(action="ToggleObjectOff", objectId=obj["objectId"], forceAction=True)
            _require(event, "ToggleObjectOff")
        if not lights_off and not is_on:
            event = controller.step(action="ToggleObjectOn", objectId=obj["objectId"], forceAction=True)
            _require(event, "ToggleObjectOn")


def load_task(controller, episode, vocab=None):
    """Reset the scene, apply the target state and the lights, then re-check."""
    require_v3(episode)
    vocab = vocab or load_vocab()
    reset_scene(controller, episode["scene"])
    for act in episode["setup"]["state_actions"]:
        obj = find_by_name(controller.last_event.metadata["objects"], act["objectName"])
        if obj is None:
            raise RuntimeError(f"{episode.get('pair_id')}: {act['objectName']} is missing")
        event = controller.step(action=act["action"], objectId=obj["objectId"], forceAction=True)
        _require(event, act["action"])
    _set_lights(controller, episode["setup"]["lights_off"])
    assess(controller.last_event.metadata["objects"], episode, vocab)
    return controller.last_event
