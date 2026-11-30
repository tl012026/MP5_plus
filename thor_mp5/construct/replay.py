"""Restore a constructed task and check the saved frame and object roles.

Headless mode is the package's own switch: set THOR_PLATFORM=CloudRendering.
"""

import argparse
import json
import os
import sys
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Replay constructed tasks and compare them to the saved images.")
    parser.add_argument("--check", required=True, metavar="DIR")
    return parser.parse_args(argv)


if __name__ == "__main__" and any(flag in sys.argv for flag in ("-h", "--help")):
    parse_args()


import numpy as np
from PIL import Image

_PKG = Path(__file__).resolve().parents[1] / "make_construct_pkg"
sys.path.insert(0, str(_PKG))
_ARGV = sys.argv[:]
sys.argv = [sys.argv[0]]
import make_construct as mc  # noqa: E402
sys.argv = _ARGV


class _Scene:
    def __init__(self, controller):
        self.c = controller

    @property
    def objs(self):
        return self.c.last_event.metadata["objects"]


def _controller(camera, scene):
    extra = {}
    if os.environ.get("THOR_PLATFORM") == "CloudRendering":
        from ai2thor.platform import CloudRendering
        extra["platform"] = CloudRendering
    from ai2thor.controller import Controller
    return Controller(
        scene=scene,
        width=int(camera["width"]),
        height=int(camera["height"]),
        fieldOfView=int(camera["fov"]),
        gridSize=0.25,
        renderInstanceSegmentation=True,
        server_timeout=60,
        **extra,
    )


def _restart(controller, camera, scene):
    try:
        if controller is not None:
            controller.stop()
    except Exception:
        pass
    return _controller(camera, scene)


def restore(controller, task):
    """Put the scene back to the recorded task, then look from the saved view."""
    controller.reset(scene=task["scene"])
    controller.step("InitialRandomSpawn", **task["spawn"])
    controller.step("SetObjectPoses", objectPoses=task["poses"])
    for oid in task["disabled"]:
        controller.step("DisableObject", objectId=oid)
    for role, oid in task["roles"].items():
        state = task["final_states"][role]
        controller.step(
            "DirtyObject" if state["isDirty"] else "CleanObject",
            objectId=oid,
            forceAction=True,
        )
        if state["isFilledWithLiquid"]:
            controller.step(
                "FillObjectWithLiquid",
                objectId=oid,
                fillLiquid=state["fillLiquid"],
                forceAction=True,
            )
        else:
            controller.step("EmptyLiquidFromObject", objectId=oid, forceAction=True)
    toggle = "ToggleObjectOff" if task["lights"] == "off" else "ToggleObjectOn"
    for switch in task["switches"]:
        controller.step(toggle, objectId=switch, forceAction=True)
    controller.step("Teleport", **task["view"])
    return controller


def _frame_reason(frame, path):
    saved = np.asarray(Image.open(path).convert("RGB"))
    got = np.asarray(frame)
    if got.ndim == 3 and got.shape[-1] == 4:
        got = got[..., :3]
    if got.shape != saved.shape:
        return "frame shape"
    diff = np.abs(got.astype(np.int16) - saved.astype(np.int16))
    if float(diff.mean()) >= 3:
        return "frame mean"
    if float((diff.max(axis=2) > 25).mean()) >= 0.01:
        return "frame pixels"
    return None


def _role_reason(controller, task):
    scene = _Scene(controller)
    by_id = {obj["objectId"]: obj for obj in scene.objs}
    for role, oid in task["roles"].items():
        obj = by_id.get(oid)
        if obj is None:
            return f"{role} missing"
        state = task["final_states"][role]
        for key in ("isDirty", "isFilledWithLiquid", "fillLiquid"):
            if obj.get(key) != state.get(key):
                return f"{role} state"
        spec = task["spec"][role]
        if mc.support_of(scene, obj) != spec["support"]:
            return f"{role} support"
        if task.get("anchor"):
            anchors = [item for item in scene.objs if item["objectType"] == task["anchor"]]
            if not anchors:
                return f"{role} anchor"
            distance = min(mc.gap(obj, anchor) for anchor in anchors)
            near = spec["near"]
            if near and distance > mc.NEAR or (near is False and distance < mc.FAR):
                return f"{role} near"
    return None


def _examine(controller, task, root):
    restore(controller, task)
    reason = _frame_reason(controller.last_event.frame, root / "images" / f"{task['id']}.jpg")
    if reason:
        return reason
    return _role_reason(controller, task)


def check_dir(directory):
    directory = Path(directory)
    tasks = []
    with open(directory / "tasks.jsonl") as handle:
        for line in handle:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    failed = 0
    controller = None
    camera_key = None
    for task in tasks:
        camera = task["camera"]
        key = (camera["width"], camera["height"], camera["fov"])
        reason = None
        try:
            if controller is None or key != camera_key:
                controller = _restart(controller, camera, task["scene"])
                camera_key = key
            reason = _examine(controller, task, directory)
        except (TimeoutError, RuntimeError, ValueError) as exc:
            reason = str(exc)
            try:
                controller = _restart(controller, camera, task["scene"])
                camera_key = key
            except (TimeoutError, RuntimeError, ValueError):
                controller = None
                camera_key = None
        if reason:
            failed += 1
            print(f"REPLAY {task.get('id')} FAIL {reason}", flush=True)
        else:
            print(f"REPLAY {task.get('id')} ok", flush=True)
    print(f"REPLAY total={len(tasks)} failed={failed}", flush=True)
    if controller is not None:
        try:
            controller.stop()
        except Exception:
            pass
    return 1 if failed else 0


def main():
    args = parse_args()
    raise SystemExit(check_dir(args.check))


if __name__ == "__main__":
    main()
