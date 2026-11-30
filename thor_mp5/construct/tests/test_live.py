"""Pure checks for task text, room config, and the shared judge. No simulator."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_general import (
    SCENES,
    anchors_present,
    candidate_types,
    instruction_text,
    legal_combos,
    state_kinds,
    support_kind_available,
    task_text_for,
)
from run_live import FOV, SEE_RANGE, attempt_cap, dropped_record, judge, mark_seen, parse_args


def _obj(name, **flags):
    row = {"objectType": name, "objectId": name + "|1", "pickupable": False}
    row.update(flags)
    return row


def test_attempt_cap_is_the_product():
    args = parse_args([
        "--rooms", "living", "--levels", "3", "--per-room-level", "2",
        "--attempt-mult", "75", "--seed", "1", "--out", "out",
    ])
    assert attempt_cap(args.per_room_level, args.attempt_mult) == 2 * 75
    default = parse_args([
        "--rooms", "living", "--levels", "3", "--per-room-level", "3",
        "--seed", "1", "--out", "out",
    ])
    assert default.attempt_mult == 15
    assert attempt_cap(default.per_room_level, default.attempt_mult) == 3 * 15


def test_scene_ranges():
    assert SCENES["kitchen"] == [f"FloorPlan{i}" for i in range(1, 31)]
    assert SCENES["living"] == [f"FloorPlan{i}" for i in range(201, 231)]
    assert SCENES["bedroom"] == [f"FloorPlan{i}" for i in range(301, 331)]
    assert SCENES["bathroom"] == [f"FloorPlan{i}" for i in range(401, 431)]


def test_candidates_from_metadata():
    mug = _obj("Mug", pickupable=True, dirtyable=True, canFillWithLiquid=True)
    assert candidate_types("kitchen", [mug, _obj("Sofa")]) == ["Mug"]
    lamp = _obj("FloorLamp", pickupable=True, toggleable=True)
    assert candidate_types("living", [lamp, _obj("Painting")]) == ["FloorLamp"]
    assert state_kinds(lamp) == ["on"]
    small = _obj(
        "SoapBar", pickupable=True,
        axisAlignedBoundingBox={"size": {"x": 0.08, "y": 0.04, "z": 0.06}},
    )
    huge = _obj(
        "Bathtub", pickupable=True,
        axisAlignedBoundingBox={"size": {"x": 1.5, "y": 0.5, "z": 0.7}},
    )
    assert candidate_types("bathroom", [small, huge]) == ["SoapBar"]
    assert candidate_types("bedroom", [small]) == []
    living = [_obj("Sofa"), _obj("CoffeeTable"), _obj("Television")]
    assert support_kind_available("living", living)
    assert not support_kind_available("living", [_obj("Sofa")])
    assert anchors_present("living", living, "Mug") == ["Television"]
    assert anchors_present("bathroom", [_obj("SoapBottle"), _obj("Faucet")], "SoapBottle") == ["Faucet"]


def test_legal_combos_keep_filled_dirty_and_drop_support_near():
    combos = legal_combos(3, ["filled", "dirty", "support", "near", "open"])
    assert ["dirty", "filled"] in combos
    assert ["support", "near"] not in combos
    assert ["open", "dirty"] not in combos
    assert legal_combos(1, []) == [[]]
    assert ["open"] in legal_combos(2, ["open", "dirty"])


def test_instruction_for_each_room():
    kitchen = instruction_text(
        "Mug", ["filled", "dirty"], {"filled": True, "dirty": False}, None,
    )
    assert kitchen == "Find the mug that is filled with liquid and is clean."
    assert task_text_for(kitchen) == kitchen + " It must be within about 1.5 meters of you."
    assert instruction_text("FloorLamp", ["on"], {"on": True}, None) == (
        "Find the floor lamp that is turned on."
    )
    assert instruction_text("AlarmClock", [], {}, None) == "Find the alarm clock."
    assert instruction_text(
        "SoapBottle", ["near"], {"near": True}, "Faucet",
    ) == "Find the soap bottle that is next to the faucet."
    assert instruction_text(
        "Pillow", ["support"], {"support": "bed", "support_word": "bed"}, None,
    ) == "Find the pillow that is on the bed."


def test_judge_branches_and_boundaries():
    violates = {"d_dirty": "dirty", "d_open": "open"}
    assert judge({"target": {"px": 100, "dist": 1.5}}, violates, 1) == ("success", None)
    assert judge({"target": {"px": 100, "dist": 1.0}}, violates, 1) == ("success", None)
    assert judge({"target": {"px": 100, "dist": 1.51}}, violates, 1) == ("stop_far", None)
    assert judge({"target": {"px": 99, "dist": 1.0}}, violates, 1) == ("stop_empty", None)
    assert judge({"target": {"px": 100, "dist": 1.51}, "d_dirty": {"px": 99, "dist": 0.2}}, violates, 1) == (
        "stop_far", None,
    )
    outcome, kind = judge(
        {"target": {"px": 100, "dist": 2.0}, "d_dirty": {"px": 100, "dist": 0.4}, "d_open": {"px": 100, "dist": 0.9}},
        violates,
        4,
    )
    assert (outcome, kind) == ("false_stop", "dirty")
    assert judge({"target": {"px": 99, "dist": 0.2}, "d_open": {"px": 100, "dist": 1.2}}, violates, 2) == (
        "false_stop", "open",
    )
    assert judge({"target": {"px": 0, "dist": None}}, violates, 3) == ("stop_empty", None)
    assert judge(None, violates, None) == ("no_stop", None)


def _event(x, z, yaw):
    class Event:
        metadata = {"agent": {"position": {"x": x, "y": 0.0, "z": z}, "rotation": {"y": yaw}}}
    return Event()


def _point(distance, degrees):
    radians = math.radians(degrees)
    return {"x": distance * math.sin(radians), "z": distance * math.cos(radians)}


def test_mark_seen_uses_short_range_and_fov():
    assert SEE_RANGE == 0.75
    assert FOV == 60
    agent = _event(0.0, 0.0, 0.0)
    cases = (
        ((0.7, 20), True),
        ((0.8, 0), False),
        ((0.7, 40), False),
        ((0.2, 180), True),
    )
    for (distance, degrees), expect in cases:
        seen = set()
        mark_seen(seen, [_point(distance, degrees)], agent)
        assert (0 in seen) is expect


def test_dropped_line_keeps_steps_without_frame_paths():
    episode = {
        "id": "L1_001_FloorPlan1",
        "room": "kitchen",
        "scene": "FloorPlan1",
        "level": 1,
        "kinds": [],
        "req": {},
        "anchor": None,
        "type": "Mug",
        "roles": {"target": "Mug|1"},
        "violates": {},
        "instruction": "Find the mug.",
        "task_text": "Find the mug. It must be within about 1.5 meters of you.",
        "start_pose": {"position": {"x": 0, "y": 0, "z": 0}},
        "steps": [{
            "step": 1,
            "frame": "frames/L1_001_FloorPlan1/0001.jpg",
            "agent_pos": {"x": 1.0, "y": 0.9, "z": 2.0},
            "agent_yaw": 30.0,
            "roles": {"target": {"px": 120, "dist": 1.8}},
        }],
        "end_reason": "explored",
        "n_goals": 8,
        "seen_frac": 1.0,
        "no_progress_moves": 2,
        "gt": {"stop_step": 1, "outcome": "success"},
    }
    row = dropped_record(episode)
    assert "frame" not in row["steps"][0]
    assert "frames/" not in json_text(row)
    assert row["steps"] == [{
        "step": 1,
        "agent_pos": {"x": 1.0, "y": 0.9, "z": 2.0},
        "agent_yaw": 30.0,
        "roles": {"target": {"px": 120, "dist": 1.8}},
    }]
    assert row["end_reason"] == "explored"
    assert row["n_goals"] == 8
    assert row["seen_frac"] == 1.0
    assert row["no_progress_moves"] == 2


def test_move_without_progress_marks_the_goal_seen(tmp_path, monkeypatch):
    import numpy
    import run_live

    goal = {"x": 0.0, "y": 0.9, "z": 2.0}
    monkeypatch.setattr(
        run_live, "shortest_corners",
        lambda c, ev, target: [{"x": 0.0, "y": 0.9, "z": 0.0}, goal],
    )

    class Controller:
        def __init__(self):
            self.moves = 0
            self.pos = {"x": 0.0, "y": 0.9, "z": 0.0}
            self.yaw = 0.0

        def step(self, action=None, **kw):
            if action == "Teleport":
                self.pos = {axis: float(kw["position"][axis]) for axis in "xyz"}
                self.yaw = float(kw["rotation"]["y"])
            elif action == "RotateRight":
                self.yaw = (self.yaw + float(kw["degrees"])) % 360.0
            elif action == "RotateLeft":
                self.yaw = (self.yaw - float(kw["degrees"])) % 360.0
            elif action == "MoveAhead":
                self.moves += 1
            frame = numpy.zeros((2, 2, 3), dtype="uint8")
            event = type("Event", (), {})()
            event.frame = frame
            event.instance_masks = {}
            event.metadata = {
                "lastActionSuccess": True,
                "agent": {
                    "position": dict(self.pos),
                    "rotation": {"y": self.yaw},
                },
                "objects": [],
            }
            return event

    controller = Controller()
    sim = type("Sim", (), {"c": controller})()
    task = {"id": "t", "roles": {"target": "Mug|1"}}
    start = {
        "position": {"x": 0.0, "y": 0.9, "z": 0.0},
        "rotation": {"x": 0.0, "y": 0.0, "z": 0.0},
        "horizon": 30,
        "standing": True,
    }
    _rows, reason, n_goals, seen_frac, no_progress = run_live.explore(
        sim, task, [goal], start, tmp_path, 50,
    )
    assert controller.moves == 1
    assert reason == "explored"
    assert n_goals == 1
    assert seen_frac == 1.0
    assert no_progress == 1


def test_grid_steps_reach_a_corner_then_scan(tmp_path, monkeypatch):
    import math
    import numpy
    import run_live

    corner = {"x": 0.0, "y": 0.9, "z": 1.0}
    monkeypatch.setattr(
        run_live, "shortest_corners",
        lambda c, ev, target: [{"x": 0.0, "y": 0.9, "z": 0.0}, corner],
    )

    class Controller:
        def __init__(self):
            self.actions = []
            self.pos = {"x": 0.0, "y": 0.9, "z": 0.0}
            self.yaw = 0.0

        def step(self, action=None, **kw):
            self.actions.append((action, kw.get("moveMagnitude")))
            if action == "Teleport":
                self.pos = {axis: float(kw["position"][axis]) for axis in "xyz"}
                self.yaw = float(kw["rotation"]["y"])
            elif action == "RotateRight":
                self.yaw = (self.yaw + float(kw["degrees"])) % 360.0
            elif action == "RotateLeft":
                self.yaw = (self.yaw - float(kw["degrees"])) % 360.0
            elif action == "MoveAhead":
                yaw = math.radians(self.yaw)
                self.pos["x"] += 0.25 * math.sin(yaw)
                self.pos["z"] += 0.25 * math.cos(yaw)
            frame = numpy.zeros((2, 2, 3), dtype="uint8")
            event = type("Event", (), {})()
            event.frame = frame
            event.instance_masks = {}
            event.metadata = {
                "lastActionSuccess": True,
                "agent": {"position": dict(self.pos), "rotation": {"y": self.yaw}},
                "objects": [],
            }
            return event

    controller = Controller()
    sim = type("Sim", (), {"c": controller})()
    start = {
        "position": {"x": 0.0, "y": 0.9, "z": 0.0},
        "rotation": {"x": 0.0, "y": 0.0, "z": 0.0},
        "horizon": 30,
        "standing": True,
    }
    _rows, reason, _n_goals, _seen_frac, no_progress = run_live.explore(
        sim, {"id": "t", "roles": {"target": "Mug|1"}}, [corner], start, tmp_path, 50,
    )
    moves = [magnitude for action, magnitude in controller.actions if action == "MoveAhead"]
    assert moves == [0.25, 0.25, 0.25, 0.25]
    assert no_progress == 0
    assert reason == "explored"
    move_at = [i for i, (action, _magnitude) in enumerate(controller.actions) if action == "MoveAhead"]
    after = [action for action, _magnitude in controller.actions[move_at[-1] + 1:]]
    assert after == ["RotateRight"] * 6


def json_text(row):
    import json
    return json.dumps(row)
