"""Pure checks for task text, room config, and the shared judge. No simulator."""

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
from run_live import judge


def _obj(name, **flags):
    row = {"objectType": name, "objectId": name + "|1", "pickupable": False}
    row.update(flags)
    return row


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
