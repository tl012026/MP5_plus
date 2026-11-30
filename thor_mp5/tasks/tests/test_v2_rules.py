"""Offline checks for v2 sampling, spatial bounds, distractors, and wording."""

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import copy

import pytest

from generate_tasks import (  # noqa: E402
    ROOM_ORDER,
    assign_level_quotas,
    load_feasibility,
    load_named_vocab,
    room_can_fill,
    phrase,
    render_instruction,
    render_questions,
    sample_spec,
    spec_obeys_level,
)
from load_task import (  # noqa: E402
    RoleError,
    check_roles,
    object_poses,
    spatial_ambiguous,
    spatial_distractor_ok,
    spatial_target_ok,
)

VOCAB = load_named_vocab(ROOT / "vocab.yaml")
FEAS = load_feasibility(ROOT / "tests" / "fixtures" / "feasibility_fixture.json")


def test_level_sampler_obeys_the_table():
    for seed in range(1000):
        for level in (1, 2, 3, 4):
            room = ROOM_ORDER[seed % 4]
            if not room_can_fill(level, room, VOCAB, FEAS):
                with pytest.raises(RuntimeError):
                    sample_spec(random.Random(seed + level * 10007), level, room, VOCAB, FEAS)
                continue
            spec = sample_spec(random.Random(seed + level * 10007), level, room, VOCAB, FEAS)
            assert spec_obeys_level(spec), spec
            assert all(cond["dim"] != "attribute" for cond in spec["conditions"])
            assert spec["instruction"] == render_instruction(spec["target_type"], spec["conditions"])
            assert spec["fixed_questions"] == render_questions(spec["target_type"], spec["conditions"])
            assert len(spec["fixed_questions"]) == len(spec["conditions"])
            dims = [cond["dim"] for cond in spec["conditions"]]
            assert len(dims) == len(set(dims))
            assert sum(dim == "support" for dim in dims) <= 1
            if "context" in dims:
                assert dims[-1] == "context"


def test_spatial_boundaries():
    assert spatial_target_ok(0.60)
    assert not spatial_target_ok(0.61)
    assert spatial_distractor_ok(1.00)
    assert not spatial_distractor_ok(0.99)
    assert spatial_ambiguous(0.8)
    assert not spatial_ambiguous(0.60)
    assert not spatial_ambiguous(1.00)
    assert spatial_target_ok(0)
    assert not spatial_ambiguous(0)

    objects = _world()
    far = next(obj for obj in objects if obj["objectId"] == "lap-far")
    far["position"] = {"x": 0.8, "y": 1, "z": 0}
    try:
        check_roles(objects, _task(), VOCAB)
    except RoleError as exc:
        assert "ambiguity" in str(exc)
    else:
        raise AssertionError("an instance at 0.8 m must reject the layout")


def test_distractor_violates_exactly_one_condition():
    labeled = check_roles(_world(), _task(), VOCAB)
    assert labeled["target_id"] == "lap-target"
    assert sorted(item["violates"] for item in labeled["distractors"]) == [0, 1, 2]

    broken = _world()
    state = next(obj for obj in broken if obj["objectId"] == "lap-state")
    state["parentReceptacles"] = ["shelf"]
    try:
        check_roles(broken, _task(), VOCAB)
    except RoleError:
        pass
    else:
        raise AssertionError("a distractor that breaks two conditions must be rejected")

    extra = _world()
    clone = dict(next(obj for obj in extra if obj["objectId"] == "lap-target"))
    clone["objectId"] = "lap-extra"
    clone["name"] = "lap-extra"
    clone["position"] = {"x": 0.2, "y": 1, "z": 0}
    extra.append(clone)
    try:
        check_roles(extra, _task(), VOCAB)
    except RoleError as exc:
        assert "satisfy every condition" in str(exc)
    else:
        raise AssertionError("a second instance that satisfies every condition must fail uniqueness")


def test_extras_must_violate_a_condition():
    satisfying = _world()
    clone = dict(next(obj for obj in satisfying if obj["objectId"] == "lap-target"))
    clone["objectId"] = "lap-extra"
    clone["name"] = "lap-extra"
    clone["position"] = {"x": 0.2, "y": 1, "z": 0}
    satisfying.append(clone)
    try:
        check_roles(satisfying, _task(), VOCAB)
    except RoleError as exc:
        assert "satisfy every condition" in str(exc)
    else:
        raise AssertionError("an extra that satisfies every condition must be rejected")

    two = _world()
    two.append(_laptop("lap-extra", 0.2, 0.0, "shelf", False))
    labeled = check_roles(two, _task(), VOCAB)
    assert [item["violates"] for item in labeled["distractors"]] == [0, 1, 2]
    assert labeled["extras"] == [{"object_id": "lap-extra", "violates": [0, 1]}]

    band = _world()
    band.append(_laptop("lap-band", 0.8, 0.0, "desk", True))
    try:
        check_roles(band, _task(), VOCAB)
    except RoleError as exc:
        assert "ambiguity" in str(exc)
    else:
        raise AssertionError("an extra at 0.8 m must be rejected")


def test_remove_from_scene_is_absent():
    needle = "Remove" + "FromScene"
    root = ROOT.parent
    hits = []
    for path in root.rglob("*"):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        if needle in path.read_text(encoding="utf-8", errors="ignore"):
            hits.append(str(path.relative_to(root)))
    assert hits == []


def test_templates():
    conditions = [
        {"dim": "state", "type": "Laptop", "field": "isOpen", "value": True},
        {"dim": "support", "rel": "on", "receptacle": "Desk"},
        {"dim": "spatial", "rel": "next_to", "ref_type": "DeskLamp", "max_dist": 0.6},
        {"dim": "context", "field": "lights", "value": "off"},
    ]
    assert render_instruction("Laptop", conditions) == (
        "Find the laptop that is open on the desk next to the desk lamp, with the lights off."
    )
    assert render_questions("Laptop", conditions) == [
        "Is the laptop open?",
        "Is the laptop on a desk?",
        "Is the laptop next to a desk lamp?",
        "Are the lights in the room off?",
    ]
    assert phrase("CellPhone") == "cell phone"
    phone = [{"dim": "state", "type": "CellPhone", "field": "isToggled", "value": True}]
    assert render_questions("CellPhone", phone) == ["Is the cell phone turned on?"]


def test_spatial_refs_are_not_receptacles():
    banned = set(VOCAB["containers"])
    for room in VOCAB["rooms"].values():
        banned.update(room["open_surfaces"])
    for seed in range(1000):
        level = (seed % 4) + 1
        room = ROOM_ORDER[seed % 4]
        if not room_can_fill(level, room, VOCAB, FEAS):
            continue
        spec = sample_spec(random.Random(seed), level, room, VOCAB, FEAS)
        support = next((cond["receptacle"] for cond in spec["conditions"] if cond["dim"] == "support"), None)
        for cond in spec["conditions"]:
            if cond["dim"] == "spatial":
                ref = cond["ref_type"]
                assert ref != spec["target_type"]
                assert ref not in banned
                assert ref != support
                present = ((FEAS.get("spatial") or {}).get(spec["scene"]) or {}).get(spec["target_type"]) or []
                assert ref in present
            assert cond["dim"] != "attribute"


def test_attribute_condition_is_rejected():
    task = _task()
    task["conditions"] = [{"dim": "attribute", "value": "Metal"}] + task["conditions"]
    try:
        check_roles(_world(), task, VOCAB)
    except RoleError as exc:
        assert "attribute" in str(exc)
    else:
        raise AssertionError("an attribute condition must be rejected")


def test_same_seed_is_deterministic():
    def draw(seed):
        rng = random.Random(seed)
        specs = []
        for index in range(8):
            level = (index % 4) + 1
            room = ROOM_ORDER[(index // 4) % 4]
            spec = sample_spec(rng, level, room, VOCAB, FEAS)
            specs.append({
                "level": spec["level"],
                "room": spec["room"],
                "scene": spec["scene"],
                "target_type": spec["target_type"],
                "conditions": spec["conditions"],
                "instruction": spec["instruction"],
                "fixed_questions": spec["fixed_questions"],
            })
        return specs

    assert draw(0) == draw(0)
    assert draw(1) == draw(1)
    assert draw(0) != draw(1)


def test_infeasible_bathroom_l4_quota_moves_round_robin():
    plan = assign_level_quotas(20, VOCAB, FEAS)
    assert plan["gifts"][4]["bathroom"] == ["kitchen", "living", "bedroom", "kitchen"]
    assert sum(plan["quotas"][4].values()) == 20
    assert plan["quotas"][4]["bathroom"] == 0
    assert plan["quotas"][4]["kitchen"] == 8
    assert plan["quotas"][4]["living"] == 5
    assert plan["quotas"][4]["bedroom"] == 7
    assert "QUOTA level=4 from=bathroom moved=4 to=kitchen:2,living:1,bedroom:1" in plan["lines"]


def test_no_feasible_room_when_spatial_is_missing():
    feas = copy.deepcopy(FEAS)
    feas["spatial"] = {}
    with pytest.raises(SystemExit, match="level 3"):
        assign_level_quotas(20, VOCAB, feas)


def test_duplicate_feasibility_scene_is_an_error(tmp_path):
    body = {"containment": {"FloorPlan1": {}}, "spatial": {}, "scenes_done": ["FloorPlan1"]}
    first = tmp_path / "a.json"
    second = tmp_path / "b.json"
    first.write_text(json.dumps(body))
    second.write_text(json.dumps(body))
    with pytest.raises(SystemExit, match="duplicate scene"):
        load_feasibility([first, second])


def test_pose_snapshot_keeps_pickupable_or_moveable():
    class Event:
        metadata = {
            "objects": [
                {"name": "apple", "pickupable": True, "moveable": False,
                 "position": {"x": 1, "y": 0, "z": 0}, "rotation": {"x": 0, "y": 0, "z": 0}},
                {"name": "fridge", "pickupable": False, "moveable": False,
                 "position": {"x": 0, "y": 0, "z": 0}, "rotation": {"x": 0, "y": 0, "z": 0}},
                {"name": "chair", "pickupable": False, "moveable": True,
                 "position": {"x": 2, "y": 0, "z": 0}, "rotation": {"x": 0, "y": 1, "z": 0}},
            ]
        }

    assert object_poses(Event()) == [
        {"objectName": "apple", "position": {"x": 1, "y": 0, "z": 0}, "rotation": {"x": 0, "y": 0, "z": 0}},
        {"objectName": "chair", "position": {"x": 2, "y": 0, "z": 0}, "rotation": {"x": 0, "y": 1, "z": 0}},
    ]


def test_invalid_action_is_recorded_without_restart():
    from probe_feasibility import Session, _actions_field, probe_actions

    class Controller:
        def step(self, action):
            if action == "Teleport":
                raise ValueError("Invalid action: Teleport")
            return type("Event", (), {"metadata": {"lastActionSuccess": True}})()

        def stop(self):
            raise AssertionError("controller was stopped")

        def reset(self, scene):
            raise AssertionError("controller was restarted")

    session = Session.__new__(Session)
    session.controller = Controller()
    session.restarts = 0
    found = probe_actions(session, "FloorPlan1", ("PickupObject", "Teleport"))
    assert found["PickupObject"]["ok"] is True
    assert found["Teleport"]["ok"] is False
    assert session.restarts == 0
    assert _actions_field(found) == "Teleport:invalid"


def test_v1_record_is_rejected():
    try:
        check_roles([], {"schema": "v1", "conditions": {}, "target_type": "Mug", "room": "kitchen"}, VOCAB)
    except RoleError as exc:
        assert "v2" in str(exc)
    else:
        raise AssertionError("v1 records must be rejected")


def _task():
    return {
        "schema": "v2",
        "task_id": "test",
        "room": "bedroom",
        "target_type": "Laptop",
        "conditions": [
            {"dim": "state", "type": "Laptop", "field": "isOpen", "value": True},
            {"dim": "support", "rel": "on", "receptacle": "Desk"},
            {"dim": "spatial", "rel": "next_to", "ref_type": "DeskLamp", "max_dist": 0.6},
            {"dim": "context", "field": "lights", "value": "off"},
        ],
    }


def _laptop(object_id, x, z, parent, is_open):
    return {
        "objectType": "Laptop",
        "objectId": object_id,
        "name": object_id,
        "position": {"x": x, "y": 1, "z": z},
        "rotation": {"x": 0, "y": 0, "z": 0},
        "parentReceptacles": [parent],
        "visible": False,
        "isOpen": is_open,
        "isSliced": False,
        "isDirty": False,
        "isToggled": False,
    }


def _world():
    return [
        _laptop("lap-target", 0.4, 0.0, "desk", True),
        _laptop("lap-state", 0.0, 0.4, "desk", False),
        _laptop("lap-support", 0.3, 0.3, "shelf", True),
        _laptop("lap-far", 1.2, 0.0, "desk", True),
        {"objectType": "Desk", "objectId": "desk", "name": "desk", "isOpen": True,
         "position": {"x": 0, "y": 0.7, "z": 0}},
        {"objectType": "Shelf", "objectId": "shelf", "name": "shelf", "isOpen": True,
         "position": {"x": 0.3, "y": 1, "z": 0.3}},
        {"objectType": "DeskLamp", "objectId": "lamp", "name": "lamp",
         "position": {"x": 0, "y": 1, "z": 0}},
        {"objectType": "LightSwitch", "objectId": "switch", "name": "switch", "isToggled": False,
         "position": {"x": 0, "y": 1, "z": 2}},
    ]
