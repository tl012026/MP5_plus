"""Offline checks for v2 sampling, spatial bounds, distractors, and wording."""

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
    phrase,
    render_instruction,
    render_questions,
    sample_spec,
    spec_obeys_level,
)
from load_task import (  # noqa: E402
    RoleError,
    check_roles,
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
            spec = sample_spec(random.Random(seed + level * 10007), level, room, VOCAB, FEAS)
            assert spec_obeys_level(spec), spec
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
    feas = copy.deepcopy(FEAS)
    feas["attribute"]["FloorPlan401"] = {}
    plan = assign_level_quotas(20, VOCAB, feas)
    assert plan["gifts"][4]["bathroom"] == ["kitchen", "living", "bedroom", "kitchen"]
    assert sum(plan["quotas"][4].values()) == 20
    assert plan["quotas"][4]["bathroom"] == 0
    assert plan["quotas"][4]["kitchen"] == 8
    assert plan["quotas"][4]["living"] == 5
    assert plan["quotas"][4]["bedroom"] == 7
    assert "QUOTA level=4 from=bathroom moved=4 to=kitchen:2,living:1,bedroom:1" in plan["lines"]


def test_no_feasible_room_for_l4_raises():
    feas = copy.deepcopy(FEAS)
    feas["spatial"] = {}
    with pytest.raises(SystemExit, match="level 4"):
        assign_level_quotas(20, VOCAB, feas)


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
        "salientMaterials": ["Metal"],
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
