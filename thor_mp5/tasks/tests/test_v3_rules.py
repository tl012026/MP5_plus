"""Offline checks for v3 pairs sampled from native metadata."""

import copy
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from generate_tasks import (  # noqa: E402
    ROOM_ORDER,
    assign_level_quotas,
    episode_obeys_level,
    load_metadata,
    load_named_vocab,
    phrase,
    render_instruction,
    render_questions,
    room_can_fill,
    sample_pair,
    verify_file,
    verify_reason,
    write_summary,
)
from load_task import (  # noqa: E402
    RoleError,
    assess,
    horizontal_distance,
    project_target,
    ref_distances,
    require_v3,
    spatial_ambiguous,
    spatial_distractor_ok,
    spatial_target_ok,
)

VOCAB = load_named_vocab(ROOT / "vocab.yaml")
CACHE = load_metadata(ROOT / "tests" / "fixtures" / "metadata_fixture.json")


def test_pairs_obey_the_level_and_the_negative_is_exactly_one_condition():
    for seed in range(200):
        for level in (1, 2, 3, 4):
            room = ROOM_ORDER[seed % 4]
            rng = random.Random(seed + level * 10007)
            if not room_can_fill(level, room, VOCAB, CACHE):
                with pytest.raises(RuntimeError):
                    sample_pair(rng, level, room, VOCAB, CACHE, seed)
                continue
            pos, neg = sample_pair(rng, level, room, VOCAB, CACHE, seed)
            assert pos["schema"] == "v3" and neg["schema"] == "v3"
            assert pos["polarity"] == "pos" and neg["polarity"] == "neg"
            assert "violated" not in pos
            assert episode_obeys_level(pos)
            assert episode_obeys_level(neg)
            assert pos["target_id"] == neg["target_id"]
            assert pos["scene"] == neg["scene"]
            assert pos["instruction"] == render_instruction(pos["target_type"], pos["conditions"])
            assert pos["fixed_questions"] == render_questions(pos["target_type"], pos["conditions"])
            assert neg["instruction"] == render_instruction(neg["target_type"], neg["conditions"])
            _assert_episode(pos)
            _assert_episode(neg)
            _assert_spatial(pos)
            _assert_spatial(neg)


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


def test_spatial_boundaries():
    assert spatial_target_ok(0.60)
    assert not spatial_target_ok(0.61)
    assert spatial_distractor_ok(1.00)
    assert not spatial_distractor_ok(0.99)
    assert spatial_ambiguous(0.8)
    assert not spatial_ambiguous(0.60)
    assert not spatial_ambiguous(1.00)


def test_closed_container_is_not_a_target():
    for seed in range(30):
        pos, _neg = sample_pair(random.Random(seed), 1, "kitchen", VOCAB, CACHE, seed)
        assert pos["target_id"] != "apple"


def test_ambiguous_reference_is_not_used():
    pos, neg = sample_pair(random.Random(1), 4, "kitchen", VOCAB, CACHE, 1)
    for episode in (pos, neg):
        for cond in episode["conditions"]:
            if cond["dim"] == "spatial":
                assert cond["ref_type"] != "HousePlant"


def test_bathroom_l4_quota_moves_round_robin():
    plan = assign_level_quotas(10, VOCAB, CACHE)
    assert plan["gifts"][4]["bathroom"] == ["kitchen", "living"]
    assert sum(plan["quotas"][4].values()) == 10
    assert plan["quotas"][4]["bathroom"] == 0
    assert plan["quotas"][4]["kitchen"] == 4
    assert plan["quotas"][4]["living"] == 3
    assert plan["quotas"][4]["bedroom"] == 3
    assert "QUOTA level=4 from=bathroom moved=2 to=kitchen:1,living:1" in plan["lines"]


def test_no_light_switch_blocks_level_4():
    cache = copy.deepcopy(CACHE)
    for scene in cache.values():
        scene["objects"] = [obj for obj in scene["objects"] if obj.get("objectType") != "LightSwitch"]
    with pytest.raises(SystemExit, match="level 4"):
        assign_level_quotas(10, VOCAB, cache)


def test_same_seed_is_deterministic():
    def draw(seed):
        rng = random.Random(seed)
        rows = []
        for index in range(4):
            level = (index % 4) + 1
            pos, neg = sample_pair(rng, level, "kitchen", VOCAB, CACHE, seed)
            rows.append((pos["instruction"], neg["instruction"], neg["violated"], pos["target_id"]))
        return rows

    assert draw(0) == draw(0)
    assert draw(0) != draw(1)


def test_v2_record_is_rejected():
    with pytest.raises(RoleError, match="v3"):
        require_v3({"schema": "v2", "conditions": []})


def test_state_targets_are_not_bread():
    assert set(VOCAB["states"]) == {"Laptop", "Book", "Pan", "CellPhone"}
    for seed in range(40):
        for level in (1, 2, 3, 4):
            if not room_can_fill(level, "kitchen", VOCAB, CACHE):
                continue
            pos, neg = sample_pair(random.Random(seed), level, "kitchen", VOCAB, CACHE, seed)
            for episode in (pos, neg):
                for cond in episode["conditions"]:
                    if cond["dim"] == "state":
                        assert episode["target_type"] == "Pan"


def test_verify_fails_loudly(tmp_path, capsys):
    pos, neg = sample_pair(random.Random(0), 1, "kitchen", VOCAB, CACHE, 0)
    pos["pair_id"] = neg["pair_id"] = "good"
    ok_path = tmp_path / "ok.jsonl"
    ok_path.write_text(json.dumps(pos) + "\n" + json.dumps(neg) + "\n")
    assert verify_file(ok_path, VOCAB, CACHE) == 0
    assert capsys.readouterr().out.strip() == "VERIFY total=2 failed=0"

    missing = dict(pos, pair_id="gone", polarity="pos", target_id="absent")
    hidden = dict(pos, pair_id="shut", polarity="neg", target_id="apple", target_type="Apple")
    unseen = dict(pos, pair_id="far", polarity="pos", target_id="bread-far", target_type="Bread")
    bad_path = tmp_path / "bad.jsonl"
    bad_path.write_text("".join(json.dumps(episode) + "\n" for episode in (missing, hidden, unseen)))
    assert verify_file(bad_path, VOCAB, CACHE) == 1
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == [
        "VERIFY_FAIL gone pos missing",
        "VERIFY_FAIL shut neg hidden",
        "VERIFY_FAIL far pos not_visible",
        "VERIFY total=3 failed=3",
    ]


def test_summary_states_the_judge_rule(tmp_path):
    path = tmp_path / "summary.md"
    write_summary(path, 10, [])
    text = path.read_text()
    assert "stops at the target" in text
    assert "never stops" in text
    assert "false stop" in text


def _scene_objects(episode):
    return CACHE[episode["scene"]]["objects"]


def _assert_episode(episode):
    projected = project_target(_scene_objects(episode), episode)
    assess(projected, episode, VOCAB)
    target = next(obj for obj in projected if obj["objectId"] == episode["target_id"])
    start = episode["start_pose"]["position"]
    assert horizontal_distance(start, target["position"]) >= 2.0
    spot = next(
        item for item in CACHE[episode["scene"]]["reachable"]
        if item["position"] == episode["start_pose"]["position"]
    )
    assert episode["target_id"] not in spot["visible"]
    assert verify_reason(episode, VOCAB, CACHE) is None


def _assert_spatial(episode):
    projected = project_target(_scene_objects(episode), episode)
    target = next(obj for obj in projected if obj["objectId"] == episode["target_id"])
    for index, cond in enumerate(episode["conditions"]):
        if cond["dim"] != "spatial":
            continue
        dists = ref_distances(target, projected, cond["ref_type"])
        flipped = episode["polarity"] == "neg" and episode["violated"] == index
        if flipped:
            assert dists and all(dist >= 1.0 for dist in dists)
        else:
            assert dists and min(dists) <= 0.6
            assert not any(spatial_ambiguous(dist) for dist in dists)
