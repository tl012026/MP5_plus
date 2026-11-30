"""Offline verifier checks. No network and no simulator."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from infer_offline import score
from verifiers import verify_active, verify_fixed

SPEC = {
    "type": "Mug",
    "kinds": ["dirty", "filled"],
    "req": {"dirty": True, "filled": True},
    "anchor": None,
}


def _episode(**extra):
    row = {
        "id": "L2_000_FloorPlan1",
        "level": 2,
        "variant": "pos",
        "group": "gt",
        "kinds": SPEC["kinds"],
        "req": SPEC["req"],
        "anchor": None,
        "type": "Mug",
        "order": ["d_dirty", "target"],
        "frames": {"d_dirty": "frames/d.jpg", "target": "frames/t.jpg"},
        "truth": {"d_dirty": False, "target": True},
        "question": "Look at the mug in the red box.",
        "steps": 10,
        "steps_to_view": 10,
        "outcome": "timeout",
        "stopped_role": None,
        "success": False,
        "false_stop": False,
    }
    row.update(extra)
    return row


def _write(path, rows):
    with open(path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _http(raw):
    def call(messages, max_tokens):
        return {"raw": raw, "prompt_tokens": 4, "completion_tokens": 3}
    return call


def _status(status, question="Is it dirty?"):
    return json.dumps({
        "thoughts": "checking",
        "status": status,
        "query": {"type": "state", "question": question if status == 1 else ""},
    })


def test_gt_pos_and_neg_succeed(tmp_path):
    pos = _episode()
    neg = _episode(
        variant="neg",
        order=["d_dirty"],
        frames={"d_dirty": "frames/d.jpg"},
        truth={"d_dirty": False},
    )
    src = tmp_path / "episodes.jsonl"
    _write(src, [pos, neg])
    rows = score(src, "gt", tmp_path / "scored.jsonl")
    by_variant = {row["variant"]: row for row in rows}
    assert by_variant["pos"]["outcome"] == "stop"
    assert by_variant["pos"]["stopped_role"] == "target"
    assert by_variant["pos"]["success"] is True
    assert by_variant["neg"]["outcome"] == "no_stop"
    assert by_variant["neg"]["success"] is True
    assert by_variant["pos"]["false_stop"] is False
    assert by_variant["neg"]["false_stop"] is False


def test_first_accepted_distractor_is_a_false_stop(tmp_path):
    number = 0
    while hash(f"frames/d{number}.jpg") % 2 != 0:
        number += 1
    distractor = f"frames/d{number}.jpg"
    src = tmp_path / "episodes.jsonl"
    _write(src, [_episode(frames={"d_dirty": distractor, "target": "frames/t.jpg"})])
    row = score(src, "mock", tmp_path / "scored.jsonl")[0]
    assert row["outcome"] == "stop"
    assert row["stopped_role"] == "d_dirty"
    assert row["false_stop"] is True
    assert row["success"] is False


def test_fixed_checklist_parses_canned_lines():
    episode = _episode()
    image = Path("frames/t.jpg")

    rejected = verify_fixed(episode, "target", SPEC, image, _http("1: yes\n2: no"))
    assert rejected["accept"] is False
    assert rejected["calls"][0]["items"] == ["yes", "no"]
    assert rejected["calls"][0]["parse_fail"] is False
    assert rejected["calls"][0]["parsed"] == "reject"

    accepted = verify_fixed(episode, "target", SPEC, image, _http("1: yes\n2: yes"))
    assert accepted["accept"] is True
    assert accepted["calls"][0]["items"] == ["yes", "yes"]
    assert accepted["calls"][0]["parsed"] == "accept"

    missing = verify_fixed(episode, "target", SPEC, image, _http("1: yes"))
    assert missing["accept"] is False
    assert missing["calls"][0]["parse_fail"] is True
    assert missing["calls"][0]["items"][1] is None


def test_active_parses_canned_status():
    episode = _episode()
    image = Path("frames/t.jpg")

    accepted = verify_active(episode, "target", SPEC, image, _http(_status(2)))
    assert accepted["accept"] is True
    assert accepted["calls"][0]["parsed"] == "2"

    rejected = verify_active(episode, "target", SPEC, image, _http(_status(0)))
    assert rejected["accept"] is False
    assert rejected["calls"][0]["parsed"] == "0"

    questioner_calls = []

    def always_partial(messages, max_tokens):
        if isinstance(messages[-1]["content"], str):
            questioner_calls.append(messages)
        return {"raw": _status(1), "prompt_tokens": 2, "completion_tokens": 2}

    exhausted = verify_active(episode, "target", SPEC, image, always_partial)
    assert exhausted["accept"] is False
    assert len(questioner_calls) == 5
    assert [call["parsed"] for call in exhausted["calls"] if call["parsed"] != "answer"] == ["1"] * 5


def test_episode_without_frames_keeps_its_outcome(tmp_path):
    src = tmp_path / "episodes.jsonl"
    _write(src, [_episode(frames={}, outcome="never_seen", success=False, stopped_role=None)])
    row = score(src, "gt", tmp_path / "scored.jsonl")[0]
    assert row["outcome"] == "never_seen"
    assert row["success"] is False
    assert row["calls"] == []
