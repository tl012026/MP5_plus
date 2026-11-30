"""Offline verifier checks. No network and no simulator."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from infer_offline import score
from verifiers import ACTIVE_ROUNDS, parse_checklist, verify_active, verify_fixed


def _episode():
    return {
        "id": "L2_001_FloorPlan1",
        "room": "kitchen",
        "scene": "FloorPlan1",
        "level": 2,
        "type": "Mug",
        "kinds": ["dirty"],
        "req": {"dirty": True},
        "anchor": None,
        "violates": {"d_dirty": "dirty"},
        "task_text": "Find the mug that is dirty. It must be within about 1.5 meters of you.",
        "steps": [
            {"step": 1, "frame": "frames/a.jpg", "roles": {"target": {"px": 100, "dist": 1.0}, "d_dirty": {"px": 0, "dist": 3.0}}},
            {"step": 2, "frame": "frames/b.jpg", "roles": {"target": {"px": 0, "dist": 4.0}, "d_dirty": {"px": 100, "dist": 0.5}}},
            {"step": 3, "frame": "frames/c.jpg", "roles": {"target": {"px": 100, "dist": 1.0}, "d_dirty": {"px": 0, "dist": 3.0}}},
        ],
    }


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


def test_first_accepted_step_wins(tmp_path):
    src = tmp_path / "episodes.jsonl"
    src.write_text(json.dumps(_episode()) + "\n")
    seen = []

    def decide(episode, item):
        seen.append(item["step"])
        accepted = item["step"] == 2
        return accepted, {"calls": [{"raw": "mock"}], "tokens": 1, "latency": 0.0, "raw": "mock",
                          "decision": "stop" if accepted else "continue", "parse_fail": False}

    row = score(src, "fixed", tmp_path / "out.jsonl", decide=decide)[0]
    assert seen == [1, 2]
    assert row["stop_step"] == 2
    assert row["outcome"] == "false_stop"
    assert row["kind"] == "dirty"


def test_fixed_parsing():
    episode = _episode()
    image = Path("frames/a.jpg")
    accepted = verify_fixed(episode, image, _http("1: yes\n2: yes\n3: yes"))
    assert accepted["accept"] is True
    assert accepted["log"]["parse_fail"] is False
    assert accepted["log"]["decision"] == "stop"

    rejected = verify_fixed(episode, image, _http("1: yes\n2: no\n3: yes"))
    assert rejected["accept"] is False
    assert rejected["log"]["parse_fail"] is False
    assert rejected["log"]["decision"] == "continue"

    missing = verify_fixed(episode, image, _http("1: yes\n3: yes"))
    assert missing["accept"] is False
    assert missing["log"]["parse_fail"] is True
    assert missing["log"]["calls"][0]["items"][1] == "no"
    accept, items, fail = parse_checklist("1: yes\n3: yes", 3)
    assert accept is False and fail is True and items[1] == "no"


def test_active_status_and_round_cap():
    episode = _episode()
    image = Path("frames/a.jpg")
    assert verify_active(episode, image, _http(_status(2)))["accept"] is True
    assert verify_active(episode, image, _http(_status(0)))["accept"] is False

    questioner = []

    def always_partial(messages, max_tokens):
        if isinstance(messages[-1]["content"], str):
            questioner.append(1)
        return {"raw": _status(1), "prompt_tokens": 2, "completion_tokens": 2}

    exhausted = verify_active(episode, image, always_partial)
    assert exhausted["accept"] is False
    assert len(questioner) == ACTIVE_ROUNDS == 5
