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


def test_two_state_questions_then_distance_is_accepted():
    episode = _episode()
    episode["task_text"] = (
        "Find the bowl that is clean and is empty. "
        "It must be within about 1.5 meters of you."
    )
    script = [
        (1, "state", "Is the bowl closest to you clean or dirty?"),
        (1, "state", "Is the bowl closest to you empty or filled?"),
        (1, "distance", "How far is the bowl closest to you from the camera, in meters?"),
        (2, "", ""),
    ]
    asked = []
    cursor = {"n": 0}

    def exchange(messages, max_tokens):
        content = messages[-1]["content"]
        if isinstance(content, str):
            assert "Find the bowl that is clean and is empty." in content
            status, kind, question = script[cursor["n"]]
            cursor["n"] += 1
            if status == 1:
                asked.append((kind, question))
            return {
                "raw": json.dumps({
                    "thoughts": "checking",
                    "status": status,
                    "query": {"type": kind, "question": question},
                }),
                "prompt_tokens": 1,
                "completion_tokens": 1,
            }
        return {"raw": "The bowl closest to you matches.", "prompt_tokens": 1, "completion_tokens": 1}

    result = verify_active(episode, Path("frames/a.jpg"), exchange)
    assert asked == [
        ("state", "Is the bowl closest to you clean or dirty?"),
        ("state", "Is the bowl closest to you empty or filled?"),
        ("distance", "How far is the bowl closest to you from the camera, in meters?"),
    ]
    assert result["accept"] is True
    assert result["log"]["decision"] == "stop"


def test_retry_on_429_then_success_is_not_retried():
    from types import SimpleNamespace
    import verifiers

    class Limit(Exception):
        status_code = 429

    class Completions:
        def __init__(self):
            self.n = 0

        def create(self, **kwargs):
            self.n += 1
            if self.n == 1:
                raise Limit()
            message = SimpleNamespace(content="ok")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message)],
                usage=SimpleNamespace(prompt_tokens=4, completion_tokens=3),
            )

    completions = Completions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    sleeps = []
    messages = [{"role": "user", "content": "hello"}]
    first = verifiers.complete(
        client, "qwen3-vl-plus", messages, "fixed", sleep=sleeps.append,
    )
    assert completions.n == 2
    assert first["raw"] == "ok"
    assert first["role"] == "fixed"
    assert first["prompt_tokens"] == 4
    assert sleeps == [2.0]
    verifiers.complete(client, "qwen3-vl-plus", messages, "questioner", sleep=sleeps.append)
    assert completions.n == 3
    assert sleeps == [2.0]


def test_image_is_sent_as_jpeg_base64(tmp_path):
    import base64
    from types import SimpleNamespace
    import verifiers

    image = tmp_path / "frame.jpg"
    image.write_bytes(b"\xff\xd8\xff\xd9")
    seen = {}

    class Completions:
        def create(self, **kwargs):
            seen.update(kwargs)
            message = SimpleNamespace(content="ok")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message)],
                usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    verifiers.complete(
        client, "qwen3-vl-plus",
        [{"role": "user", "content": [
            {"type": "image_path", "path": str(image)},
            {"type": "text", "text": "question"},
        ]}],
        "answerer",
        sleep=lambda _delay: None,
    )
    url = seen["messages"][0]["content"][0]["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == image.read_bytes()
    assert seen["temperature"] == 0
    assert seen["stream"] is False
    assert seen["extra_body"] == {"enable_thinking": False}
    assert seen["model"] == "qwen3-vl-plus"


def _blank(accepted):
    return accepted, {
        "calls": [{"role": "fixed", "raw": "x", "prompt_tokens": 1, "completion_tokens": 1, "latency": 0.0}],
        "tokens": 2, "latency": 0.0, "raw": "x", "rounds": 1,
        "decision": "stop" if accepted else "continue", "parse_fail": False,
    }


def test_ids_filter(tmp_path):
    keep = _episode()
    keep["id"] = "keep"
    drop = _episode()
    drop["id"] = "drop"
    src = tmp_path / "episodes.jsonl"
    src.write_text(json.dumps(keep) + "\n" + json.dumps(drop) + "\n")
    rows = score(src, "fixed", tmp_path / "out.jsonl", ids=["keep"], decide=lambda episode, item: _blank(True))
    assert [row["id"] for row in rows] == ["keep"]


def test_max_frames_cap_is_not_judged(tmp_path):
    src = tmp_path / "episodes.jsonl"
    src.write_text(json.dumps(_episode()) + "\n")
    capped = score(
        src, "fixed", tmp_path / "capped.jsonl", max_frames=1,
        decide=lambda episode, item: _blank(False),
    )[0]
    assert capped["outcome"] == "capped"
    assert capped["frames_sent"] == 1
    assert len(capped["log"]) == 1
    judged = score(
        src, "fixed", tmp_path / "judged.jsonl", max_frames=1,
        decide=lambda episode, item: _blank(True),
    )[0]
    assert judged["outcome"] == "success"
    assert judged["stop_step"] == 1
