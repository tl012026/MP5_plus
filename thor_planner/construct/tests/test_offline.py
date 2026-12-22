"""Offline verifier checks. No network and no simulator."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from infer_offline import score
from verifiers import (
    ACTIVE_ROUNDS,
    answers_confirm,
    complete,
    distance_confirmed,
    parse_checklist,
    verify_active,
    verify_fixed,
    verify_gt,
)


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
    episode = _episode()
    episode["steps"].append({
        "step": 4, "frame": "frames/d.jpg",
        "roles": {"target": {"px": 0, "dist": 4.0}, "d_dirty": {"px": 100, "dist": 0.4}},
    })
    src = tmp_path / "episodes.jsonl"
    src.write_text(json.dumps(episode) + "\n")
    seen = []

    def decide(episode, item):
        seen.append(item["step"])
        accepted = item["step"] in (2, 4)
        return accepted, {"calls": [{"raw": "mock"}], "tokens": 1, "latency": 0.0, "raw": "mock",
                          "decision": "stop" if accepted else "continue", "parse_fail": False}

    row = score(src, "fixed", tmp_path / "out.jsonl", decide=decide)[0]
    assert seen == [1, 2, 3, 4]
    assert row["first_accept_step"] == 2
    assert row["unconfirmed_accepts"] == 0
    assert row["stop_step"] == 4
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
            return {"raw": _status(1, question=f"q{len(questioner)}"), "prompt_tokens": 2, "completion_tokens": 2}
        return {"raw": "Yes. It is dirty.", "prompt_tokens": 2, "completion_tokens": 2}

    exhausted = verify_active(episode, image, always_partial)
    roles = [call["role"] for call in exhausted["log"]["calls"]]
    assert exhausted["accept"] is False
    assert len(questioner) == ACTIVE_ROUNDS == 8
    assert roles.count("questioner") == 8
    assert roles.count("answerer") == 7
    assert roles[-1] == "questioner"


def test_two_state_questions_then_distance_is_accepted():
    episode = _episode()
    episode["task_text"] = (
        "Find the bowl that is clean and is empty. "
        "It must be within about 1.5 meters of you."
    )
    contrast = (
        "Is the object you described definitely a bowl, and not another object "
        "of similar shape such as a pot, pan, cup, plate or vase?"
    )
    script = [
        (1, "state", "Is the bowl closest to you clean or dirty?", "It is clean."),
        (1, "state", "Is the bowl closest to you empty or filled?", "It is empty."),
        (1, "distance", "How far is the bowl closest to you from the camera, in meters?", "1.0 m"),
        (1, "object", contrast, "Yes."),
        (2, "", "", ""),
    ]
    asked = []
    cursor = {"n": 0}

    def exchange(messages, max_tokens):
        content = messages[-1]["content"]
        if isinstance(content, str):
            assert "Find the bowl that is clean and is empty." in content
            status, kind, question, _answer = script[cursor["n"]]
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
        answer = script[cursor["n"] - 1][3]
        return {"raw": answer, "prompt_tokens": 1, "completion_tokens": 1}

    result = verify_active(episode, Path("frames/a.jpg"), exchange)
    assert asked == [
        ("state", "Is the bowl closest to you clean or dirty?"),
        ("state", "Is the bowl closest to you empty or filled?"),
        ("distance", "How far is the bowl closest to you from the camera, in meters?"),
        ("object", contrast),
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


def test_timeout_and_connection_errors_use_the_same_backoff():
    from types import SimpleNamespace
    import verifiers

    class ReadTimeout(Exception):
        pass

    ReadTimeout.__module__ = "httpx"

    class APITimeoutError(Exception):
        pass

    APITimeoutError.__module__ = "openai"

    class APIConnectionError(Exception):
        pass

    APIConnectionError.__module__ = "openai"

    class Completions:
        def __init__(self):
            self.n = 0

        def create(self, **kwargs):
            self.n += 1
            if self.n == 1:
                raise ReadTimeout("read timed out")
            message = SimpleNamespace(content="ok")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message)],
                usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

    completions = Completions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    sleeps = []
    got = verifiers.complete(
        client, "qwen3-vl-plus", [{"role": "user", "content": "hello"}], "gate", sleep=sleeps.append,
    )
    assert got["raw"] == "ok"
    assert sleeps == [2.0]
    assert completions.n == 2

    class Always:
        def create(self, **kwargs):
            raise APIConnectionError("connection reset")

    sleeps = []
    exhausted = verifiers.complete(
        SimpleNamespace(chat=SimpleNamespace(completions=Always())),
        "qwen3-vl-plus", [{"role": "user", "content": "hello"}], "localize", sleep=sleeps.append,
    )
    assert exhausted["raw"] == ""
    assert "connection reset" in exhausted["error"]
    assert sleeps == [2.0, 4.0, 8.0, 16.0, 32.0, 60.0, 60.0]

    class Once:
        def __init__(self):
            self.n = 0

        def create(self, **kwargs):
            self.n += 1
            raise APITimeoutError("timed out")

    once = Once()
    try:
        verifiers.complete(
            SimpleNamespace(chat=SimpleNamespace(completions=once)),
            "qwen3-vl-plus", [{"role": "user", "content": "hello"}], "gate", sleep=lambda _delay: None,
        )
    except APITimeoutError:
        raise AssertionError("timeout escaped complete()")
    assert once.n == 8

    class Boom(Exception):
        pass

    class Bad:
        def create(self, **kwargs):
            raise Boom("nope")

    try:
        verifiers.complete(
            SimpleNamespace(chat=SimpleNamespace(completions=Bad())),
            "qwen3-vl-plus", [{"role": "user", "content": "hello"}], "gate", sleep=lambda _delay: None,
        )
    except Boom:
        pass
    else:
        raise AssertionError("unrelated errors must still raise")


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
    assert "extra_body" not in seen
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
        src, "fixed", tmp_path / "judged.jsonl", max_frames=3,
        decide=lambda episode, item: _blank(item["step"] in (1, 3)),
    )[0]
    assert judged["outcome"] == "success"
    assert judged["first_accept_step"] == 1
    assert judged["stop_step"] == 3


def _frames(n):
    episode = _episode()
    episode["steps"] = [
        {"step": i, "frame": f"frames/{i}.jpg", "roles": {"target": {"px": 0, "dist": 3.0}}}
        for i in range(1, n + 1)
    ]
    return episode


def _accepting(steps):
    def decide(episode, item):
        accepted = item["step"] in steps
        return accepted, {
            "calls": [], "tokens": 0, "latency": 0.0, "raw": "", "rounds": 0,
            "decision": "stop" if accepted else "continue", "parse_fail": False,
        }
    return decide


def test_confirmation_window(tmp_path):
    src = tmp_path / "episodes.jsonl"
    src.write_text(json.dumps(_frames(8)) + "\n")
    confirmed = score(src, "fixed", tmp_path / "a.jsonl", decide=_accepting({1, 3}))[0]
    assert confirmed["first_accept_step"] == 1
    assert confirmed["unconfirmed_accepts"] == 0
    assert confirmed["stop_step"] == 3

    lone = score(src, "fixed", tmp_path / "b.jsonl", decide=_accepting({1}))[0]
    assert lone["first_accept_step"] == 1
    assert lone["unconfirmed_accepts"] == 1
    assert lone["stop_step"] is None
    assert lone["outcome"] == "no_stop"

    renewed = score(src, "fixed", tmp_path / "c.jsonl", decide=_accepting({1, 5}))[0]
    assert renewed["first_accept_step"] == 1
    assert renewed["unconfirmed_accepts"] == 2
    assert renewed["stop_step"] is None


def test_gt_verifier_on_step_records():
    episode = _episode()
    assert verify_gt(episode, "frame.jpg", step={"roles": {"target": {"px": 100, "dist": 1.5}}})["accept"] is True
    assert verify_gt(episode, "frame.jpg", step={"roles": {"target": {"px": 100, "dist": 1.51}}})["accept"] is False
    assert verify_gt(episode, "frame.jpg", step={"roles": {"target": {"px": 99, "dist": 1.0}}})["accept"] is False


def _scripted_active(turns):
    """turns are (status, question, answer). A final status 2 has an empty question."""
    episode = _episode()
    episode["task_text"] = "Find the bowl that is clean and is empty. It must be within about 1.5 meters of you."
    cursor = {"n": 0}

    def exchange(messages, max_tokens):
        if isinstance(messages[-1]["content"], str):
            status, question, _answer = turns[cursor["n"]]
            cursor["n"] += 1
            return {
                "raw": json.dumps({
                    "thoughts": "checking", "status": status,
                    "query": {"type": "state", "question": question},
                }),
                "prompt_tokens": 1, "completion_tokens": 1,
            }
        return {"raw": turns[cursor["n"] - 1][2], "prompt_tokens": 1, "completion_tokens": 1}

    return verify_active(episode, Path("frames/a.jpg"), exchange)


def test_status_2_accepts_a_history_that_says_appears():
    result = _scripted_active([
        (1, "Is the bowl closest to you empty or filled?", "Yes. It appears empty."),
        (2, "", ""),
    ])
    assert "appears" in result["log"]["calls"][1]["raw"]
    assert result["accept"] is True


def test_seven_answers_then_final_status_2():
    episode = _episode()
    cursor = {"n": 0}

    def exchange(messages, max_tokens):
        if isinstance(messages[-1]["content"], str):
            cursor["n"] += 1
            if cursor["n"] <= 7:
                return {
                    "raw": _status(1, question=f"q{cursor['n']}"),
                    "prompt_tokens": 1, "completion_tokens": 1,
                }
            return {"raw": _status(2), "prompt_tokens": 1, "completion_tokens": 1}
        return {"raw": "Yes. It appears empty.", "prompt_tokens": 1, "completion_tokens": 1}

    result = verify_active(episode, Path("frames/a.jpg"), exchange)
    roles = [call["role"] for call in result["log"]["calls"]]
    assert cursor["n"] == 8
    assert roles.count("answerer") == 7
    assert result["accept"] is True


def test_uncertain_twice_is_not_confirmed():
    assert answers_confirm(["Uncertain.", "Uncertain."]) is False
    assert answers_confirm(["Uncertain. It appears empty.", "No. It is filled."]) is False
    assert answers_confirm(["Yes. It appears empty."]) is True


def test_distance_estimates():
    assert distance_confirmed("1.0 m") is True
    assert distance_confirmed("about 1.2 meters") is True
    assert distance_confirmed("about 1.5 meters") is False
    assert distance_confirmed("about 1.6 meters") is False
    assert distance_confirmed("1.8 m") is False
    assert answers_confirm(["Yes. It appears empty."]) is True


def test_approximate_distance_uses_the_number():
    contrast = (
        "Is the object you described definitely a bowl, and not another object "
        "of similar shape such as a pot, pan, cup, plate or vase?"
    )
    near = _scripted_active([
        (1, "Is the bowl closest to you empty or filled?", "It is empty."),
        (1, "How far is the bowl closest to you from the camera, in meters?", "about 1.0 meters"),
        (1, contrast, "Yes."),
        (2, "", ""),
    ])
    far = _scripted_active([
        (1, "Is the bowl closest to you empty or filled?", "It is empty."),
        (1, "How far is the bowl closest to you from the camera, in meters?", "about 1.5 meters"),
        (1, contrast, "Yes."),
        (2, "", ""),
    ])
    assert distance_confirmed("about 1.0 meters") is True
    assert near["accept"] is True
    assert distance_confirmed("about 1.5 meters") is False
    assert far["accept"] is True


def test_extra_body_is_sent_only_when_given():
    from types import SimpleNamespace

    seen = []

    class Completions:
        def create(self, **kwargs):
            seen.append(kwargs)
            message = SimpleNamespace(content="ok")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message)],
                usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    messages = [{"role": "user", "content": "hello"}]
    complete(client, "qwen3-vl-plus", messages, "fixed", sleep=lambda _delay: None)
    assert "extra_body" not in seen[0]
    complete(
        client, "qwen3-vl-plus", messages, "fixed", sleep=lambda _delay: None,
        extra_body={"enable_thinking": False},
    )
    assert seen[1]["extra_body"] == {"enable_thinking": False}


def test_c1_prompt_drops_only_the_contrastive_check():
    prompts = Path(__file__).resolve().parents[2] / "prompts"
    frozen = (prompts / "active_perception_system.txt").read_text()
    edited = (prompts / "c1_perception_system.txt").read_text()
    criterion = (
        '(8) Before giving status 2, ask one contrastive question about the object\'s category, '
        'for example: "Is the object you described definitely a bowl, and not another object of '
        'similar shape such as a pot, pan, cup, plate or vase?" Status 2 requires a clear yes.\n'
    )
    pair = (
        "- Q: Is the object you described definitely a mug, and not another object of similar "
        "shape such as a pot, pan, cup, plate or vase?\n- A: Yes.\n"
    )
    mention = ", and the contrastive check was a clear yes"
    assert frozen.count(criterion) == 1 and frozen.count(pair) == 1 and frozen.count(mention) == 1
    assert frozen.replace(criterion, "").replace(pair, "").replace(mention, "") == edited
    assert "(9) Ask only about these categories" in edited
    assert "(10) A kitchen island counts as a counter top." in edited


def _c1_exchange(final_raw, last_raw=None):
    """Gate yes, then status 1 until the cap. last_raw replaces the 8th questioner reply."""
    questioner = {"n": 0}

    def call(messages, max_tokens):
        content = messages[-1]["content"]
        if isinstance(content, list):
            text = " ".join(part.get("text", "") for part in content if isinstance(part, dict))
            if "Reply only yes or no" in text:
                return {"raw": "yes", "prompt_tokens": 1, "completion_tokens": 1}
            return {"raw": "Yes.", "prompt_tokens": 1, "completion_tokens": 1}
        questioner["n"] += 1
        if "You cannot ask any more questions" in content:
            assert "Q: q1" in content
            return {"raw": final_raw, "prompt_tokens": 4, "completion_tokens": 2}
        if last_raw is not None and questioner["n"] == ACTIVE_ROUNDS:
            return {"raw": last_raw, "prompt_tokens": 2, "completion_tokens": 1}
        return {
            "raw": _status(1, question=f"q{questioner['n']}"),
            "prompt_tokens": 2,
            "completion_tokens": 1,
        }

    return call


def test_c1_final_decision_runs_only_at_the_cap():
    from verifiers import VERIFIERS, verify_c1
    episode = _episode()
    image = Path("frames/a.jpg")
    assert VERIFIERS["c1"] is verify_c1

    def early_call(messages, max_tokens):
        content = messages[-1]["content"]
        if isinstance(content, list):
            text = " ".join(part.get("text", "") for part in content if isinstance(part, dict))
            if "Reply only yes or no" in text:
                assert "Is a mug clearly visible" in text
                return {"raw": "yes", "prompt_tokens": 1, "completion_tokens": 1}
            return {"raw": "Yes.", "prompt_tokens": 1, "completion_tokens": 1}
        assert "You cannot ask any more questions" not in content
        assert "contrastive" not in messages[0]["content"]
        assert "(8)" not in messages[0]["content"]
        return {"raw": _status(2), "prompt_tokens": 2, "completion_tokens": 1}

    stopped = verify_c1(episode, image, early_call)
    assert stopped["accept"] is True
    assert stopped["log"]["final_decision"] is False
    assert stopped["log"]["final_status"] is None
    assert [call["role"] for call in stopped["log"]["calls"]] == ["gate", "questioner"]

    accepted = verify_c1(episode, image, _c1_exchange(_status(2)))
    roles = [call["role"] for call in accepted["log"]["calls"]]
    assert accepted["accept"] is True
    assert accepted["log"]["final_decision"] is True
    assert accepted["log"]["final_status"] == 2
    assert roles.count("questioner") == ACTIVE_ROUNDS
    assert roles.count("answerer") == ACTIVE_ROUNDS - 1
    assert roles[-1] == "final"

    rejected = verify_c1(episode, image, _c1_exchange("not json"))
    assert rejected["accept"] is False
    assert rejected["log"]["final_decision"] is True
    assert rejected["log"]["final_status"] == 0
    assert rejected["log"]["decision"] == "continue"

    unparsed_cap = verify_c1(episode, image, _c1_exchange(_status(0), last_raw="not json"))
    assert unparsed_cap["log"]["final_decision"] is True
    assert unparsed_cap["accept"] is False
    assert unparsed_cap["log"]["final_status"] == 0
    assert [call["role"] for call in unparsed_cap["log"]["calls"]].count("final") == 1

    blocked = verify_c1(episode, image, lambda messages, max_tokens: {"raw": "no", "prompt_tokens": 1, "completion_tokens": 1})
    assert blocked["accept"] is False
    assert blocked["log"]["final_decision"] is False
    assert [call["role"] for call in blocked["log"]["calls"]] == ["gate"]


def test_c2_prompts_keep_the_contrastive_check():
    prompts = Path(__file__).resolve().parents[2] / "prompts"
    frozen = (prompts / "active_perception_system.txt").read_text().splitlines()
    edited = (prompts / "c2_perception_system.txt").read_text().splitlines()
    for number in range(3, 11):
        old = [line for line in frozen if line.startswith(f"({number})")]
        got = [line for line in edited if line.startswith(f"({number})")]
        assert old == got and old
    text = "\n".join(edited)
    assert text.startswith("(1) One object") or "(1) One object in the image is marked with a red box." in text
    assert "If any condition fails for the object in the red box, answer status 0." in text
    assert '"question": "What is the object in the red box?"' in text
    assert "the mug closest to you" not in text
    assert "The mug closest to you" not in text
    assert "That same mug" not in text
    answer_frozen = (prompts / "gpt-vision-active_perception_system.txt").read_text()
    answer = (prompts / "c2_answerer_system.txt").read_text()
    prefix = "The image marks one object with a red box. Questions about 'the object in the red box' refer to that object.\n"
    assert answer == prefix + answer_frozen


def test_parse_boxes_keeps_three_largest_and_rejects_garbage():
    from verifiers import parse_boxes
    raw = json.dumps({"objects": [
        {"bbox_2d": [0, 0, 10, 10]},
        {"bbox_2d": [0, 0, 50, 40]},
        {"bbox_2d": [0, 0, 30, 30]},
        {"bbox_2d": [0, 0, 20, 20]},
        {"bbox_2d": "nope"},
    ]})
    boxes = parse_boxes(raw)
    assert len(boxes) == 3
    assert boxes[0] == [0, 0, 50, 40]
    assert parse_boxes("not json") is None
    assert parse_boxes('{"objects": []}') == []
    listed = parse_boxes('[{"bbox_2d": [0, 0, 10, 10]}, {"bbox_2d": [0, 0, 40, 40]}]')
    assert listed[0] == [0, 0, 40, 40]
    single = parse_boxes('{"bbox_2d": [1, 2, 30, 40], "label": "mug"}')
    assert single == [[1, 2, 30, 40]]
    fenced = parse_boxes("```json\n[{\"bbox_2d\": [0, 0, 5, 5]}]\n```")
    assert fenced == [[0, 0, 5, 5]]


def test_red_box_changes_only_the_rectangle(tmp_path):
    from PIL import Image
    from verifiers import boxed_image
    image = Image.new("RGB", (40, 30), (10, 20, 30))
    path = tmp_path / "frame.png"
    image.save(path)
    marked = boxed_image(path, [0, 0, 250, 500])
    assert marked.getpixel((20, 20)) == (10, 20, 30)
    assert marked.getpixel((0, 0)) == (255, 0, 0)
    assert marked.size == (40, 30)


def test_c2_judges_largest_box_first_and_stops(tmp_path):
    from PIL import Image
    from verifiers import VERIFIERS, verify_c2, wire_messages
    assert VERIFIERS["c2"] is verify_c2
    image = Image.new("RGB", (40, 30), "white")
    frame = tmp_path / "frame.jpg"
    image.save(frame)
    episode = _episode()
    seen = []

    def text_of(messages):
        content = messages[-1]["content"]
        if isinstance(content, list):
            texts = [part.get("text", "") for part in content if part.get("type") == "text"]
            return texts[-1] if texts else ""
        return content

    def call(messages, max_tokens):
        text = text_of(messages)
        if "Reply only yes or no" in text:
            return {"raw": "yes", "prompt_tokens": 1, "completion_tokens": 1}
        if "output the bbox coordinates in JSON format" in text:
            return {"raw": json.dumps({"objects": [
                {"bbox_2d": [0, 0, 100, 100]},
                {"bbox_2d": [0, 0, 800, 800]},
            ]}), "prompt_tokens": 2, "completion_tokens": 2}
        if isinstance(messages[-1]["content"], list):
            return {"raw": "Yes.", "prompt_tokens": 1, "completion_tokens": 1}
        seen.append(messages[0]["content"])
        status = 0 if len(seen) == 1 else 2
        return {"raw": _status(status), "prompt_tokens": 3, "completion_tokens": 1}

    result = verify_c2(episode, frame, call)
    assert result["accept"] is True
    assert result["log"]["boxes"][0] == [0, 0, 800, 800]
    assert result["log"]["boxes_judged"] == 2
    assert result["log"]["accepted_box"]["index"] == 1
    assert result["log"]["no_box"] is False
    assert result["log"]["localize_status"] == "boxes"
    assert result["log"]["fallback"] is False
    assert result["log"]["localize_raw"]
    assert [item["status"] for item in result["log"]["box_results"]] == [0, 2]
    assert "contrastive" in seen[0]
    assert "Do not ask about other objects." in seen[0]
    assert "c1_perception_system" not in seen[0]
    roles = [item["role"] for item in result["log"]["calls"]]
    assert roles[:2] == ["gate", "localize"]
    assert roles.count("localize") == 1
    assert roles.count("questioner") == 2
    asked = {"n": 0}

    def first_accepts(messages, max_tokens):
        text = text_of(messages)
        if "Reply only yes or no" in text:
            return {"raw": "yes", "prompt_tokens": 1, "completion_tokens": 1}
        if "output the bbox coordinates in JSON format" in text:
            return {"raw": json.dumps({"objects": [
                {"bbox_2d": [0, 0, 100, 100]},
                {"bbox_2d": [0, 0, 900, 900]},
            ]}), "prompt_tokens": 1, "completion_tokens": 1}
        asked["n"] += 1
        return {"raw": _status(2), "prompt_tokens": 1, "completion_tokens": 1}

    stopped = verify_c2(episode, frame, first_accepts)
    assert stopped["accept"] is True
    assert stopped["log"]["boxes_judged"] == 1
    assert stopped["log"]["accepted_box"]["index"] == 0
    assert asked["n"] == 1

    empty = verify_c2(episode, frame, lambda messages, max_tokens: {
        "raw": '{"objects": []}' if "output the bbox coordinates in JSON format" in str(messages[-1]["content"]) else "yes",
        "prompt_tokens": 1, "completion_tokens": 1,
    })
    assert empty["accept"] is False and empty["log"]["no_box"] is True
    assert empty["log"]["localize_status"] == "empty"
    assert empty["log"]["fallback"] is True

    rejected = verify_c2(episode, frame, lambda messages, max_tokens: {
        "raw": "no", "prompt_tokens": 1, "completion_tokens": 1,
    })
    assert rejected["accept"] is False and rejected["log"]["no_box"] is False
    assert rejected["log"]["localized"] is False
    encoded = wire_messages([{"role": "user", "content": [{"type": "image_bytes", "data": b"abc"}]}])
    assert encoded[0]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_parse_fail_falls_back_to_the_frozen_frame_check(tmp_path):
    from PIL import Image
    from verifiers import verify_c2
    image = Image.new("RGB", (20, 20), "white")
    frame = tmp_path / "frame.jpg"
    image.save(frame)
    seen = []

    def call(messages, max_tokens):
        content = messages[-1]["content"]
        text = content if isinstance(content, str) else " ".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
        if "not 2D image boxes" in text or "output the bbox coordinates in JSON format" in text:
            return {"raw": "not json", "prompt_tokens": 1, "completion_tokens": 1}
        if isinstance(content, list):
            if "Reply only yes or no" in text:
                return {"raw": "yes", "prompt_tokens": 1, "completion_tokens": 1}
            assert any(part.get("type") == "image_path" for part in content)
            return {"raw": "Yes.", "prompt_tokens": 1, "completion_tokens": 1}
        seen.append(messages[0]["content"])
        return {"raw": _status(2), "prompt_tokens": 1, "completion_tokens": 1}

    result = verify_c2(_episode(), frame, call)
    assert result["accept"] is True
    assert result["log"]["localize_status"] == "invalid_after_retry"
    assert result["log"]["localize_final"] == "parse_fail"
    assert result["log"]["localize_attempts"] == ["parse_fail", "parse_fail", "parse_fail"]
    assert result["log"]["localize_reasks"] == 2
    assert result["log"]["invalid_after_retry"] is True
    assert result["log"]["no_box"] is False
    assert result["log"]["fallback"] is True
    assert result["log"]["localize_raw"] == "not json"
    assert [item["role"] for item in result["log"]["calls"]].count("localize") == 3
    assert "Several objects of the target type may be in view." in seen[0]
    assert "Do not ask about other objects." not in seen[0]


def test_c2_reasks_a_3d_reply_and_does_not_judge_it(tmp_path):
    from PIL import Image
    from verifiers import LOCALIZE_REASK, verify_c2
    image = Image.new("RGB", (20, 20), "white")
    frame = tmp_path / "frame.jpg"
    image.save(frame)
    three = [0.1, 0.2, 1.5, 0.2, 0.2, 0.2, 0, 0, 0]
    first = json.dumps([{"bbox_2d": three, "label": "mug"}])
    second = json.dumps([{"bbox_2d": [10, 20, 30, 40], "label": "mug"}])
    seen = []

    def call(messages, max_tokens):
        content = messages[-1]["content"]
        text = content if isinstance(content, str) else " ".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
        if "Reply only yes or no" in text:
            return {"raw": "yes", "prompt_tokens": 1, "completion_tokens": 1}
        if "output the bbox coordinates in JSON format" in text:
            return {"raw": first, "prompt_tokens": 4, "completion_tokens": 4}
        if text == LOCALIZE_REASK:
            seen.append(messages)
            return {"raw": second, "prompt_tokens": 2, "completion_tokens": 2}
        if isinstance(content, list):
            return {"raw": "Yes.", "prompt_tokens": 1, "completion_tokens": 1}
        return {"raw": _status(2), "prompt_tokens": 1, "completion_tokens": 1}

    result = verify_c2(_episode(), frame, call)
    assert result["accept"] is True
    assert result["log"]["localize_attempts"] == ["3d", "2d"]
    assert result["log"]["localize_reasks"] == 1
    assert result["log"]["localize_final"] == "2d"
    assert result["log"]["localize_status"] == "boxes"
    assert result["log"]["fallback"] is False
    assert result["log"]["boxes"] == [[10, 20, 30, 40]]
    assert result["log"]["localize_3d"] == [{"raw": first, "boxes": [three]}]
    assert three not in result["log"]["boxes"]
    assert seen[0][1]["role"] == "assistant" and seen[0][1]["content"] == first
    assert seen[0][2] == {"role": "user", "content": LOCALIZE_REASK}
    assert seen[0][0]["content"][0]["type"] == "image_path"
    swapped = json.dumps([{"bbox_2d": [40, 30, 10, 20], "label": "mug"}])

    def unordered(messages, max_tokens):
        content = messages[-1]["content"]
        text = content if isinstance(content, str) else " ".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
        if "Reply only yes or no" in text:
            return {"raw": "yes", "prompt_tokens": 1, "completion_tokens": 1}
        if "output the bbox coordinates" in text or text == LOCALIZE_REASK:
            return {"raw": swapped, "prompt_tokens": 1, "completion_tokens": 1}
        return {"raw": "yes", "prompt_tokens": 1, "completion_tokens": 1}

    rejected = verify_c2(_episode(), frame, unordered)
    assert rejected["log"]["localize_status"] == "invalid_after_retry"
    assert rejected["log"]["localize_final"] == "2d"
    assert rejected["log"]["boxes"] == []
    assert rejected["log"]["localize_reasks"] == 2
    assert rejected["log"]["fallback"] is True


def test_localize_error_is_a_frame_error_and_does_not_ask(tmp_path):
    from PIL import Image
    from judge_offline import LocalizeGuard, _decide, localize_stop, localize_valid_stop
    from verifiers import VERIFIERS, verify_c2
    image = Image.new("RGB", (20, 20), "white")
    frame = tmp_path / "frame.jpg"
    image.save(frame)
    asked = {"n": 0}

    def call(messages, max_tokens):
        content = messages[-1]["content"]
        text = content if isinstance(content, str) else " ".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
        if "Reply only yes or no" in text:
            return {"raw": "yes", "prompt_tokens": 1, "completion_tokens": 1}
        if "output the bbox coordinates in JSON format" in text:
            return {"raw": "", "error": "timed out", "prompt_tokens": 1, "completion_tokens": 1}
        asked["n"] += 1
        return {"raw": _status(2), "prompt_tokens": 1, "completion_tokens": 1}

    result = verify_c2(_episode(), frame, call)
    assert result["accept"] is False
    assert result["log"]["frame_error"] == "timed out"
    assert "localize_status" not in result["log"]
    assert result["log"]["fallback"] is False
    assert result["log"]["localize_raw"] == ""
    assert asked["n"] == 0

    def boom(*args, **kwargs):
        raise TimeoutError("read timed out")

    old = VERIFIERS["c2"]
    VERIFIERS["c2"] = boom
    try:
        accept, log = _decide("c2", tmp_path, None, "qwen3-vl-plus")(
            _episode(), {"frame": frame.name, "step": 1, "roles": {}},
        )
    finally:
        VERIFIERS["c2"] = old
    assert accept is False
    assert "read timed out" in log["frame_error"]
    assert localize_stop(2, 9, 10) is False
    assert localize_stop(3, 2, 10) is False
    assert localize_stop(3, 3, 10) is True
    assert localize_valid_stop(2, 0, 10) is False
    assert localize_valid_stop(3, 5, 10) is False
    assert localize_valid_stop(3, 4, 10) is True
    guard = LocalizeGuard()
    low = {"localize_valid": 1, "localize_calls": 4, "localize_boxes": 1, "localize_empty": 0, "localize_parse_fail": 0}
    assert guard.note(low) is False
    assert guard.note(low) is False
    assert guard.note(low) is True
    assert "below 50%" in guard.message
    assert "3 of 12" in guard.message


def test_localize_prompts_and_recall_counts():
    from verifiers import c2_localize_prompt, grounding_prompt, image_box_prompt, localize_prompt, type_word
    from localize_recall import classify_reply, nothing_visible, reply_status, summary_text, target_bin
    p0 = localize_prompt("mug")
    assert p0 == (
        "Find every mug in the image. Reply with JSON only: "
        '{"objects": [{"bbox_2d": [x1, y1, x2, y2]}]}. '
        "Coordinates are 0-1000 normalized. If there is none, reply {\"objects\": []}."
    )
    p1 = grounding_prompt("soap bottle")
    assert p1 == (
        "Locate every soap bottle in the image and output their bounding boxes in JSON "
        'as a list of objects, each with "bbox_2d" (0-1000 normalized) and "label".'
    )
    assert "\\" not in p1
    p2 = image_box_prompt("soap bottle")
    assert p2 == (
        "Locate every soap bottle in the image. Output 2D image boxes only. "
        'Reply with JSON only, as a list of objects, each with "bbox_2d" and "label". '
        '"bbox_2d" must be exactly four numbers [x1, y1, x2, y2], 0-1000 normalized, with x1 < x2 and y1 < y2. '
        "Do not output 3D boxes."
    )
    assert "\\" not in p2
    sent = c2_localize_prompt("mug")
    assert sent == (
        "Locate every mug in this image and output the bbox coordinates in JSON format. "
        "Use 2D image boxes only: each bbox_2d is exactly four numbers [x1, y1, x2, y2], 0-1000 normalized. "
        'Example reply for a different image: [{"bbox_2d": [412, 380, 530, 560], "label": "mug"}]. '
        "If there is none, reply []."
    )
    assert "\\" not in sent
    assert type_word("SoapBottle") == "soap bottle"
    assert reply_status('{"objects": []}') == "empty"
    assert reply_status("not json") == "parse_fail"
    assert reply_status('[{"bbox_2d": [0, 0, 10, 10]}]') == "2d"
    assert reply_status('[{"bbox_2d": [0.1, 0.2, 1.5, 0.2, 0.2, 0.2, 0, 0, 0]}]') == "3d"
    assert reply_status('[{"bbox_2d": [-1, 0, 10, 10]}]') == "mixed"
    assert classify_reply('[{"bbox_2d": [-1, 0, 10, 10]}]')[0] == "mixed"
    assert reply_status("", error="timed out") == "error"
    assert target_bin(500) == "100-999"
    assert target_bin(3000) == "1000-4999"
    assert target_bin(8000) == "5000+"
    assert nothing_visible({"target_px": 0, "distractors": [{"px": 0}]}) is True
    assert nothing_visible({"target_px": 100, "distractors": []}) is False
    rows = [
        {"id": "a", "step": 1, "prompt": "P0", "target_px": 4000, "type": "Mug", "category": "mug", "distractors": [], "raw": '{"objects": []}'},
        {"id": "a", "step": 2, "prompt": "P0", "target_px": 50, "type": "Mug", "category": "mug", "distractors": [{"px": 0}], "raw": '[{"bbox_2d": [0.1, 0.2, 1.5, 0.2, 0.2, 0.2, 0, 0, 0]}]'},
        {"id": "b", "step": 1, "prompt": "P1", "target_px": 1200, "type": "Bowl", "category": "bowl", "distractors": [], "raw": "nope"},
    ]
    text = summary_text(rows)
    assert "2D 0. 3D 1. mixed 0. empty 1. parse_fail 0." in text
    assert "Nothing visible: 1 frames, 1 with a box." in text
    assert "px 4000" in text
    assert '{"objects": []}' in text
