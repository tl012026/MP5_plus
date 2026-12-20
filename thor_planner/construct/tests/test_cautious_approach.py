"""No credentials, AI2-THOR or external model calls required."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import approach_vision as vision
import cautious_approach as ca
import run_cautious_approach as runner


def frame(n, yaw=0):
    return ca.Frame(n, Path(f"{n}.jpg"), (0, 1, 0), yaw)


def test_window_includes_current_frame():
    for step, expected in [(10, True), (11, False)]:
        memory = ca.TargetMemory()
        first = frame(1)
        assert memory.vote(first, True) is None
        for j in range(2, step):
            assert memory.vote(frame(j), False) is None
        assert memory.vote(frame(step), True) == (first if expected else None)
        memory.clear()
        assert memory.vote(frame(step + 1), True) is None


class Client:
    def __init__(self, answers):
        self.chat = NS(completions=self)
        self.requests = []
        self.answers = iter(answers)

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return NS(choices=[NS(message=NS(content=next(self.answers)))])


def raw(path, yaw):
    path.write_bytes(path.name.encode())
    return dict(
        frame=str(path),
        agent_pos=dict(x=0, y=1, z=0),
        agent_yaw=yaw,
        roles={"target": "SECRET_LABEL"},
    )


@pytest.mark.parametrize("policy,reason", [("cautious", "conflict"), ("G", "complete")])
def test_real_qa_and_two_matching_calls(tmp_path, policy, reason):
    qa = [
        "yes",
        '{"status": 1, "question": "Is the cup clean?"}',
        "Clean.",
        '{"status": 1, "question": "How far?"}',
        "1.3 m.",
        '{"status": 2}',
    ]
    missed = '{"same":false,"A":null,"B":null}'
    api = Client(qa + qa + ["[]", missed, missed, "{}"])
    scan = [raw(tmp_path / "a.jpg", 0), raw(tmp_path / "b.jpg", 90)]
    moves = []

    def move(angle, n):
        moves.append(angle)
        return raw(tmp_path / f"local{n}.jpg", 78 if n == 3 else 90), True

    report = ca.control(api, "Cup", "Find a clean cup.", scan, move, policy=policy)
    assert report["reason"] == reason
    assert moves == ([-12] if policy == "cautious" else [-12, 12, None, None])
    assert report["calls"] == len(api.requests) == (15 if policy == "cautious" else 16)
    assert all(
        req["model"] == vision.MODEL and req["extra_body"] == {"enable_thinking": False}
        for req in api.requests
    )
    assert "Clean." in json.dumps(api.requests[3])
    assert "SECRET_LABEL" not in json.dumps(api.requests)
    assert [req.get("max_tokens") for req in api.requests[12:15]] == [384, 240, 240]
    # The second check compares the trigger view with the peek, not the first positive.
    pairs = [req["messages"][0]["content"] for req in api.requests[13:15]]
    assert pairs[0][3] == pairs[1][1] and pairs[1][3] != pairs[1][1]


def test_consistent_recheck_continues_and_brakes():
    eyes = Mock()
    eyes.vote.return_value = True
    eyes.depth.return_value = 2.25
    eyes.boxes.side_effect = [
        dict(same=False, B=None),
        dict(same=True, A=[300, 400, 500, 600], B=[420, 400, 580, 600]),
    ]
    eyes.leaving.return_value = True
    planner = ca.Planner(eyes, "RF", 2.25, "cautious")
    assert planner.decide(frame(1), ca.EXPLORE, True) == ca.EXPLORE
    peek = planner.decide(frame(2, 90), ca.EXPLORE, True)
    assert peek.reason == "peek"
    step = planner.decide(frame(3, 78), peek, True)
    assert step == ca.FORWARD
    assert planner.decide(frame(4, 78), step, True).reason == "brake"


def test_far_and_blocked_share_one_retry():
    eyes = Mock()
    eyes.vote.return_value = True
    eyes.depth.return_value = 2.26
    planner = ca.Planner(eyes, "RF", 2.25, "cautious")
    for n in (1, 2, 3):
        assert planner.decide(frame(n), ca.EXPLORE, True) == ca.EXPLORE
    assert planner.branch == "F"
    assert planner.decide(frame(4), ca.EXPLORE, True) == ca.FORWARD
    assert planner.decide(frame(5), ca.FORWARD, False).reason == "blocked"
    assert eyes.depth.call_count == 1


def test_blocked_first_move_resets_heading_before_scanning():
    eyes = Mock()
    eyes.vote.return_value = True
    eyes.depth.return_value = None
    planner = ca.Planner(eyes, "RF", 2.25, "cautious")
    planner.decide(frame(1, 350), ca.EXPLORE, True)
    aim = planner.decide(frame(2, 10), ca.EXPLORE, True)
    assert aim.angle == -10
    forward = planner.decide(frame(3), aim, True)
    reset = planner.decide(frame(4), forward, False)
    assert reset.angle == 10 and reset.reason == "reset"
    assert planner.decide(frame(5, 10), reset, True) == ca.EXPLORE
    assert planner.branch == "R" and planner.memory.last is None and planner.pair == []


def test_budget_applies_to_approach():
    eyes = Mock()
    eyes.vote.return_value = True
    planner = ca.Planner(eyes, "S", 2.25, "cautious")
    planner.decide(frame(299), ca.EXPLORE, True)
    assert planner.decide(frame(300), ca.EXPLORE, True).reason == "budget"


def test_invalid_predictions_and_request_failure(monkeypatch):
    assert not vision.decode("not json")["same"]
    assert not vision.decode('{"same":true,"A":[1,2,1,2],"B":null}')["same"]
    assert vision.parse_depth_boxes('[{"bbox_3d":[0,0,NaN,1,1,1,0,0,0]}]') == []
    monkeypatch.setattr(vision.verifiers, "complete", lambda *a, **kw: dict(error="no reply"))
    with pytest.raises(RuntimeError):
        vision.Percipient(Client([]), "Cup", "Find the cup.").vote(frame(1))


def test_runner_does_not_send_labels_to_navigation(tmp_path, monkeypatch):
    # Exercise CLI, actual Frontier scan, final evaluation and file writes.
    def event(yaw):
        return NS(
            frame=str(yaw).encode(),
            metadata=dict(
                lastActionSuccess=True,
                objects=[],
                agent=dict(position=dict(x=0, y=1, z=0), rotation=dict(y=yaw)),
            ),
        )

    sim = NS(c=NS(last_event=event(0), stop=Mock()))

    def step(action, degrees):
        assert action == "RotateRight" and degrees == 36
        sim.c.last_event = event(sim.c.last_event.metadata["agent"]["rotation"]["y"] + 36)
        return sim.c.last_event

    sim.c.step = step
    client = Client(["no"] * 10)
    client.close = Mock()
    monkeypatch.setitem(sys.modules, "openai", NS(OpenAI=lambda **kw: client))
    monkeypatch.setenv("DASHSCOPE_API_KEY", "offline")
    monkeypatch.setattr(runner.bg, "load_package", lambda: NS(Sim=lambda: sim, rng=Mock()))
    task = dict(
        type="Cup", task_text="Find the cup.", scene="Demo", roles={"target": "SECRET_LABEL"}
    )
    monkeypatch.setattr(runner.batch, "build_attempt", lambda *a: (task, [dict(x=0, z=0)], "ok"))
    monkeypatch.setattr(runner.live, "_save_jpg", lambda raw, path: path.write_bytes(raw))
    out = tmp_path / "trial"
    runner.main(["--room", "kitchen", "--level", "1", "--seed", "1", "--output", str(out)])
    result = json.loads((out / "result.json").read_text())
    assert result["policy"] == "cautious" and result["outcome"] == "no_stop"
    assert len((out / "trace.jsonl").read_text().splitlines()) == result["calls"] == 10
    assert "SECRET_LABEL" not in json.dumps(client.requests)
    client.close.assert_called_once()
    sim.c.stop.assert_called_once()
