"""Planner checks with a fake chat client. No simulator and no network."""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import planner
import run_batch_eval
import run_min_integrated as runner


FORBIDDEN = {"roles", "dist", "px", "objectId", "violates", "kinds"}
BODY = {"enable_thinking": False}


def keys_of(node, found):
    if isinstance(node, dict):
        found.update(node)
        for value in node.values():
            keys_of(value, found)
    elif isinstance(node, list):
        for value in node:
            keys_of(value, found)


def test_summary_covers_only_configs_that_ran(tmp_path):
    saved = dict(run_batch_eval.CONFIGS)
    try:
        run_batch_eval.CONFIGS.clear()
        run_batch_eval.CONFIGS["gated_planner"] = ("gated_active", 0, True)
        root = tmp_path / "only"
        (root / "raw").mkdir(parents=True)
        (root / "tasks").mkdir()
        row = {"seed": 3000, "config": "gated_planner", "status": "error", "outcome": None}
        (root / "raw" / "seed3000_gated_planner.json").write_text(json.dumps(row))
        assert run_batch_eval.summarize(root, [3000]) == 0
        text = (root / "summary.md").read_text()
        assert "| gated_planner |" in text
        assert "active comparison" not in text

        run_batch_eval.CONFIGS.clear()
        run_batch_eval.CONFIGS["active"] = ("active", 0, False)
        run_batch_eval.CONFIGS["gated_approach"] = ("gated_active", 1, False)
        both = tmp_path / "both"
        (both / "raw").mkdir(parents=True)
        (both / "tasks").mkdir()
        for cfg, outcome in (("active", "false_stop"), ("gated_approach", "success")):
            record = {"seed": 1, "config": cfg, "status": "complete", "outcome": outcome,
                      "steps": 4, "total_tokens": 10, "api_calls": 1, "scene": "FloorPlan1"}
            (both / "raw" / f"seed1_{cfg}.json").write_text(json.dumps(record))
        assert run_batch_eval.summarize(both, [1]) == 2
        paired = (both / "summary.md").read_text()
        assert "active comparison" in paired
        assert "**recovered**" in paired
    finally:
        run_batch_eval.CONFIGS.clear()
        run_batch_eval.CONFIGS.update(saved)


def test_describe_accepts_the_live_task_fields():
    class Controller:
        last_event = NS(metadata={"agent": {
            "position": {"x": 0.0, "y": 0.9, "z": 0.0},
            "rotation": {"y": 0.0},
            "cameraHorizon": 30,
            "isStanding": True,
        }})

    class Sim:
        c = Controller()
        objs = []

    task = {
        "scene": "FloorPlan12", "level": 2, "task_text": "Find the mug.", "type": "Mug",
        "kinds": ["dirty"], "req": {"dirty": True}, "anchor": None, "roles": {"target": "mug|1"},
        "spec": {"target": {}},
    }
    row = run_batch_eval.describe(Sim(), task, 1)
    assert row["disabled"] == []
    assert row["lights"] is None
    assert row["object_type"] == "Mug"


def test_simulator_start_returns_when_the_controller_answers():
    class Ready:
        def Sim(self):
            return "controller"

    assert run_batch_eval.start_simulator(Ready(), timeout=1) == "controller"


def test_only_a_failed_build_is_retried():
    assert run_batch_eval.is_build_failure({"error": {"message": "task build failed: no_view"}})
    assert not run_batch_eval.is_build_failure({"error": {"message": "'disabled'"}})
    assert not run_batch_eval.is_build_failure({})


def test_bearing_matches_the_width_checks():
    width, height, fov = 960, 720, 60
    assert bearing_at(480, width, height, fov) == 0.0
    assert bearing_at(960, width, height, fov) == 37.6
    assert bearing_at(720, width, height, fov) == 21.1


def bearing_at(cx, width, height, fov):
    return round(planner.bearing_deg(cx, width, height, fov), 1)


def test_parse_failures_become_empty_or_explore():
    assert planner.parse_localize("not json") == []
    assert planner.parse_localize('{"objects": "nope"}') == []
    assert planner.parse_planner("not json", True)["action"] == "explore"
    assert planner.parse_planner('{"action":"ask","question":"again?"}', False)["action"] == "explore"
    many = {"objects": [
        {"bbox_2d": [0, 0, 2, 2], "distance": "near"},
        {"bbox_2d": [3, 0, 4, 2], "distance": "mid"},
        {"bbox_2d": [5, 0, 6, 2], "distance": "far"},
        {"bbox_2d": [7, 0, 8, 2], "distance": "near"},
    ]}
    assert len(planner.parse_localize(json.dumps(many))) == 3


def test_bbox_convention_follows_the_ground_truth_mask():
    pixels = [{"bbox_2d": [100, 100, 300, 400], "distance": "near"}]
    assert planner.convention_for_frame(pixels, 960, 720, 50000) == "pixels"
    assert planner.convention_for_frame(pixels, 960, 720, 10000) == "norm1000"
    assert planner.convention_for_frame(pixels, 960, 720, 70000) is None
    frames = [
        {"objects": pixels, "width": 960, "height": 720, "gt_pixels": 50000},
        {"objects": pixels, "width": 960, "height": 720, "gt_pixels": 10000},
    ]
    assert planner.convention_from_frames(frames) is None
    assert planner.convention_from_frames([frames[0], dict(frames[0])]) == "pixels"


def test_bbox_scale_is_1000_for_both_8b_names():
    assert planner.BBOX_SCALE["qwen3-vl-8b"] == 1000
    assert planner.BBOX_SCALE["qwen/qwen3-vl-8b-instruct"] == 1000
    assert planner.box_center_x([943, 0, 943, 0], 720, "qwen3-vl-8b") == 943 / 1000 * 720
    try:
        planner.box_center_x([0, 0, 10, 10], 960, "missing-model")
    except RuntimeError as exc:
        assert "unset" in str(exc)
    else:
        raise AssertionError("a model without a scale should raise")


def test_pool_has_no_ground_truth():
    pool = planner.info_pool(
        "Find the mug.", {"x": 0, "z": 0}, 0, 4, 296,
        [{
            "x": 1.0, "z": 0.0, "bin": "near", "gate": True, "accepted": False,
            "qa": ["Q: where?", "A: left"],
            "roles": {"target": "hidden"}, "objectId": "nope", "dist": 0.2, "px": 10,
            "violates": {"d_dirty": "dirty"}, "kinds": ["dirty"],
        }],
        [{"x": 1, "z": 0}], set(),
        {"requested": "scan", "moved": 0, "blocked": False},
        [],
    )
    found = set()
    keys_of(pool, found)
    assert not FORBIDDEN.intersection(found)
    assert pool["candidates"][0]["bearing_now_deg"] == 90.0
    assert pool["candidates"][0]["qa"] == ["Q: where?", "A: left"]


def test_cell_seed_formula():
    assert run_batch_eval.cell_seed(0, 0) == 0
    assert run_batch_eval.cell_seed(4, 2) == 4002
    document = json.loads(
        (Path(__file__).resolve().parents[2] / "construct" / "task_cells.json").read_text()
    )
    assert document["total"] == sum(item["n"] for item in document["counts"])
    assert document["total"] == len(document["cells"])


def test_planner_only_at_three_decision_points(monkeypatch, tmp_path):
    # 12 scan frames, then two move frames: localize every frame and a planner call on 12, 13 and 14.
    replies = []
    for step in range(1, 15):
        replies.append('{"objects":[]}')
        if step in (12, 13, 14):
            replies.append([
                '{"action":"go","bearing_deg":0,"meters":0.5}',
                '{"action":"go","bearing_deg":0,"meters":0.25}',
                '{"action":"scan"}',
            ][step - 12])
    client = scripted(replies)
    stream, args, task, frame = scene(monkeypatch, tmp_path, client)
    result = runner.evaluate(stream, task, args, frame, client)
    assert stream.planner_steps == [12, 13, 14]
    assert result["api_calls"] == client.chat.completions.create.call_count == 17
    rows = [json.loads(line) for line in Path(args.step_log).read_text().splitlines()]
    assert [row["step"] for row in rows if "pool" in row] == [12, 13, 14]
    found = set()
    for row in rows:
        keys_of(row.get("pool", {}), found)
    assert not FORBIDDEN.intersection(found)
    for call in client.chat.completions.create.call_args_list:
        assert call.kwargs["extra_body"] == BODY


def test_no_thinking_reaches_every_role(monkeypatch, tmp_path):
    replies = [
        "yes",
        '{"status":1,"question":"Which mug?"}',
        "The dark mug.",
        '{"status":2}',
        '{"objects":[]}',
        '{"action":"ask","question":"Is it the dark one?"}',
        "Yes.",
        '{"action":"explore"}',
    ]
    client = scripted(replies)
    stream, args, task, frame = scene(monkeypatch, tmp_path, client, gated=True)
    stream.queue = [{"op": "rotate"}]
    stream.scan_left = 1
    result = runner.evaluate(stream, task, args, frame, client)
    limits = [call.kwargs.get("max_tokens") for call in client.chat.completions.create.call_args_list]
    assert limits == [8, None, None, None, 200, 200, 150, 200]
    assert all(call.kwargs["extra_body"] == BODY for call in client.chat.completions.create.call_args_list)
    assert result["api_calls"] == 8
    assert stream.planner_steps == [1, 1]
    assert "ask_allowed" in client.chat.completions.create.call_args_list[5].kwargs["messages"][1]["content"]
    second = client.chat.completions.create.call_args_list[7].kwargs["messages"][1]["content"]
    assert '"ask_allowed": false' in second


def test_extra_body_is_omitted_without_the_flag(monkeypatch, tmp_path):
    assert runner.request_body(NS()) is None
    assert runner.request_body(NS(no_thinking=False)) is None
    assert runner.request_body(NS(no_thinking=True)) == BODY
    replies = [
        "yes",
        '{"status":1,"question":"Which mug?"}',
        "The dark mug.",
        '{"status":2}',
        '{"objects":[]}',
        '{"action":"ask","question":"Is it the dark one?"}',
        "Yes.",
        '{"action":"explore"}',
    ]
    client = scripted(replies)
    stream, args, task, frame = scene(
        monkeypatch, tmp_path, client, gated=True, no_thinking=False, body=None,
    )
    stream.queue = [{"op": "rotate"}]
    stream.scan_left = 1
    runner.evaluate(stream, task, args, frame, client)
    assert client.chat.completions.create.call_count == 8
    for call in client.chat.completions.create.call_args_list:
        assert "extra_body" not in call.kwargs


def scripted(replies):
    pending = list(replies)

    def create(**_kwargs):
        content = pending.pop(0)
        return NS(choices=[NS(message=NS(content=content))],
                  usage=NS(prompt_tokens=12, completion_tokens=2))

    return NS(chat=NS(completions=NS(create=Mock(side_effect=create))))


def scene(monkeypatch, tmp_path, client, gated=False, no_thinking=True, body=BODY):
    monkeypatch.setattr(planner, "turn_to", lambda controller, event, tx, tz: event)
    monkeypatch.setattr(
        planner, "shortest_corners",
        lambda controller, event, target: [event.metadata["agent"]["position"], target],
    )
    monkeypatch.setattr(runner.live, "_save_jpg", lambda rgb, path: path.write_bytes(b"img"))
    monkeypatch.setattr(runner.live, "mark_seen", lambda *args: None)

    def snapshot(event, task, number, rel):
        agent = event.metadata["agent"]
        return {
            "step": number,
            "frame": rel,
            "agent_pos": {axis: float(agent["position"][axis]) for axis in "xyz"},
            "agent_yaw": float(agent["rotation"]["y"]),
            "roles": {"target": {"px": 200 if number == 13 else 0, "dist": 1.0 if number == 13 else 3.0,
                                 "objectId": "hidden"}},
        }

    monkeypatch.setattr(runner.live, "_snapshot", snapshot)
    controller = Controller()
    reach = [{"x": 0.0, "y": 0.9, "z": 0.5}]
    task = {
        "task_text": "Find the mug.", "type": "Mug", "instruction": "Find the mug.",
        "roles": {"target": "hidden-object"}, "violates": {"d_dirty": "dirty"}, "kinds": ["dirty"],
    }
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"img")
    log_path = tmp_path / "steps.jsonl"
    stream = planner.PlannerStream(
        controller, reach, task, client, "test-model", body, step_log=log_path, max_steps=14,
    )
    args = NS(
        verifier="gated_active" if gated else "gt", model="test-model", approach_steps=0,
        confirm_k=2, confirm_window=4, max_steps=1 if gated else 14, no_thinking=no_thinking,
        step_log=log_path,
    )
    return stream, args, task, frame


class Controller:
    def __init__(self):
        self.last_event = self._event(0.0, 0.0, 0.0)

    def _event(self, x, z, yaw, success=True):
        return NS(
            frame=b"rgb",
            metadata={
                "lastActionSuccess": success,
                "agent": {
                    "position": {"x": x, "y": 0.9, "z": z},
                    "rotation": {"y": yaw},
                    "cameraHorizon": 30,
                },
                "errorMessage": "",
            },
            instance_masks={},
        )

    def step(self, action=None, degrees=0, moveMagnitude=0, **_kwargs):
        pose = self.last_event.metadata["agent"]
        x = pose["position"]["x"]
        z = pose["position"]["z"]
        yaw = pose["rotation"]["y"]
        if action == "RotateRight":
            yaw = (yaw + degrees) % 360
        elif action == "MoveAhead":
            heading = math.radians(yaw)
            x += moveMagnitude * math.sin(heading)
            z += moveMagnitude * math.cos(heading)
        self.last_event = self._event(x, z, yaw)
        return self.last_event
