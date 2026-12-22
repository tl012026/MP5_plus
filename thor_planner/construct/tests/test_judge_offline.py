"""Keyword dimensions, frame labels, and the no-distance gate. No network and no simulator."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import judge_offline
import record_trajectories
import run_live as live
from verifiers import question_dimension, verify_gated_nodist


def test_two_in_four_uses_consecutive_target_views():
    def step(px, dist):
        return {"roles": {"target": {"px": px, "dist": dist}}}

    close = step(100, 1.5)
    far = step(10, 3.0)
    assert record_trajectories.two_in_four([close, far, close])
    assert not record_trajectories.two_in_four([close, far, far, far, close])
    assert record_trajectories.two_in_four([far, close, far, close])


def test_select_episodes_keeps_file_order():
    rows = [
        {"id": "seed0"},
        {"id": "seed1", "regenerated": True},
        {"id": "seed2"},
    ]
    assert [row["id"] for row in judge_offline.select_episodes(rows, ["seed2", "seed0"])] == ["seed0", "seed2"]
    assert [row["id"] for row in judge_offline.select_episodes(rows, regenerated=True)] == ["seed1"]


def test_question_dimensions():
    assert question_dimension("How far is the mug closest to you from the camera, in meters?") == "distance"
    assert question_dimension("Is the mug closest to you open or closed?") == "open"
    assert question_dimension("Is the mug closest to you turned on or off?") == "on"
    assert question_dimension("Is the mug closest to you dirty or clean?") == "dirty"
    assert question_dimension("Is the mug closest to you filled or empty?") == "filled"
    assert question_dimension("Is the mug closest to you on the counter?") == "support"
    assert question_dimension("Is the mug closest to you next to the toaster?") == "near"
    assert question_dimension("Which mugs are visible?") == "object"
    assert question_dimension("Is the lamp to the left of the window?") == "other"


def test_frame_labels_and_nearest_role():
    positive = {"step": 2, "roles": {"target": {"px": 100, "dist": 1.5}, "d_dirty": {"px": 10, "dist": 0.2}}}
    log = {"qa_trace": [{"question": "Which mugs are visible?", "answer": "one"}], "calls": [
        {"role": "gate", "raw": " yes "}]}
    row = judge_offline.classify_frame(True, positive, log)
    assert row["label"] == "correct_accept" and row["positive"] and row["gate_answer"] == "yes"
    assert row["dimension"] == "object"
    reject = judge_offline.classify_frame(False, positive, log)
    assert reject["label"] == "wrong_reject" and reject["dimension"] == "object"
    wrong = {"step": 3, "roles": {"target": {"px": 40, "dist": 2.0}, "d_dirty": {"px": 120, "dist": 0.4}}}
    missed = judge_offline.classify_frame(True, wrong, {"qa_trace": [], "calls": []})
    assert missed["label"] == "wrong_accept"
    assert missed["nearest_role"] == "d_dirty" and missed["nearest_dist"] == 0.4
    assert missed["dimension"] == "other"
    assert judge_offline.classify_frame(False, wrong, {"qa_trace": [], "calls": []})["label"] == "correct_reject"


def test_summary_table_counts_dimensions(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "seed1_active.json").write_text(json.dumps({
        "id": "seed1", "config": "active", "outcome": "success",
        "classification": {
            "wrong_reject": {"object": 2}, "wrong_accept": {"support": 1},
            "positive": 4, "gate_yes": 0, "gate_no": 0, "gate_other": 0,
            "distance_questions": 1,
        },
    }))
    (results / "seed1_gated_nodist.json").write_text(json.dumps({
        "id": "seed1", "config": "gated_nodist", "outcome": "no_stop",
        "classification": {
            "wrong_reject": {"distance": 1}, "wrong_accept": {},
            "positive": 3, "gate_yes": 2, "gate_no": 1, "gate_other": 0,
            "distance_questions": 1,
        },
    }))
    judge_offline.write_summary(tmp_path, ["active", "gated_nodist"])
    text = (tmp_path / "summary.md").read_text()
    assert "| object | 2 | 0 |" in text
    assert "| support | 0 | 1 |" in text
    assert "| distance | 1 | 0 |" in text
    assert "Gate yes: 2. Gate no: 1." in text


def test_snapshot_stops_at_the_step_budget():
    def event(number):
        return NS(
            frame=number,
            metadata={
                "agent": {"position": {"x": 0.0, "y": 0.9, "z": float(number)}, "rotation": {"y": 30.0}},
                "objects": [],
            },
        )

    saved = []

    def save_frame(frame, rel):
        saved.append((frame, rel))

    rows = record_trajectories.snapshot_steps(
        (event(n) for n in range(1, 6)), {"roles": {}}, "seed1", save_frame, 3,
    )
    assert [row["step"] for row in rows] == [1, 2, 3]
    assert rows[2]["agent_yaw"] == 30.0
    assert saved[0][1] == "frames/seed1/0001.jpg"


def test_nodist_gate_blocks_the_questioner_until_yes(tmp_path, monkeypatch):
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"image")
    monkeypatch.setattr(live, "_save_jpg", lambda *args: None)
    prompts = []

    def reply(raw):
        return NS(choices=[NS(message=NS(content=raw))], usage=NS(prompt_tokens=1, completion_tokens=1))

    def create(**kwargs):
        text = kwargs["messages"][0]["content"]
        if isinstance(text, list):
            text = " ".join(part.get("text", "") for part in text)
        prompts.append(text)
        if "Reply only yes or no" in text:
            return reply("no")
        return reply('{"status": 0, "query": {"type": "", "question": ""}}')

    client = NS(chat=NS(completions=NS(create=Mock(side_effect=create))))
    result = verify_gated_nodist({"type": "Mug"}, frame, client=client, model="test")
    assert result["accept"] is False
    assert client.chat.completions.create.call_count == 1
    assert result["log"]["distance_questions"] == []

    prompts.clear()
    answers = iter([
        "yes",
        json.dumps({"status": 1, "query": {"type": "distance", "question": "How far is the mug in meters?"}}),
        "1.2 m",
        json.dumps({"status": 0, "query": {"type": "", "question": ""}}),
    ])

    def capture(**kwargs):
        text = kwargs["messages"][0]["content"]
        if isinstance(text, list):
            text = " ".join(part.get("text", "") for part in text)
        prompts.append(text)
        return reply(next(answers))

    client.chat.completions.create.side_effect = capture
    passed = verify_gated_nodist({"type": "Mug", "task_text": "Find the mug."}, frame, client=client, model="test")
    assert "Do not ask any question about distance." in prompts[1]
    assert "Ask about the distance condition explicitly" not in prompts[1]
    assert passed["log"]["distance_questions"] == ["How far is the mug in meters?"]


def _accept_all(episode, frame, http=None, client=None, model=None, extra_body=None, step=None):
    _accept_all.seen.append(extra_body)
    return {
        "accept": True, "qa_trace": [],
        "log": {"decision": "stop", "calls": [], "tokens": 0, "rounds": 1},
    }


def test_stop_window_and_thinking_flag_reach_the_verifier(tmp_path, monkeypatch):
    _accept_all.seen = []
    monkeypatch.setitem(judge_offline.VERIFIERS, "gated_nodist", _accept_all)
    episode = {
        "id": "L1_001_FloorPlan26",
        "steps": [
            {"step": 1, "frame": "frames/a.jpg", "roles": {"target": {"px": 0, "dist": 3.0}}},
            {"step": 6, "frame": "frames/b.jpg", "roles": {"target": {"px": 0, "dist": 3.0}}},
        ],
    }
    wide = judge_offline.judge_episode(
        episode, "gated_nodist", tmp_path, object(), "qwen3-vl-plus",
        tmp_path / "wide.jsonl", confirm_k=2, confirm_window=10, max_frames=300,
        extra_body={"enable_thinking": False},
    )
    assert wide["stop_step"] == 6
    assert wide["frames_sent"] == 2
    assert _accept_all.seen == [{"enable_thinking": False}, {"enable_thinking": False}]
    narrow = judge_offline.judge_episode(
        episode, "gated_nodist", tmp_path, object(), "qwen3-vl-plus",
        tmp_path / "narrow.jsonl", confirm_k=2, confirm_window=4, max_frames=300,
        extra_body={"enable_thinking": False},
    )
    assert narrow["stop_step"] is None
    assert narrow["outcome"] == "no_stop"
    trace = (tmp_path / "wide.jsonl").read_text().strip().splitlines()
    assert len(trace) == 2
    assert json.loads(trace[0])["label"] == "wrong_accept"


def test_summary_reads_task_ids_and_the_requested_window(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "L1_001_FloorPlan26_gated_nodist.json").write_text(json.dumps({
        "id": "L1_001_FloorPlan26", "config": "gated_nodist", "outcome": "success",
        "classification": {
            "wrong_reject": {"object": 1}, "wrong_accept": {},
            "positive": 1, "gate_yes": 1, "gate_no": 0, "gate_other": 0,
            "distance_questions": 0,
        },
    }))
    judge_offline.write_summary(tmp_path, ["gated_nodist"], confirm_k=2, confirm_window=10)
    text = (tmp_path / "summary.md").read_text()
    assert "Stop rule: 2 accepts inside 10 frames." in text
    assert "Episodes 1." in text
    assert "| object | 1 | 0 |" in text


def test_compare_runs_table_and_mcnemar(tmp_path):
    from compare_runs import load_jsonl, load_results, load_traces, report
    c_path = tmp_path / "c.jsonl"
    c_path.write_text("\n".join([
        json.dumps({"id": "a", "outcome": "success", "calls": 10, "total_tokens": 100}),
        json.dumps({"id": "b", "outcome": "false_stop", "calls": 30, "total_tokens": 300}),
    ]) + "\n")
    gated = tmp_path / "gated" / "results"
    v3 = tmp_path / "v3" / "results"
    gated.mkdir(parents=True)
    v3.mkdir(parents=True)
    (gated / "a_gated.json").write_text(json.dumps({"id": "a", "outcome": "no_stop", "calls": 4, "total_tokens": 40}))
    (gated / "b_gated.json").write_text(json.dumps({"id": "b", "outcome": "no_stop", "calls": 6, "total_tokens": 60}))
    (gated / "c_gated.json").write_text(json.dumps({"id": "c", "outcome": "success", "calls": 8, "total_tokens": 80}))
    final = {"2d": 1, "3d": 2, "mixed": 0, "empty": 1, "parse_fail": 0}
    attempts = {"2d": 1, "3d": 4, "mixed": 0, "empty": 1, "parse_fail": 0}
    for episode_id, outcome in (("a", "success"), ("b", "success"), ("c", "success")):
        (v3 / (episode_id + "_c2.json")).write_text(json.dumps({
            "id": episode_id, "outcome": outcome, "calls": 12, "total_tokens": 120,
            "localize_final_counts": final, "localize_attempt_counts": attempts,
            "localize_reasks": 2, "localize_boxes": 1, "localize_empty": 1,
            "localize_parse_fail": 0, "fallback_frames": 1, "localize_valid": 2,
            "localize_calls": 4, "localize_invalid": 2,
            "stage_calls": {"gate": 3, "localize": 6}, "stage_tokens": {"gate": 30, "localize": 60},
        }))
    trace = tmp_path / "v3" / "trace"
    trace.mkdir()
    (trace / "a_c2.jsonl").write_text(json.dumps({
        "localize_status": "boxes", "label": "correct_accept", "positive": True, "fallback": False,
    }) + "\n" + json.dumps({
        "localize_status": "invalid_after_retry", "label": "wrong_accept", "positive": False, "fallback": True,
    }) + "\n")
    text = report(
        {"C": load_jsonl([c_path]), "gated": load_results(tmp_path / "gated"), "v3": load_results(tmp_path / "v3")},
        {"v3": load_traces(tmp_path / "v3")},
    )
    assert text.splitlines()[0] == "task\tC\tgated\tper-instance v3"
    assert "a\tsuccess\tno_stop\tsuccess" in text
    assert "b\tfalse_stop\tno_stop\tsuccess" in text
    assert "c\t-\tsuccess\tsuccess" in text
    assert "McNemar gated vs v3, success vs not. Paired 3. Gated only 0. v3 only 2. n 2. p 0.500000 (2/4)." in text
    assert "Final: 2d 3. 3d 6. mixed 0. empty 3. parse_fail 0." in text
    assert "per-instance v3 box path: frames 1. positive 1. correct accept 1. wrong accept 0. correct reject 0. wrong reject 0. correct 1/1." in text
    assert "per-instance v3 fallback: frames 1. positive 0. correct accept 0. wrong accept 1. correct reject 0. wrong reject 0. correct 0/1." in text
    assert "Mean calls per task: C 20.0, gated 6.0, per-instance v3 12.0" in text
