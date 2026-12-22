"""Simulator-free checks of the gate, API accounting and physical confirmation frames."""
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_min_integrated as runner


def sdk(answers):
    replies = [NS(choices=[NS(message=NS(content=s))], usage=NS(prompt_tokens=12, completion_tokens=2))
               for s in answers]
    return NS(chat=NS(completions=NS(create=Mock(side_effect=replies))))


def test_gated_keeps_the_original_distance_prompt(tmp_path):
    from verifiers import VERIFIERS, verify_gated_active
    assert VERIFIERS["gated"] is verify_gated_active
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"image")
    prompts = []
    answers = iter(["yes", '{"status": 2, "query": {"type": "", "question": ""}}'])

    def create(**kwargs):
        text = kwargs["messages"][0]["content"]
        if isinstance(text, list):
            text = " ".join(part.get("text", "") for part in text)
        prompts.append(text)
        return NS(choices=[NS(message=NS(content=next(answers)))],
                  usage=NS(prompt_tokens=1, completion_tokens=1))

    client = NS(chat=NS(completions=NS(create=Mock(side_effect=create))))
    result = verify_gated_active({"type": "Mug", "task_text": "Find the mug."}, frame, client=client, model="test")
    assert result["accept"] is True
    assert "Ask about the distance condition explicitly" in prompts[1]
    assert "Do not ask any question about distance." not in prompts[1]


@pytest.mark.parametrize('answer', ['no', 'yes, possibly', ''])
def test_gate_rejects_without_active(tmp_path, answer):
    frame = tmp_path / 'frame.jpg'
    frame.write_bytes(b'image')
    client = sdk([answer])
    result = runner.verify_gated_active({'type': 'Mug'}, frame, client=client, model='test')
    call = client.chat.completions.create
    assert len(call.call_args_list) == 1 and call.call_args.kwargs['max_tokens'] == 8
    assert call.call_args.kwargs['messages'][0]['content'][0]['type'] == 'image_url'
    assert result["qa_trace"] == [] and result["estimated_distance"] is None
    assert not result['accept'] and not result['log']['gate_passed']
    assert result['log']['tokens'] == 14 and result['log']['parse_fail'] == (answer != 'no')


@pytest.mark.parametrize('traced', [False, True])
def test_gate_and_real_active_accounted_together(monkeypatch, tmp_path, traced):
    client = sdk(['no', ' YES ', '{"status":1,"question":"Which mug?"}', 'One mug.', '{"status":2}'])
    frame = tmp_path / 'frame.jpg'
    frame.write_bytes(b'image')
    monkeypatch.setattr(runner.live, '_save_jpg', lambda rgb, path: None)
    monkeypatch.setattr(runner.live, '_snapshot', lambda *a: {'roles':{'target':{'px':200,'dist':1.0}}})
    trace = io.StringIO() if traced else None
    args = NS(verifier='gated_active', model='test', approach_steps=0, max_steps=3, confirm_k=1, confirm_window=4)
    result = runner.evaluate([NS(frame=1), NS(frame=2)], {'type':'Mug','violates':{}}, args, frame, client, trace)
    assert result['success'] and result['stop_step'] == 2
    assert result['gate_skipped_steps'] == [1] and result['gate_passed_steps'] == [2]
    assert [c.kwargs.get('max_tokens') for c in client.chat.completions.create.call_args_list] == [8,8,None,None,None]
    assert result['stage_usage'] == {'gate':dict(api_calls=2,prompt_tokens=24,completion_tokens=4),
                                     'active':dict(api_calls=3,prompt_tokens=36,completion_tokens=6)}
    assert (result['api_calls'],result['prompt_tokens'],result['completion_tokens'],result['total_tokens']) == (5,60,10,70)
    if traced:
        rows = [json.loads(line) for line in trace.getvalue().splitlines()]
        assert [r['role'] for r in rows if r['event']=='call'] == ['gate','gate','questioner','answerer','questioner']


def scene_frame(number, valid):
    return NS(frame=number, metadata={'lastActionSuccess':True}, roles={'target':{'px':200,'dist':1.0 if valid else 3.0}})


@pytest.mark.parametrize('cfg, collision, frames, attempts, moves', [
    (0,False,[1,2,4],0,0), (3,False,[1,2,3],1,1), (3,True,[1,2,4],1,0),
])
def test_pending_accept_approaches_before_next_scan(monkeypatch,tmp_path,cfg,collision,frames,attempts,moves):
    normal = [scene_frame(1,False),scene_frame(2,True),scene_frame(4,True)]
    def explore(c, reach, seen, include_start=True):
        yield from normal if include_start else normal[-1:]
    monkeypatch.setattr(runner,'observations',explore)
    monkeypatch.setattr(runner.live,'mark_seen',lambda *a: None)
    observed = []
    def snapshot(event,*rest):
        observed.append(event.frame)
        return {'roles':event.roles}
    monkeypatch.setattr(runner.live,'_snapshot',snapshot)
    approached = scene_frame(3,True)
    approached.metadata['lastActionSuccess'] = not collision
    sim = NS(step=Mock(return_value=approached))
    stats = dict(approach_attempts=0,approach_moves=0)
    stream = runner.approach_observations(sim,[],stats) if cfg else iter(normal)
    args = NS(verifier='gt',model=None,approach_steps=cfg,confirm_k=2,confirm_window=4,max_steps=3)
    result = runner.evaluate(stream,{'violates':{}},args,tmp_path/'frame.jpg')
    assert observed == frames and result['accepted_steps'] == [2,3] and result['success']
    assert result['api_calls'] == 0 and stats == dict(approach_attempts=attempts,approach_moves=moves)
    if attempts:
        sim.step.assert_called_once_with(action='MoveAhead',moveMagnitude=runner.live.GRID_STEP)


def test_budget_and_resume_after_partial_burst(monkeypatch):
    start, new, resumed = [scene_frame(i,True) for i in (1,2,3)]
    blocked = NS(metadata={'lastActionSuccess':False})
    def explore(c,reach,seen,include_start=True):
        yield start if include_start else resumed
    monkeypatch.setattr(runner,'observations',explore)
    monkeypatch.setattr(runner.live,'mark_seen',lambda *a: None)
    sim=NS(step=Mock(side_effect=[new,blocked]))
    stats=dict(approach_attempts=0,approach_moves=0)
    stream=runner.approach_observations(sim,[],stats)
    assert next(stream) is start and stream.send(3) is new and next(stream) is resumed
    assert stats == dict(approach_attempts=2,approach_moves=1)


@pytest.mark.parametrize("qa, expected", [
    ([("How far is the cup from the camera?", "1.2")], 1.2),
    ([("Estimate its distance in meters.", "It is about 1.2 m away.")], 1.2),
    ([("How far is it?", "1.0 meters"), ("How far now?", "1.35 m"),
      ("Estimate its distance.", "Not visible.")], 1.35),
    ([("Is it in the sink?", "There are 2 cups, 1.2 m apart.")], None),
    ([("How far is the cup from the stove?", "0.1 m")], None),
    ([("How far is the cup closest to you from the stove?", "0.2 m")], None),
    ([("Is it within 1.5 meters?", "Yes, within 1.5 meters.")], None),
    ([("How far is it?", "-1.2 m")], None),
])
def test_active_distance_from_real_answers(tmp_path, qa, expected):
    import verifiers
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"image")
    replies = []
    for question, answer in qa:
        replies.extend([json.dumps({"status": 1, "question": question}), answer])
    client = sdk(replies + ['{"status":2}'])
    result = verifiers.verify_active({"type": "Cup"}, frame, client=client, model="test")
    assert result["estimated_distance"] == expected
    assert result["qa_trace"] == [dict(question=q, answer=a) for q, a in qa]
    assert client.chat.completions.create.call_count == 2 * len(qa) + 1


@pytest.mark.parametrize("distance, attempts", [(0.8, 0), (1.2, 1), (2.1, 0), (None, 0), (1.1, 1), (1.8, 1)])
def test_boundary_motion_feedback(monkeypatch, tmp_path, distance, attempts):
    result, rows, stats = boundary_episode(monkeypatch, tmp_path, distance, reset=False)
    assert result["approach_skipped_by_boundary"] == 1 - attempts
    assert result["approach_trigger_distances"] == ([distance] if attempts else [])
    assert stats == dict(approach_attempts=attempts, approach_moves=attempts)
    assert rows[44]["approach_attempted"] == bool(attempts)
    assert rows[44]["qa_trace"] == [{"question":"How far?", "answer":str(distance)}]
    assert rows[44]["ground_truth"]["nearest_visible_same_type"]["condition_state"] == {"support":"sink"}


@pytest.mark.parametrize("reset, collision, stop", [(False, False, 46), (True, False, None), (True, True, 46)])
def test_approach_reject_window(monkeypatch, tmp_path, reset, collision, stop):
    result, rows, stats = boundary_episode(monkeypatch, tmp_path, 1.2, reset, collision)
    applied = reset and not collision
    assert result["accepted_steps"] == [44, 46] and result["stop_step"] == stop
    assert result["approach_reject_resets"] == int(applied)
    assert rows[44]["approach_attempted"] and rows[44]["approach_succeeded"] == (not collision)
    assert rows[45]["window_reset"] == applied
    assert rows[45]["window_accept_steps"] == ([] if applied else [44])
    assert rows[46]["window_accept_steps"] == ([46] if applied else [44, 46])


def boundary_episode(monkeypatch, tmp_path, distance, reset, collision=False):
    def frame(n):
        ev = scene_frame(n, True)
        ev.metadata["objects"] = [dict(objectId="cup", objectType="Cup", distance=1.0)]
        return ev

    def explore(c, reach, seen, include_start=True):
        yield from (frame(n) for n in (range(1, 47) if include_start else [46]))

    task = dict(type="Cup", roles={"target":"cup"}, violates={}, spec={"target":{"support":"sink"}})
    moved = frame(45)
    moved.metadata["lastActionSuccess"] = not collision
    sim = NS(step=Mock(return_value=moved))
    stats = dict(approach_attempts=0, approach_moves=0)
    monkeypatch.setattr(runner, "observations", explore)
    monkeypatch.setattr(runner.live, "mark_seen", lambda *a: None)
    monkeypatch.setattr(runner.live, "_save_jpg", lambda *a: None)
    monkeypatch.setattr(runner.live, "_snapshot", lambda ev,*a: {"n":ev.frame, "roles":ev.roles})
    def verify(task, path, step, **kwargs):
        return dict(accept=step["n"] in (44,46), estimated_distance=distance,
                    qa_trace=[dict(question="How far?", answer=str(distance))],
                    log=dict(gate_passed=step["n"] >= 44, calls=[], tokens=0))
    monkeypatch.setitem(runner.RUN_VERIFIERS, "gated_active", verify)
    args = NS(model="test", verifier="gated_active", approach_steps=1, approach_mode="boundary",
              reset_window_on_approach_reject=reset, confirm_k=2, confirm_window=4, max_steps=46)
    out = tmp_path / "trace.jsonl"
    with out.open("a") as diagnostic:
        result = runner.evaluate(runner.approach_observations(sim, [], stats), task, args,
                                 tmp_path/"frame.jpg", diagnostic=diagnostic)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["step"] for r in rows] == [44,45,46]
    return result, {r["step"]:r for r in rows}, stats


def test_batch_trace_keeps_every_step_and_the_stop(monkeypatch, tmp_path):
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"image")
    monkeypatch.setattr(runner.live, "_save_jpg", lambda *args: None)

    def snapshot(event, *rest):
        return {"roles": {"target": {"px": 200, "dist": 1.0}},
                "agent_pos": {"x": 1.0, "y": 0.9, "z": float(event.frame)},
                "agent_yaw": 90.0}

    monkeypatch.setattr(runner.live, "_snapshot", snapshot)

    def verify(task, path, step, **kwargs):
        stop = step["agent_pos"]["z"] == 2.0
        return dict(accept=stop, estimated_distance=1.2, qa_trace=[{"question": "q", "answer": "a"}],
                    log=dict(gate_passed=stop, calls=[{"role": "gate", "raw": "yes" if stop else "no",
                             "prompt_tokens": 1, "completion_tokens": 1}], tokens=1))

    monkeypatch.setitem(runner.RUN_VERIFIERS, "active", verify)
    events = [NS(frame=n, metadata={"objects": []}) for n in (1, 2)]
    trace = tmp_path / "trace" / "seed1_active.jsonl"
    args = NS(verifier="active", model="test", approach_steps=0, max_steps=5,
              confirm_k=1, confirm_window=4, trace_path=trace)
    runner.evaluate(events, {"type": "Mug", "violates": {}, "roles": {"target": "mug"}}, args, frame)
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    assert [row["step"] for row in rows] == [1, 2]
    assert rows[0]["gate_answer"] == "no" and rows[0]["accepted"] is False and rows[0]["stopped"] is False
    assert rows[1]["gate_answer"] == "yes" and rows[1]["accepted"] is True and rows[1]["stopped"] is True
    assert rows[0]["qa_trace"] == [{"question": "q", "answer": "a"}]
    assert rows[0]["estimated_distance"] == 1.2
    assert rows[0]["position"] == {"x": 1.0, "y": 0.9, "z": 1.0} and rows[0]["yaw"] == 90.0
    assert rows[1]["position"]["z"] == 2.0 and "ground_truth" in rows[1]
