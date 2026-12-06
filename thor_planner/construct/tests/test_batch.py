"""Batch summary, task description, and live view files. No simulator and no network."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_batch_eval
import run_min_integrated as runner


def test_summary_covers_only_configs_that_ran(tmp_path):
    saved = dict(run_batch_eval.CONFIGS)
    try:
        run_batch_eval.CONFIGS.clear()
        run_batch_eval.CONFIGS["gated_only"] = ("gated_active", 0)
        root = tmp_path / "only"
        (root / "raw").mkdir(parents=True)
        (root / "tasks").mkdir()
        row = {"seed": 3000, "config": "gated_only", "status": "error", "outcome": None}
        (root / "raw" / "seed3000_gated_only.json").write_text(json.dumps(row))
        assert run_batch_eval.summarize(root, [3000]) == 0
        text = (root / "summary.md").read_text()
        assert "| gated_only |" in text
        assert "active comparison" not in text

        run_batch_eval.CONFIGS.clear()
        run_batch_eval.CONFIGS["active"] = ("active", 0)
        run_batch_eval.CONFIGS["gated_approach"] = ("gated_active", 1)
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


def _use_configs(names):
    saved = dict(run_batch_eval.CONFIGS)
    run_batch_eval.CONFIGS.clear()
    for name in names:
        run_batch_eval.CONFIGS[name] = saved[name]
    return saved


def _gt_row(seed, outcome=None, status="complete", message=None):
    row = {"seed": seed, "config": "gt", "status": status, "outcome": outcome}
    if message is not None:
        row["error"] = {"message": message}
    return row


def test_gt_filter_retries_until_gt_succeeds(tmp_path, monkeypatch):
    saved = _use_configs(("gt", "gated_approach"))
    calls = []

    def fake_run_seed(root, seeds, seed, model, runner, mc, cell=None, cell_index=None,
                      attempt=None, no_thinking=False):
        calls.append(attempt)
        outcome = "success" if attempt == 1 else "false_stop"
        run_batch_eval.save(run_batch_eval.raw(root, seed, "gt"), _gt_row(seed, outcome))

    monkeypatch.setattr(run_batch_eval, "run_seed", fake_run_seed)
    root = tmp_path / "cells"
    (root / "raw").mkdir(parents=True)
    try:
        found = run_batch_eval.run_cell(root, 4, {"room": "kitchen", "level": 2}, "m", None, None, [])
    finally:
        run_batch_eval.CONFIGS.clear()
        run_batch_eval.CONFIGS.update(saved)
    assert calls == [0, 1]
    assert found == 4001
    assert not (root / "unreachable").exists()


def test_gt_filter_records_an_unreachable_cell(tmp_path, monkeypatch):
    saved = _use_configs(("gt", "gated_approach"))

    def fake_run_seed(root, seeds, seed, model, runner, mc, cell=None, cell_index=None,
                      attempt=None, no_thinking=False):
        run_batch_eval.save(run_batch_eval.raw(root, seed, "gt"),
                            _gt_row(seed, status="error", message="task build failed: no_view"))

    monkeypatch.setattr(run_batch_eval, "run_seed", fake_run_seed)
    root = tmp_path / "cells"
    (root / "raw").mkdir(parents=True)
    try:
        found = run_batch_eval.run_cell(root, 7, {"room": "bathroom", "level": 1}, "m", None, None, [])
    finally:
        run_batch_eval.CONFIGS.clear()
        run_batch_eval.CONFIGS.update(saved)
    assert found is None
    record = json.loads((root / "unreachable" / "cell07.json").read_text())
    assert record["status"] == "unreachable" and record["cell"] == 7 and record["attempts"] == 20


def test_without_gt_only_a_failed_build_is_retried(tmp_path, monkeypatch):
    saved = _use_configs(("gated_approach",))
    calls = []
    mode = {"retry_build": True}

    def fake_run_seed(root, seeds, seed, model, runner, mc, cell=None, cell_index=None,
                      attempt=None, no_thinking=False):
        calls.append(attempt)
        if mode["retry_build"] and attempt == 0:
            run_batch_eval.save(run_batch_eval.raw(root, seed, "gated_approach"),
                                {"seed": seed, "config": "gated_approach", "status": "error",
                                 "error": {"message": "task build failed: no_view"}})
            return
        if not mode["retry_build"]:
            run_batch_eval.save(run_batch_eval.raw(root, seed, "gated_approach"),
                                {"seed": seed, "config": "gated_approach", "status": "error",
                                 "error": {"message": "other failure"}})
            return
        (root / "tasks").mkdir(exist_ok=True)
        (root / "tasks" / f"seed{seed}.json").write_text("{}\n")

    monkeypatch.setattr(run_batch_eval, "run_seed", fake_run_seed)
    root = tmp_path / "cells"
    (root / "raw").mkdir(parents=True)
    try:
        built = run_batch_eval.run_cell(root, 1, {"room": "living", "level": 1}, "m", None, None, [])
        mode["retry_build"] = False
        calls.clear()
        stopped = run_batch_eval.run_cell(root, 2, {"room": "living", "level": 1}, "m", None, None, [])
    finally:
        run_batch_eval.CONFIGS.clear()
        run_batch_eval.CONFIGS.update(saved)
    assert built == 1001
    assert stopped is None and calls == [0]
    assert not (root / "unreachable").exists()


def test_saved_start_must_match_the_stored_task(monkeypatch):
    expected = {"scene": "FloorPlan1", "start": {"position": {"x": 1.0}}}
    teleports = []
    sim = NS(step=lambda action, **kwargs: teleports.append(action))
    monkeypatch.setattr(run_batch_eval, "describe", lambda *args: dict(expected))
    assert run_batch_eval.place_saved_start(sim, {}, 1, expected)["scene"] == "FloorPlan1"
    assert teleports == ["Teleport"]
    monkeypatch.setattr(run_batch_eval, "describe", lambda *args: {"scene": "FloorPlan2"})
    try:
        run_batch_eval.place_saved_start(sim, {}, 1, expected)
        raised = False
    except run_batch_eval.TaskMismatch:
        raised = True
    assert raised


def test_only_attempt_runs_that_saved_draw(tmp_path, monkeypatch):
    saved = _use_configs(("active_approach",))
    calls = []

    def fake_run_seed(root, seeds, seed, model, runner, mc, cell=None, cell_index=None,
                      attempt=None, no_thinking=False):
        calls.append(attempt)
        (root / "tasks").mkdir(exist_ok=True)
        (root / "tasks" / f"seed{seed}.json").write_text("{}\n")

    monkeypatch.setattr(run_batch_eval, "run_seed", fake_run_seed)
    root = tmp_path / "cells"
    (root / "raw").mkdir(parents=True)
    try:
        found = run_batch_eval.run_cell(
            root, 13, {"room": "bedroom", "level": 3}, "m", None, None, [], only_attempt=18,
        )
    finally:
        run_batch_eval.CONFIGS.clear()
        run_batch_eval.CONFIGS.update(saved)
    assert calls == [18] and found == 13018


def test_summary_pairs_configs_already_stored(tmp_path):
    saved = _use_configs(("active_approach",))
    root = tmp_path / "shared"
    (root / "raw").mkdir(parents=True)
    (root / "tasks").mkdir()
    for seed, cfg, outcome in (
            (1000, "gt", "success"), (1000, "gated_approach", "false_stop"),
            (2000, "gt", "success"), (2000, "gated_approach", "success")):
        row = {"seed": seed, "config": cfg, "status": "complete", "outcome": outcome,
               "steps": 4, "scene": "FloorPlan1"}
        run_batch_eval.save(run_batch_eval.raw(root, seed, cfg), row)
    try:
        assert run_batch_eval.seeds_for_summary(root, [1000]) == [1000, 2000]
        run_batch_eval.summarize(root, [1000])
        text = (root / "summary.md").read_text()
    finally:
        run_batch_eval.CONFIGS.clear()
        run_batch_eval.CONFIGS.update(saved)
    assert "| seed | room | condition | gt | gated_approach | active_approach |" in text
    assert "2000" in text


def test_summary_keeps_gt_successes_from_other_workers(tmp_path):
    saved = _use_configs(("gt", "gated_approach"))
    root = tmp_path / "shared"
    (root / "raw").mkdir(parents=True)
    (root / "tasks").mkdir()
    run_batch_eval.save(run_batch_eval.raw(root, 1000, "gt"),
                        _gt_row(1000, "success"))
    try:
        assert run_batch_eval.seeds_for_summary(root, [2000]) == [1000, 2000]
    finally:
        run_batch_eval.CONFIGS.clear()
        run_batch_eval.CONFIGS.update(saved)


def test_view_tags_cover_the_requested_frames():
    assert runner.view_tags(1, False, False, False) == ["periodic"]
    assert runner.view_tags(10, True, True, True) == ["periodic", "gate_yes", "accepted", "stop"]
    assert runner.view_tags(11, False, True, False) == ["accepted"]
    assert runner.view_tags(2, False, False, False) == []


def test_trajectory_map_uses_metadata_positions(tmp_path):
    dest = tmp_path / "frames" / "map.jpg"
    runner.save_trajectory_map(
        dest, [(0.0, 0.0), (1.0, 2.0)], {"target": (1.0, 1.0), "d_dirty": (0.2, 1.5)},
    )
    assert dest.read_bytes()[:2] == b"\xff\xd8"
