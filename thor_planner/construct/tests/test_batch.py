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
