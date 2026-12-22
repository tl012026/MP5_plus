#!/usr/bin/env python3
"""Tests for eval/creative16_breakdown.py on synthetic episodes: no MineDojo, no network.

python3 tools/test_creative16_breakdown.py
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import logging
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eval"))

import creative16_breakdown as cb  # noqa: E402

logging.getLogger("lfnav.gt.judge").setLevel(logging.ERROR)
CFG = cb.protocol_config()


def frame(entities=(), blocks=(("grass block", 3.0),), biome_id=1, sun=0.95, weather="clear", light=15.0):
    """One perception_call `gt` in the oracle Percipient's format."""
    return {
        "entities": [{"name": n, "distance": d} for n, d in entities],
        "blocks": [{"name": n, "rays": 5, "distance": d} for n, d in blocks],
        "biome_id": biome_id,
        "sun_brightness": sun,
        "weather": weather,
        "light_level": light,
    }


PIG = [("pig", 4.0)]


class SRaTest(unittest.TestCase):
    def test_all_conditions_hold(self):
        ok, missing = cb.sr_a(cb.load_spec("4-4"), frame(entities=PIG), CFG)
        self.assertTrue(ok, missing)

    def test_each_condition_can_fail(self):
        spec = cb.load_spec("4-4")  # pig, near grass, plains, day, clear, sufficient
        cases = {
            "target": frame(entities=[("wolf", 2.0), ("item", 1.0)]),
            "near:grass": frame(entities=PIG, blocks=[("sand", 2.0)]),
            "biome:plains": frame(entities=PIG, biome_id=4),
            "biome:plains:unknown": frame(entities=PIG, biome_id=18),
            "time:day": frame(entities=PIG, sun=0.2),
            "weather:clear": frame(entities=PIG, weather="rain"),
            "brightness:sufficient": frame(entities=PIG, light=7.0),
        }
        for want, gt in cases.items():
            ok, missing = cb.sr_a(spec, gt, CFG)
            self.assertFalse(ok, want)
            self.assertIn(want, missing)

    def test_lfnav_aliases(self):
        # lfnav's grass is the grass block as well as tall grass; tree is log, leaves or wood.
        self.assertTrue(cb.sr_a(cb.load_spec("1-2"), frame(blocks=[("grass block", 6.0)]), CFG)[0])
        self.assertTrue(cb.sr_a(cb.load_spec("1-1"), frame(blocks=[("leaves", 1.0)]), CFG)[0])
        self.assertEqual(cb.class_distance("tree", frame(blocks=[("leaves", 2.5), ("wood", 1.5)]), CFG), 1.5)


class ClassifyTest(unittest.TestCase):
    spec = cb.load_spec("1-4")  # pig, nothing else

    def frames(self, flags):
        return [(2 * i, frame(entities=PIG if f else ())) for i, f in enumerate(flags)]

    def test_categories(self):
        cases = [
            ("self_reported", [0, 0, 1], "A"),
            ("self_reported", [0, 1, 0], "B"),
            ("timeout", [0, 1, 0], "C"),
            ("timeout", [0, 0, 0], "D"),
            ("death", [0, 1], "E"),
            ("error", [], "X"),
        ]
        for outcome, flags, want in cases:
            row = cb.classify({"outcome": outcome}, self.frames(flags), self.spec, CFG, "")
            self.assertEqual(row["category"], want, (outcome, flags))

    def test_api_error_is_not_judged(self):
        log = "error_code=402 error_message='Insufficient credits'\n"
        row = cb.classify({"outcome": "timeout"}, self.frames([0]), self.spec, CFG, log)
        self.assertEqual(row["category"], "X")

    def test_frames_and_never_met(self):
        row = cb.classify({"outcome": "timeout"}, self.frames([0, 0]), self.spec, CFG, "")
        self.assertEqual((row["frames"], row["first_met_frame"], row["never_met"]), (2, None, "target"))

    def test_stop_after_passing_a_met_frame(self):
        row = cb.classify({"outcome": "self_reported"}, self.frames([1, 0, 1]), self.spec, CFG, "")
        got = (row["category"], row["first_met_frame"], row["stop_frame"], row["met_before_stop"])
        self.assertEqual(got, ("A", 0, 4, 1))
        self.assertEqual(row["stop_target_dist"], 4.0)
        summary = cb.summarize([dict(row, api_cost_usd=0.0)])
        self.assertEqual((summary["paper_success"], summary["strict_success"]), (0.0, 1.0))

    def test_summary(self):
        rows = [{"category": c, "met_before_stop": 0, "api_cost_usd": 0.1} for c in "AABCDDDEX"]
        s = cb.summarize(rows)
        self.assertEqual(s["valid"], 7)
        self.assertAlmostEqual(s["paper_success"], 5 / 7)
        self.assertAlmostEqual(s["strict_success"], 2 / 4)
        self.assertAlmostEqual(s["coverage"], 4 / 7)
        self.assertAlmostEqual(s["false_stop_rate"], 1 / 3)


LOG = """Task: Find a pig
Current Environment Information:
- None
GPT Question: What Minecraft creatures is this image displaying?
MLLM Answer: There are no creatures in view.
Current Environment Information:
- type: creature
- info: There are no creatures in view.
************Active Perception Failure: no pig in view
Current Environment Information:
- None
error_code=402 error_message='Insufficient credits'
Error arises in Active Perception part: Insufficient credits
Check Result: {"success": false}
"""


class LogTest(unittest.TestCase):
    def test_llm_calls(self):
        calls, tokens_in, tokens_out = cb.llm_calls(LOG, [{"event": "planner_call", "raw_output": "{}"}])
        self.assertEqual(calls, {"perception": 2, "planner": 1, "patroller": 1, "failed": 1})
        self.assertGreater(tokens_in, tokens_out)

    def test_death_cause(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "mc_7.log").write_text(
                "[02:00:00] [Server thread/INFO]: MineDojoAgent0 joined the game\n"
                "[02:09:28] [Server thread/INFO]: MineDojoAgent0 was slain by Wolf\n")
            log = "Logging output of Minecraft to ./logs/mc_7.log\n"
            end = datetime(2026, 12, 10, 2, 9, 30).timestamp()  # local time, as Minecraft logs it
            self.assertTrue(cb.death_cause(log, tmp, end).startswith("was slain by Wolf"))
            self.assertTrue(cb.death_cause(log, tmp, end + 3600).startswith("unknown"))
            self.assertTrue(cb.death_cause("", tmp, end).startswith("unknown"))

    def test_agent_dir(self):
        task = "/x/MP5_plus/MP5_agent/agent/tasks/creative/4-4.json"
        self.assertEqual(cb.agent_dir_of(task), Path("/x/MP5_plus/MP5_agent/agent"))

    def test_apportion(self):
        start = cb.parse_spend("2@2026-12-09T20:00/2026-12-09T21:00")
        self.assertEqual(start["end"] - start["start"], 3600)
        eps = [{"start_ts": start["start"] + 10, "est_usd": 1.0},
               {"start_ts": start["start"] + 20, "est_usd": 3.0},
               {"start_ts": start["end"] + 10, "est_usd": 5.0}]
        groups = cb.apportion(eps, [start])
        self.assertEqual([e["api_cost_usd"] for e in eps], [0.5, 1.5, 5.0])
        self.assertEqual((groups[0]["episodes"], groups[0]["scale"]), (2, 0.5))


class MainTest(unittest.TestCase):
    def episode(self, run, task, outcome, frames):
        d = run / task
        (d / "1" / "logs").mkdir(parents=True)
        (d / "1.json").write_text(json.dumps({
            "task_file": f"/x/MP5_agent/agent/tasks/creative/{task}.json",
            "seed": 1, "outcome": outcome, "steps": 10}))
        events = [{"ts": 1.0 + i, "event": "perception_call", "image_path": f"/x/images/{i}.jpg", "gt": gt}
                  for i, gt in enumerate(frames)]
        events.append({"ts": 99.0, "event": "episode_end", "outcome": outcome})
        (d / "1.events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
        (d / "1" / "logs" / "agent.log").write_text("")

    def test_run_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, out = Path(tmp, "run"), Path(tmp, "out")
            self.episode(run, "1-1", "self_reported", [frame(blocks=[("leaves", 1.0)], biome_id=4)])
            self.episode(run, "1-4", "timeout", [frame(), frame()])
            with contextlib.redirect_stdout(io.StringIO()):
                cb.main([str(run), "--out", str(out)])
            with open(out / "creative16_breakdown.csv") as fh:
                rows = {r["task"]: r for r in csv.DictReader(fh)}
            self.assertEqual((rows["1-1"]["category"], rows["1-1"]["stop_frame"]), ("A", "0"))
            self.assertEqual((rows["1-4"]["category"], rows["1-4"]["never_met"]), ("D", "target"))
            summary = json.loads((out / "creative16_breakdown.json").read_text())["summary"]
            self.assertEqual((summary["valid"], summary["coverage"]), (2, 0.5))


if __name__ == "__main__":
    unittest.main()
