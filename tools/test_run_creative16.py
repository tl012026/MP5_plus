#!/usr/bin/env python3
"""Offline tests for eval/run_creative16.py and eval/creative16_report.py (no MineDojo).

python3 tools/test_run_creative16.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eval"))

import creative16_report as report  # noqa: E402
import run_creative16 as rc  # noqa: E402
from lfnav.env.minedojo_env import lidar_plan  # noqa: E402

MP5_ENV = {"lidar_pitch": [-60, 60, 5], "lidar_yaw": [-60, 60, 5], "lidar_range": 10}


class FakeLfnavEnv:
    def __init__(self, cfg):
        self.ray_plan = lidar_plan(cfg)
        self.closed = False

    def step(self, action):
        return self.obs, 0.0, False, {}

    def close(self):
        self.closed = True


class AdapterTest(unittest.TestCase):
    def setUp(self):
        self.cfg = rc.load_config(rc.PROTOCOL_CONFIG)
        self.cfg["extra_lidar_rays"] = rc.mp5_lidar_rays(MP5_ENV)
        self.env = FakeLfnavEnv(self.cfg)
        n = len(self.env.ray_plan["lidar_rays"])
        e0, e1 = self.env.ray_plan["extra"]
        names = np.array(["air"] * n, dtype=object)
        names[e0] = "mp5-first"
        names[e1 - 1] = "mp5-last"
        self.obs = {
            "rays": {"block_name": names, "block_distance": np.arange(n, dtype=float)},
            "location_stats": {"pos": [1.0, 64.0, 2.0], "yaw": 90.0, "biome_id": 1, "is_raining": False},
            "voxels": {"block_name": np.full((21, 21, 21), "air", dtype=object)},
            "lfnav_rays": [
                {"row": 8, "col": 13, "visible_hits": [{"raw": "pig", "distance": 4.0, "kind": "entity"}]},
                {"row": 9, "col": 13, "visible_hits": [{"raw": "grass block", "distance": 2.0, "kind": "block"}]},
                {"row": 9, "col": 13, "label": "pig", "distance": 4.0},  # per-label duplicate
            ],
        }
        self.obs["voxels"]["block_name"][10, 10, 10] = "center"
        self.env.obs = self.obs

    def test_mp5_grid_is_appended_after_lfnav_rays(self):
        self.assertEqual(len(rc.mp5_lidar_rays(MP5_ENV)), 576)
        a0, a1 = self.env.ray_plan["aligned"]
        w0, w1 = self.env.ray_plan["wide"]
        e0, e1 = self.env.ray_plan["extra"]
        self.assertEqual((a0, a1 == w0, w1 == e0, e1 - e0), (0, True, True, 576))
        plain = dict(self.cfg)
        plain.pop("extra_lidar_rays")
        self.assertEqual(lidar_plan(plain)["lidar_rays"], self.env.ray_plan["lidar_rays"][:e0])

    def test_mp5_view(self):
        adapter = rc.MP5SceneEnv(self.env, self.obs, self.cfg, mp5_voxel_radius=5)
        obs, *_ = adapter.step([0] * 8)
        names = obs["rays"]["block_name"]
        self.assertEqual((len(names), names[0], names[-1]), (576, "mp5-first", "mp5-last"))
        self.assertEqual(obs["voxels"]["block_name"].shape, (11, 11, 11))
        self.assertEqual(obs["voxels"]["block_name"][5, 5, 5], "center")
        self.assertEqual(obs["location_stats"]["yaw"][0], 90.0)
        self.assertEqual(obs["location_stats"]["pos"][2], 2.0)
        view = obs["oracle_view"]
        self.assertEqual(view["entities"], [{"name": "pig", "distance": 4.0}])
        self.assertEqual(view["blocks"], [{"name": "grass block", "rays": 1, "distance": 2.0}])
        self.assertIs(adapter.lfnav_obs, self.obs)
        self.assertIs(adapter.reset()["oracle_view"]["entities"][0]["name"], "pig")


class CategoryTest(unittest.TestCase):
    def test_classify(self):
        cases = [
            (("self_reported", True, 0, 0, 3000), "A"),
            (("self_reported", False, None, 40, 3000), "B"),
            (("timeout", False, 120, None, 3000), "C"),
            (("timeout", False, None, None, 3000), "D"),
            (("death", False, 5, None, 3000), "E"),
            (("error", False, None, None, 3000), "X"),
        ]
        for args, want in cases:
            self.assertEqual(rc.classify(*args), want, args)

    def test_report_summary(self):
        rows = [{"category": c, "first_met_step": 0, "stop_step": 0 if c == "A" else None, "sr_b": c == "A"}
                for c in "AABCDDDE"]
        s = report.summarize(rows)
        self.assertEqual((s["valid"], s["paper_success"], s["strict_success"]), (7, round(5 / 7, 4), 0.5))
        self.assertEqual((s["coverage"], s["false_stop_rate"]), (round(4 / 7, 4), round(1 / 3, 4)))

    def test_never_met(self):
        rec = {"first_met_step": None, "judged_steps": 3, "missing_steps": {"target": 3, "time:night": 2}}
        self.assertEqual(report.never_met(rec), "target")


if __name__ == "__main__":
    unittest.main()
