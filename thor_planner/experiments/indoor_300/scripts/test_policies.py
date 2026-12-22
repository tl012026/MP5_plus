"""Offline policy tests with scripted visual replies and no THOR installation."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import run

sys.path.insert(0, str(run.PLANNER / "construct"))
import cautious_approach as ca
import policies


class FakeClient:
    def __init__(self, replies):
        self.chat = NS(completions=self)
        self.replies = iter(replies)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return NS(model=kwargs["model"], choices=[NS(message=NS(content=next(self.replies)))])


def play(arm, replies, steps):
    api = FakeClient(replies)
    planner = policies.controller(arm, api, "Cup", "Find a cup.")
    frame = dict(frame=__file__, agent_pos=dict(x=0, y=1, z=0), agent_yaw=0,
                 roles={"target": "HIDDEN"})
    result = ca.run(planner, [frame] * steps, lambda angle, step: (frame, True))
    return result, api.requests


class Policies(unittest.TestCase):
    positive = ["Yes", '{"status": 2}']
    far = ['[{"bbox_3d":[0,0,2.26,1,1,1,0,0,0]}]']

    def test_direct(self):
        for gap, stop in ((9, 10), (10, None)):
            result, calls = play("direct", ["YES."] + ["maybe"] * (gap - 1) + ["yes"], gap + 1)
            self.assertEqual(result["stop"], stop)
            self.assertEqual(len(calls), gap + 1)
            self.assertNotIn("HIDDEN", json.dumps(calls))
            prompt = calls[0]["messages"][0]["content"][1]["text"]
            self.assertEqual(prompt, policies.DIRECT.format(task="Find a cup."))
            self.assertTrue(all(k["max_tokens"] == 16 and k["temperature"] == 0 and
                                k["extra_body"] == {"enable_thinking": False} for k in calls))

    def test_gate_then_single_pass(self):
        result, calls = play("noqa", ["yes.", "Yes", "YES.", "yes", "Yes", "[]", "{}"], 3)
        self.assertEqual(result["pair"], [2, 3])
        self.assertEqual(result["commands"], [[4, None], [5, None]])
        self.assertEqual([r.get("max_tokens") for r in calls], [8, 8, 16, 8, 16, 384, 175])

    def test_full_and_frontier(self):
        for arm in ("full", "frontier"):
            result, _ = play(arm, self.positive * 2 + self.far + self.positive * 2 + ["{}"], 4)
            self.assertEqual((result["branch"], result["pair"]), ("F", [3, 4]))
            self.assertEqual(result["commands"], [[5, None], [6, None]])
        self.assertTrue(policies.explore("frontier", None, []).gi_code.co_filename.endswith("run_min_integrated.py"))
        self.assertTrue(policies.explore("full", None, []).gi_code.co_filename.endswith("frontier_gain.py"))

    def test_no_approach_and_no_recovery(self):
        result, _ = play("noapproach", self.positive * 2 + self.far + self.positive * 2, 4)
        self.assertEqual((result["branch"], result["stop"], result["commands"]), ("F", 4, []))
        result, _ = play("stop", self.positive * 2, 2)
        self.assertEqual((result["branch"], result["stop"], result["commands"]), ("S", 2, []))
        result, _ = play("norecovery", self.positive * 2 + ["{}"], 2)
        self.assertEqual((result["branch"], result["stop"]), ("S", 4))

    def test_one_vote(self):
        result, calls = play("one", self.positive + ["[]", "{}"], 1)
        self.assertEqual((result["pair"], result["commands"]), ([1], [[2, 12.0]]))
        self.assertEqual(result["reason"], "conflict")
        self.assertEqual(len(calls), 4)

    def test_cache(self):
        api = FakeClient(["YES"])
        cache = run.Memo(api)
        for _ in range(2):
            cache.create(model="qwen3-vl-plus", messages=[])
        self.assertEqual((len(api.requests), len(cache.keys)), (1, 2))


if __name__ == "__main__":
    unittest.main()
