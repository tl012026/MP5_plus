"""Oracle Percipient and ground-truth logging; no network, game, or model weights."""
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from test_offline import AGENT, REPO, _arr, _install_stubs

_install_stubs()
sys.path.insert(0, str(AGENT))
import percipient
from utils import ground_truth as gtm

DEG = math.pi / 180.0


def make_obs(sun=0.95, raining=False, light=15.0, biome=4):
    """Six lidar rays, as numpy arrays like MineDojo's. Ray 4 points outside the frame."""
    rays = [
        # (yaw deg, pitch deg, block, block distance, solid, entity, entity distance)
        (0, 0, "grass block", 2.0, True, "null", 308.0),
        (10, 5, "leaves", 4.0, True, "pig", 6.0),     # pig hidden behind leaves
        (-20, 0, "water", 3.0, False, "Pig", 5.0),    # pig seen through water
        (30, -10, "air", 308.0, False, "cow", 8.0),   # cow against the sky
        (55, 0, "sand", 2.0, True, "sheep", 3.0),     # outside the 96.6 degree width
        (-40, 10, "wood", 6.0, True, "null", 308.0),
    ]
    col = lambda i, dtype=None: np.array([r[i] for r in rays], dtype=dtype)
    return {
        "rays": {
            "ray_yaw": col(0, np.float32) * DEG,
            "ray_pitch": col(1, np.float32) * DEG,
            "block_name": col(2),
            "block_distance": col(3, np.float32),
            "is_solid": col(4, bool),
            "entity_name": col(5),
            "entity_distance": col(6, np.float32),
        },
        "location_stats": {
            "biome_id": np.array(biome),
            "sun_brightness": np.array([sun], dtype=np.float32),
            "is_raining": np.array(raining),
            "light_level": np.array([light], dtype=np.float32),
        },
    }


class GroundTruthTests(unittest.TestCase):
    def test_field_of_view(self):
        # 70 degrees vertical on 820x512 is about 96.6 degrees wide.
        self.assertTrue(gtm.ray_in_view(0.0, 0.0))
        self.assertTrue(gtm.ray_in_view(45 * DEG, 0.0))
        self.assertFalse(gtm.ray_in_view(50 * DEG, 0.0))
        self.assertTrue(gtm.ray_in_view(0.0, 34 * DEG))
        self.assertFalse(gtm.ray_in_view(0.0, 36 * DEG))
        # Off to the side the frame is shorter: tan(35) * cos(45) is about tan(26.3).
        self.assertTrue(gtm.ray_in_view(45 * DEG, 25 * DEG))
        self.assertFalse(gtm.ray_in_view(45 * DEG, 30 * DEG))

    def test_scene(self):
        gt = gtm.scene_ground_truth(make_obs())
        self.assertEqual(gt["entities"], [{"name": "pig", "distance": 5.0}, {"name": "cow", "distance": 8.0}])
        self.assertEqual({b["name"] for b in gt["blocks"]}, {"grass block", "leaves", "water", "wood"})
        self.assertEqual(gt["biome"], "forest")
        self.assertEqual((gt["time"], gt["weather"], gt["brightness"]), ("day", "clear", "sufficient"))
        self.assertEqual((gt["rays_in_view"], gt["rays_total"], gt["fov_filtered"]), (5, 6, True))
        json.dumps(gt)  # plain types only, so the event log stays readable

    def test_thresholds_and_unknown_biome(self):
        gt = gtm.scene_ground_truth(make_obs(sun=0.3, raining=True, light=7.0, biome=2))
        self.assertEqual((gt["biome"], gt["time"], gt["weather"], gt["brightness"]),
                         ("desert", "night", "rain", "insufficient"))
        gt = gtm.scene_ground_truth(make_obs(biome=300))
        self.assertIsNone(gt["biome"])
        self.assertIn("unknown biome (id 300)", gtm.answer_question(gt, "Which biome is this?"))

    def test_missing_fields_are_unknown_not_wrong(self):
        gt = gtm.scene_ground_truth({"rays": {"block_name": ["dirt"]}})
        self.assertEqual(gt["blocks"][0]["name"], "dirt")
        self.assertFalse(gt["fov_filtered"])
        self.assertIsNone(gt["time"])
        self.assertEqual(gtm.answer_question(gt, "Is it day or night?"), "I cannot tell the time of day.")

    def test_no_observation(self):
        with self.assertRaises(gtm.OracleObservationError):
            gtm.scene_ground_truth(None)


class AnswerTests(unittest.TestCase):
    def setUp(self):
        self.gt = gtm.scene_ground_truth(make_obs())

    def ask(self, question, query_type=None):
        return gtm.answer_question(self.gt, question, query_type)

    def test_creatures(self):
        self.assertEqual(
            self.ask("What Minecraft creatures is this image displaying?"),
            "The creatures in view are: pig (about 5 blocks away), cow (about 8 blocks away).",
        )

    def test_named_targets(self):
        self.assertEqual(self.ask("Is there a sheep in the image?"), "No, I cannot see a sheep.")
        self.assertEqual(self.ask("Is there a tree?"), "Yes, I can see a tree (leaves, wood), about 4 blocks away.")
        self.assertEqual(self.ask("Can you see grass?"), "Yes, I can see grass (grass block), about 2 blocks away.")

    def test_query_type_routes_a_vague_question(self):
        self.assertEqual(self.ask("What can you tell me?", query_type="datetime"), "It is daytime.")
        self.assertEqual(self.ask("Anything?", query_type="bright"), "The scene is brightly lit (light level 15).")

    def test_task_wording(self):
        self.assertEqual(gtm.route_question("the weather is rainyday"), ([], ["weather"]))
        targets, categories = gtm.route_question("Find a tree in the forest during the night time")
        self.assertEqual(targets, ["tree"])
        self.assertEqual(categories, ["biome", "time"])

    def test_caption_is_a_full_description(self):
        text = self.ask("Could you describe this Minecraft image?")
        for part in ("creatures in view", "blocks in view", "forest biome", "daytime", "no rain", "brightly lit"):
            self.assertIn(part, text)


def reply(value):
    return SimpleNamespace(content=json.dumps(value))


class FakeMemory:
    def __init__(self):
        self.current_environment_information = []

    def reset_current_environment_information(self):
        self.current_environment_information = []


class PercipientTests(unittest.TestCase):
    def setUp(self):
        self.patches = [
            patch.object(percipient, "create_chat_openai", return_value=Mock()),
            patch.object(percipient, "load_prompt", return_value="{task_information} {current_environment_information}"),
            patch.object(percipient, "SystemMessage", side_effect=lambda **kw: kw),
            patch.object(percipient, "HumanMessage", side_effect=lambda **kw: kw),
            patch.object(percipient, "log_info"),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)
        self.events = []
        self.logger = SimpleNamespace(emit=lambda kind, **fields: self.events.append((kind, fields)))
        self.memory = FakeMemory()
        self.obs = make_obs()
        self.task = {"task": "pig", "description": "Find a pig during the daytime"}

    def make(self, answer_model="oracle", answer_method="active", obs_provider="default", **kw):
        provider = (lambda: self.obs) if obs_provider == "default" else obs_provider
        return percipient.Percipient(
            openai_key="unused", memory=self.memory, answer_model=answer_model,
            answer_method=answer_method, event_logger=self.logger, obs_provider=provider, **kw)

    def test_active_loop_answers_from_ground_truth(self):
        p = self.make()
        p.perception_llm = Mock(side_effect=[
            reply({"thoughts": "", "status": 1, "query": {"type": "creature", "question": "What creatures are in the image?"}}),
            reply({"thoughts": "", "status": 1, "query": {"type": "datetime", "question": "What time of day is it?"}}),
            reply({"thoughts": "pig in daytime", "status": 2}),
        ])
        self.assertEqual(p.perceive(self.task, "pig", "frame.jpg"), 2)
        infos = [x["info"] for x in self.memory.current_environment_information]
        self.assertIn("pig (about 5 blocks away)", infos[0])
        self.assertEqual(infos[1], "It is daytime.")
        calls = [fields for kind, fields in self.events if kind == "perception_call"]
        self.assertEqual([c["query_type"] for c in calls], ["creature", "datetime"])
        self.assertEqual({c["backend"] for c in calls}, {"oracle"})
        self.assertEqual(calls[0]["gt"]["biome"], "forest")

    def test_missing_observation_is_not_retried(self):
        p = self.make(obs_provider=lambda: None)
        p.perception_llm = Mock(return_value=reply(
            {"thoughts": "", "status": 1, "query": {"type": "creature", "question": "Any creatures?"}}))
        with self.assertRaises(gtm.OracleObservationError):
            p.perceive(self.task, "pig", "frame.jpg")
        self.assertEqual(p.perception_llm.call_count, 1)

    def test_caption_mode(self):
        p = self.make(answer_method="caption")
        p.perception_llm = Mock(return_value=reply({"thoughts": "matches", "status": 2}))
        self.assertEqual(p.perceive(self.task, "pig", "frame.jpg"), 2)
        caption = self.memory.current_environment_information[0]
        self.assertEqual(caption["type"], "environment caption")
        self.assertIn("forest biome", caption["info"])

    def test_vision_backend_logs_ground_truth_beside_its_answer(self):
        p = self.make(answer_model="mllm", answer_mllm_url="http://127.0.0.1:1/image")
        p.mllm = SimpleNamespace(query=lambda question, image_path: "This picture is showing a pig.")
        p.perception_llm = Mock(side_effect=[
            reply({"thoughts": "", "status": 1, "query": {"type": "creature", "question": "Any creatures?"}}),
            reply({"thoughts": "", "status": 0}),
        ])
        self.assertEqual(p.perceive(self.task, "pig", "frame.jpg"), 0)
        call = next(fields for kind, fields in self.events if kind == "perception_call")
        self.assertEqual(call["answer"], "This picture is showing a pig.")
        self.assertEqual([e["name"] for e in call["gt"]["entities"]], ["pig", "cow"])

    def test_oracle_needs_an_observation_source(self):
        with self.assertRaises(AssertionError):
            self.make(obs_provider=None)


class WiringTests(unittest.TestCase):
    def test_config_accepts_oracle(self):
        from config import load_config, validate_config

        cfg = load_config(REPO / "configs" / "code_default.yaml")
        cfg["percipient"]["answer_model"] = "oracle"
        validate_config(cfg)
        cfg["percipient"]["answer_model"] = "lidar"
        with self.assertRaises(ValueError):
            validate_config(cfg)

    def test_run_episode_passes_the_frame_observation(self):
        os.environ.setdefault("OPENAI_API_KEY", "sk-test-not-a-real-key")
        import run_agent
        from config import load_config

        seen = {}

        class FakePercipient:
            def __init__(self, **kwargs):
                seen.update(kwargs)

        class FakePerformer:
            def __init__(self, **kwargs):
                pass

            def check_and_execute_workflow(self, env, workflow_dict, task_information, underground):
                obs = env.step([0, 0, 0, 12, 12, 0, 0, 0])[0]
                seen.setdefault("pairs", []).append((obs, seen["obs_provider"]()))
                return {"success": True, "feedback": "", "suggestion": ""}, underground

        class FakeEnv:
            def __init__(self):
                self.n = 0

            def reset(self):
                return self.step(None)[0]

            def step(self, action):
                self.n += 1
                return {
                    "n": self.n,
                    "life_stats": {"life": 20},
                    "inventory": {"name": _arr(["wooden pickaxe"]), "quantity": _arr([1])},
                }, 0, False, {}

        memory = SimpleNamespace(
            inventory={}, reset_current_environment_information=lambda: None,
            reset_all=lambda: None, add_successful_workflow=lambda *a, **k: None)
        memory.update_inventory = lambda d: setattr(memory, "inventory", dict(d))
        planner = SimpleNamespace(get_workflow=lambda **kw: {"workflow": []})
        checker = SimpleNamespace(check_task_success=lambda **kw: {"success": True})
        with patch.multiple(run_agent, Memory=lambda **kw: memory, Planner=lambda **kw: planner,
                            Patroller=lambda **kw: checker, Percipient=FakePercipient,
                            Performer=FakePerformer):
            cfg = load_config(REPO / "configs" / "code_default.yaml")
            cfg["percipient"]["answer_model"] = "oracle"
            task = AGENT / "tasks" / "process" / "craft_wooden_pickaxe.json"
            with tempfile.TemporaryDirectory() as td:
                rec = run_agent.run_episode(str(task), 1, cfg, Path(td) / "t" / "1", env=FakeEnv())
        self.assertEqual(rec["outcome"], "success", rec)
        self.assertEqual(seen["answer_model"], "oracle")
        self.assertEqual(seen["oracle_cfg"], {"fov_v_deg": 70.0, "image_hw": [512, 820]})
        # One step per subgoal; each time the provider returns exactly the observation just stepped.
        self.assertEqual([obs["n"] for obs, _ in seen["pairs"]], [3, 4, 5, 6, 7])
        self.assertTrue(all(obs is given for obs, given in seen["pairs"]))


if __name__ == "__main__":
    unittest.main()
