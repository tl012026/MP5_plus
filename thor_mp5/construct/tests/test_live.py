"""Pure checks for the live runner. Does not import the simulator."""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_live import FOV, SCAN_DEG, STEP_M, episode_diagnostics, judge, mark_seen, run_episode, verification_order


def _point(degrees, distance=1.0):
    radians = math.radians(degrees)
    return {"x": math.sin(radians) * distance, "y": 0.0, "z": math.cos(radians) * distance}


def _event(yaw):
    class Event:
        metadata = {
            "agent": {
                "position": {"x": 0.0, "y": 0.0, "z": 0.0},
                "rotation": {"y": yaw},
            }
        }
    return Event()


def test_mark_seen_fov_60():
    reach = [_point(25), _point(35)]
    seen = set()
    mark_seen(seen, reach, _event(0.0))
    assert 0 in seen
    assert 1 not in seen


def test_judge_matrix():
    outcomes = ("stop", "no_stop", "timeout", "never_seen")
    for variant in ("pos", "neg"):
        for outcome in outcomes:
            roles = ("target", "d_dirty") if outcome == "stop" else (None,)
            for role in roles:
                success, false_stop = judge(variant, outcome, role)
                stopped = outcome == "stop"
                assert false_stop is (stopped and role != "target")
                if variant == "pos":
                    assert success is (stopped and role == "target")
                else:
                    assert success is (not stopped)


def test_scan_covers_the_circle_inside_the_fov():
    assert 360 % SCAN_DEG == 0
    assert SCAN_DEG <= FOV


def test_episode_line_has_diagnostics():
    line = json.dumps({
        "id": "L1_006",
        **episode_diagnostics(80, 1.7, 1, {0}, [{}, {}]),
    })
    parsed = json.loads(line)
    assert parsed["id"] == "L1_006"
    for key in ("max_role_px", "min_role_dist", "n_goals", "seen_frac"):
        assert key in parsed


class _Mask:
    def sum(self):
        return 500


class _FailMove:
    """MoveAhead fails once. Every other action reports success."""

    def __init__(self):
        self.pos = {"x": 0.0, "y": 0.9, "z": 0.0}
        self.yaw = 0.0
        self.teleports = []

    def step(self, action=None, **kwargs):
        action = action or kwargs.get("action")
        if action == "Teleport":
            self.pos = dict(kwargs["position"])
            self.yaw = (kwargs.get("rotation") or {}).get("y", self.yaw)
            self.teleports.append(dict(kwargs))
            return self._event(True)
        if action == "GetShortestPathToPoint":
            event = self._event(True)
            event.metadata["actionReturn"] = {"corners": [
                {"x": 0.0, "y": 0.9, "z": 0.0},
                {"x": 0.0, "y": 0.9, "z": 1.0},
            ]}
            return event
        if action == "MoveAhead":
            return self._event(False)
        return self._event(True)

    def _event(self, ok):
        class Event:
            pass
        event = Event()
        event.frame = None
        event.instance_masks = {"mug1": _Mask()}
        event.metadata = {
            "lastActionSuccess": ok,
            "agent": {"position": dict(self.pos), "rotation": {"y": self.yaw}},
            "objects": [{"objectId": "mug1", "position": {"x": 0.0, "y": 0.9, "z": 1.0}}],
        }
        return event


class _Package:
    FOV = 60.0

    def words(self, _name):
        return "mug"

    def cond_phrases(self, _kinds, _req, _anchor):
        return "is dirty", ""

    def draw_box(self, _frame, _box, path):
        Path(path).write_bytes(b"x")


def test_failed_move_teleports_the_rest_of_the_approach(tmp_path):
    controller = _FailMove()
    view = {
        "position": {"x": 0.0, "y": 0.9, "z": 1.0},
        "rotation": {"x": 0.0, "y": 0.0, "z": 0.0},
        "horizon": 0.0,
        "standing": True,
    }
    task = {
        "id": "L1_000_FloorPlan1",
        "level": 1,
        "type": "Mug",
        "kinds": ["dirty"],
        "req": {"dirty": True},
        "anchor": None,
        "roles": {"target": "mug1"},
        "boxes": {"target": [1, 1, 10, 10]},
        "view": view,
    }
    start = {
        "position": {"x": 0.0, "y": 0.9, "z": 0.0},
        "rotation": {"x": 0.0, "y": 0.0, "z": 0.0},
        "horizon": 0.0,
        "standing": True,
    }
    record = run_episode(
        type("Sim", (), {"c": controller})(),
        _Package(),
        [],
        task,
        start,
        ["target"],
        "pos",
        "gt",
        tmp_path,
        600,
    )
    assert controller.teleports[-1]["position"] == view["position"]
    assert record["approach_teleport"] is True
    assert record["approach_fail_reason"] == "move_failed"
    assert record["steps"] == 3 + math.ceil(1.0 / STEP_M)


def test_verification_order_matches_the_seed():
    roles = ["target", "d_filled", "d_dirty", "d_near"]
    assert verification_order(roles, 11) == verification_order(roles, 11)
    assert sorted(verification_order(roles, 11)) == sorted(roles)
