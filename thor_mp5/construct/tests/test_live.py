"""Pure checks for the live runner. Does not import the simulator."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_live import judge, mark_seen, verification_order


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


def test_verification_order_matches_the_seed():
    roles = ["target", "d_filled", "d_dirty", "d_near"]
    assert verification_order(roles, 11) == verification_order(roles, 11)
    assert sorted(verification_order(roles, 11)) == sorted(roles)
