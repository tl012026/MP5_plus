"""Frontier Gain tests with only agent pose and action feedback."""

import math
import sys
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frontier_gain import Coverage, observations, turn


def point(node):
    x, z = node
    return {"x": 0.03 + 0.25 * x, "z": -0.09 + 0.25 * z}


def reach(nodes):
    return [point(node) for node in sorted(nodes)]


class Controller:
    def __init__(self, nodes, blocked=False):
        self.nodes = nodes
        self.pos = (0, 0)
        self.yaw = 350
        self.blocked = blocked
        self.moves = []
        self.last_event = self.event(True)

    def event(self, ok):
        agent = {"position": point(self.pos), "rotation": {"y": self.yaw}}
        return SimpleNamespace(metadata={"agent": agent, "lastActionSuccess": ok})

    def step(self, action, **kwargs):
        ok = True
        if action == "MoveAhead":
            assert kwargs == {"moveMagnitude": 0.25}
            assert math.isclose(self.yaw / 90, round(self.yaw / 90), abs_tol=1e-6)
            x, z = self.pos
            angle = math.radians(self.yaw)
            dest = x + round(math.sin(angle)), z + round(math.cos(angle))
            assert dest in self.nodes
            self.moves.append((self.pos, dest))
            ok = not self.blocked
            if ok:
                self.pos = dest
        else:
            sign = {"RotateRight": 1, "RotateLeft": -1}[action]
            self.yaw = (self.yaw + sign * kwargs["degrees"]) % 360
        self.last_event = self.event(ok)
        return self.last_event


def test_wall_and_blocked_edge_invalidate_cached_coverage():
    nodes = {(0, 0), (0, 1), (0, 2), (2, 0), (2, 1), (2, 2), (1, 2)}
    grid = Coverage(reach(nodes))
    assert (2, 0) not in grid.disk((0, 0), 3)
    assert (2, 0) in grid.disk((0, 0), 6)
    grid.block((1, 2), (0, 2))
    assert (2, 0) not in grid.disk((0, 0), 6)


def test_heading_breaks_symmetry_in_open_room():
    grid = Coverage(reach({(x, z) for x in range(11) for z in range(11)}))
    grid.scanned.add((5, 5))
    assert grid.route((5, 5), 0) == [(5, z) for z in range(5, 10)]
    assert grid.route((5, 5), 90) == [(x, 5) for x in range(5, 10)]
    assert grid.weights[5, 5] == 1
    assert grid.weights[5, 10] == 2


def test_boundary_pass_fills_a_gap_after_broad_coverage():
    grid = Coverage(reach({(x, 0) for x in range(4)}))
    grid.scanned.add((0, 0))
    assert grid.disk((0, 0), 3) == grid.nodes
    assert grid.route((0, 0), 90) == [(0, 0), (1, 0), (2, 0)]


def test_all_exits_blocked_are_tried_once():
    nodes = {(x, z) for x in range(9) for z in range(8)}
    sim = Controller(nodes, blocked=True)
    assert len(list(islice(observations(sim, reach(nodes)), 20))) < 20
    assert len(sim.moves) == len(set(sim.moves)) == 2


def test_scan_and_cross_doorway():
    nodes = {(x, z) for x in range(10) for z in range(8) if x != 4 or z == 6}
    sim = Controller(nodes)
    events = list(islice(observations(sim, reach(nodes)), 300))
    assert len(events) < 300
    assert len({e.metadata["agent"]["rotation"]["y"] for e in events[:10]}) == 10
    assert any(dest[0] >= 8 for _, dest in sim.moves)
    assert turn(358) == -2


def test_empty_and_disconnected_maps():
    nodes = {(0, 0), (8, 0)}
    sim = Controller(nodes)
    assert list(observations(sim, [])) == []
    assert len(list(observations(sim, reach(nodes), include_start=False))) == 9
    assert not sim.moves
