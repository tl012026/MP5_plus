"""Select scan positions using reachable space, agent pose and motion feedback."""

import math
from collections import deque

from run_live import GRID_STEP, agent_pose


DELTA = ((0, 1), (1, 0), (0, -1), (-1, 0))
SCAN_TURNS = 9
SCAN_ANGLE = 36
TURN_EPSILON = 0.1


def yaw_of(a, b):
    """THOR's zero heading points along positive z."""
    return math.degrees(math.atan2(b[0] - a[0], b[1] - a[1]))


def turn(delta):
    return (delta + 180) % 360 - 180


class Coverage:
    """A four-connected grid with reversible edges and local coverage estimates."""

    def __init__(self, reach):
        # Reachable coordinates can be offset from the world origin.
        self.origin = min(p["x"] for p in reach), min(p["z"] for p in reach)
        self.nodes = {self.key(p["x"], p["z"]) for p in reach}
        self.neighbors = {
            (x, z): tuple(
                (x + dx, z + dz)
                for dx, dz in DELTA
                if (x + dx, z + dz) in self.nodes
            )
            for x, z in self.nodes
        }
        self.edge = {p for p, neighbors in self.neighbors.items() if len(neighbors) < 4}
        self.weights = {p: 2 if p in self.edge else 1 for p in self.nodes}
        self.scanned = set()
        self.disabled = set()
        self.blocked = set()
        self.cache = {}

    def key(self, x, z):
        return round((x - self.origin[0]) / GRID_STEP), round((z - self.origin[1]) / GRID_STEP)

    def block(self, a, b):
        self.blocked.add(frozenset((a, b)))
        self.cache.clear()

    def disk(self, p, n):
        """Cells within n moves of p, respecting walls and failed moves."""
        if (p, n) not in self.cache:
            region = {p}
            frontier = {p}
            for _ in range(n):
                frontier = {
                    b for a in frontier for b in self.neighbors[a]
                    if b not in region and frozenset((a, b)) not in self.blocked
                }
                region.update(frontier)
            self.cache[p, n] = region
        return self.cache[p, n]

    def route(self, start, yaw):
        """Rank scan locations by newly covered weight per action."""
        queue = deque([start])
        parent = {start: None}
        cost = {start: 0}
        heading = {start: yaw}
        while queue:
            a = queue.popleft()
            # Prefer the least turning on ties in breadth-first traversal.
            neighbors = sorted(self.neighbors[a], key=lambda b: abs(turn(yaw_of(a, b) - heading[a])))
            for b in neighbors:
                if b in parent or frozenset((a, b)) in self.blocked:
                    continue
                parent[b] = a
                heading[b] = yaw_of(a, b)
                rotate = abs(turn(heading[b] - heading[a])) > TURN_EPSILON
                cost[b] = cost[a] + 1 + int(rotate)
                queue.append(b)

        # Scan broad neighborhoods first, then fill remaining boundary gaps.
        for radius in (3, 2):
            pool = set(parent) if radius == 3 else self.edge.intersection(parent)
            for p in self.scanned:
                pool.difference_update(self.disk(p, radius))
            if not pool:
                continue
            best = None
            for p in parent:
                if p == start or p in self.scanned or p in self.disabled:
                    continue
                if any(q in self.scanned for q in self.neighbors[p]):
                    continue
                gain = sum(self.weights[q] for q in self.disk(p, radius) if q in pool)
                if gain:
                    rank = (gain / (SCAN_TURNS + cost[p]), -cost[p], gain, p)
                    if best is None or rank > best:
                        best = rank
            if best is not None:
                path = [best[-1]]
                while parent[path[-1]] is not None:
                    path.append(parent[path[-1]])
                return path[::-1]
        return []


def observations(c, reach, seen=None, include_start=True):
    """Yield one THOR event per action. The optional seen argument is for API compatibility."""
    if not reach:
        return
    grid = Coverage(reach)

    def position():
        return grid.key(*agent_pose(c.last_event)[:2])

    if include_start:
        yield c.last_event
    while position() in grid.nodes:
        start = position()
        if start not in grid.scanned:
            for _ in range(SCAN_TURNS):
                event = c.step(action="RotateRight", degrees=SCAN_ANGLE)
                yield event
                if not event.metadata["lastActionSuccess"]:
                    return
            grid.scanned.add(start)

        path = grid.route(start, agent_pose(c.last_event)[2])
        if not path:
            return
        for a, b in zip(path, path[1:]):
            angle = turn(yaw_of(a, b) - agent_pose(c.last_event)[2])
            if abs(angle) > TURN_EPSILON:
                action = "RotateRight" if angle > 0 else "RotateLeft"
                event = c.step(action=action, degrees=abs(angle))
                yield event
                if not event.metadata["lastActionSuccess"]:
                    return
            event = c.step(action="MoveAhead", moveMagnitude=GRID_STEP)
            yield event
            if not event.metadata["lastActionSuccess"] or position() != b:
                grid.block(a, b)
                break
