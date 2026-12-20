"""Cautious Approach for THOR. Both policies retain gated multi-turn verification."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

from approach_vision import Percipient, bearing, consistent_turn, wrap

BUDGET = 300
WINDOW = 10


@dataclass(frozen=True)
class Frame:
    step: int
    path: Path
    xyz: tuple
    yaw: float

    @classmethod
    def read(cls, data, step):
        # Whitelist inputs. Never retain masks, distances or scene labels.
        return cls(
            step, Path(data["frame"]), tuple(data["agent_pos"][k] for k in "xyz"), data["agent_yaw"]
        )


@dataclass(frozen=True)
class Action:
    kind: str  # explore, approach or stop
    reason: str
    angle: float | None = None  # approach: None = one 25 cm step, otherwise rotate


EXPLORE = Action("explore", "search")
FORWARD = Action("approach", "forward")


class TargetMemory:
    """Raw 2/10 votes. The previous positive is the only state needed before the trigger."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.last = None

    def vote(self, frame, positive):
        if self.last is not None and frame.step - self.last.step >= WINDOW:
            self.clear()
        if not positive:
            return None
        first, self.last = self.last, frame
        return first


def stop(reason):
    return Action("stop", reason)


def aligned(angle):
    return Action("approach", "align", angle) if angle else FORWARD


class Planner:
    """Explore, approach, stop. F (far) and R (blocked) share a single retry."""

    def __init__(self, eyes, mode, limit, policy):
        if policy not in ("G", "cautious"):
            raise ValueError("Unknown planner")
        self.policy = policy
        if mode not in {"S", "R", "F", "RF"}:
            raise ValueError("Unknown recovery setting")
        self.eyes, self.mode, self.limit = eyes, mode, limit
        self.branch, self.pair = "S", []
        self.memory = TargetMemory()

    def resume(self, branch):
        self.memory.clear()
        self.branch, self.pair = branch, []
        return EXPLORE

    def scan(self, frame):
        a = self.memory.vote(frame, self.eyes.vote(frame))
        if a is None:
            return EXPLORE
        self.origin = frame
        self.pair = [a.step, frame.step]
        if self.branch == "S" and "F" in self.mode:
            z = self.eyes.depth(frame)
            if z is not None and z > self.limit:
                return self.resume("F")
        # Two overlapping views from the same position can be bisected directly.
        yaw = wrap(a.yaw - frame.yaw)
        if math.hypot(a.xyz[0] - frame.xyz[0], a.xyz[2] - frame.xyz[2]) < 0.08 and abs(yaw) < 60:
            return aligned(yaw / 2)
        boxes = self.eyes.boxes(a, frame)
        turn = consistent_turn(a, frame, boxes)
        if turn is not None:
            return aligned(turn)
        if boxes["B"]:
            angle = bearing(boxes["B"])
            if abs(angle) < 8:
                angle = 12 if angle >= 0 else -12
        else:
            angle = 12 if yaw >= 0 else -12
        return Action("approach", "peek", round(max(-20, min(20, angle)), 3))

    def blocked(self, frame):
        if self.branch != "S" or "R" not in self.mode:
            return stop("blocked")
        yaw = wrap(self.origin.yaw - frame.yaw)
        if frame.step + int(abs(yaw) > 0.01) + 2 > BUDGET:
            return stop("blocked")
        if not self.stationary(frame):
            return stop("drift")
        return Action("approach", "reset", yaw) if abs(yaw) > 0.01 else self.resume("R")

    def stationary(self, frame):
        return all(
            math.isclose(x, y, abs_tol=0.005, rel_tol=0) for x, y in zip(self.origin.xyz, frame.xyz)
        )

    def decide(self, frame, action, ok):
        state = action.reason
        if action.kind == "explore":
            result = self.scan(frame)
        elif state == "reset":
            if not ok:
                return stop("reset_failed")
            if not self.stationary(frame) or abs(wrap(self.origin.yaw - frame.yaw)) > 0.01:
                return stop("drift")
            return self.resume("R")
        elif not ok:
            return self.blocked(frame) if state == "forward" else stop("blocked")
        elif state == "finish":
            return stop("complete")
        elif frame.step == BUDGET:
            return stop("budget")
        elif state == "peek":
            boxes = self.eyes.boxes(self.origin, frame, True)
            turn = consistent_turn(self.origin, frame, boxes)
            if turn is None:
                if self.policy == "cautious":
                    return stop("conflict")
                # G turns back to its original heading and proceeds.
                turn = wrap(-action.angle)
            result = aligned(turn)
        elif state == "align":
            result = FORWARD
        elif state == "forward":
            if self.eyes.leaving(self.before, frame):
                return stop("brake")
            return Action("approach", "finish")
        else:
            raise ValueError(state)
        if result.kind == "approach" and frame.step == BUDGET:
            return stop("budget")
        if result == FORWARD:
            self.before = frame
        return result


def run(planner, exploration, move, trace=None):
    """Consume observations causally. A local action cannot advance the search iterator."""
    stream = iter(exploration)
    commands = []
    action = EXPLORE
    step, stop, reason = 0, None, "no_stop"
    while step < BUDGET:
        if action.kind == "explore":
            raw = next(stream, None)
            if raw is None:
                break
            ok = True
        else:
            commands.append([step + 1, action.angle])
            raw, ok = move(action.angle, step + 1)
        step += 1
        frame = Frame.read(raw, step)
        action = planner.decide(frame, action, ok)
        if trace:
            trace(
                dict(
                    step=step,
                    action=action.kind,
                    reason=action.reason,
                    angle=action.angle,
                    pair=list(planner.pair),
                    moved_ok=ok,
                )
            )
        if action.kind == "stop":
            stop, reason = step, action.reason
            break
    return dict(
        pair=planner.pair,
        branch=planner.branch,
        commands=commands,
        elapsed=step,
        stop=stop,
        reason=reason,
        calls=planner.eyes.calls,
    )


def control(
    api,
    object_type,
    task_text,
    exploration,
    move,
    mode="RF",
    limit=2.25,
    *,
    policy="cautious",
    trace=None,
):
    """Consume search observations and issue turns or 25 cm steps through move(angle, step)."""
    eyes = Percipient(api, object_type, task_text)
    return run(Planner(eyes, mode, limit, policy), exploration, move, trace)


def navigate(
    controller,
    reachable,
    object_type,
    task_text,
    api,
    output_dir,
    mode="RF",
    limit=2.25,
    *,
    policy="cautious",
):
    """Run in a prepared THOR scene. Store RGB frames, decisions and no score labels."""
    from frontier_gain import observations
    from run_live import _save_jpg

    if not reachable:
        raise ValueError("Expected reachable positions")
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    last = None

    def capture(ev, name):
        nonlocal last
        a = ev.metadata["agent"]
        path = out / (name + ".jpg")
        _save_jpg(ev.frame, path)
        last = dict(frame=str(path), agent_pos=dict(a["position"]), agent_yaw=a["rotation"]["y"])
        return last

    def move(angle, n):
        old = last
        if angle is None:
            ev = controller.step(action="MoveAhead", moveMagnitude=0.25)
        else:
            ev = controller.step(
                action="RotateLeft" if angle < 0 else "RotateRight", degrees=abs(angle)
            )
        here = capture(ev, f"local_{n}")
        same = (
            all(
                math.isclose(here["agent_pos"][k], old["agent_pos"][k], abs_tol=0.005, rel_tol=0)
                for k in "xyz"
            )
            and abs(wrap(here["agent_yaw"] - old["agent_yaw"])) < 0.01
        )
        if not ev.metadata["lastActionSuccess"] and not same:
            raise RuntimeError("Unexpected pose drift on failed action")
        return here, not same

    scan = (
        capture(ev, f"search_{j}") for j, ev in enumerate(observations(controller, reachable), 1)
    )
    with (out / "trace.jsonl").open("x") as log:

        def trace(row):
            row["frame"] = Path(last["frame"]).name
            print(json.dumps(row, allow_nan=False), file=log, flush=True)

        result = control(
            api, object_type, task_text, scan, move, mode, limit, policy=policy, trace=trace
        )
    (out / "decision.json").write_text(json.dumps(dict(result, policy=policy), indent=2))
    return result
