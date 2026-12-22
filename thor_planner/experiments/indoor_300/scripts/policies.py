"""Paper policy variants on top of the public cautious_approach controller."""

import cautious_approach as ca
from build_general import type_word

ARMS = ("direct", "full", "frontier", "noqa", "one", "noapproach", "norecovery", "stop")
DIRECT = (
    "{task}\nBased only on the current camera image, is the entire task "
    "satisfied right now? Reply only YES or NO."
)


class Direct(ca.Percipient):
    def ask(self, frame, text, limit):
        parts = [{"type": "image_path", "path": str(frame.path)}, {"type": "text", "text": text}]
        return self._request([{"role": "user", "content": parts}], limit)["raw"]

    def vote(self, frame):
        raw = self.ask(frame, DIRECT.format(task=self.task), 16)
        return raw.strip().strip(".*! \n").lower() == "yes"


class SinglePass(Direct):
    """Keep the original gate and replace the following dialogue with Direct."""

    def vote(self, frame):
        prompt = (f"Is a {type_word(self.kind)} clearly visible and close to the camera "
                  "(about 1.5 m or less)? Reply only yes or no.")
        return self.ask(frame, prompt, 8).strip().lower() == "yes" and super().vote(frame)


class StopOnPair(ca.Planner):
    def scan(self, frame):
        first = self.memory.vote(frame, self.eyes.vote(frame))
        if first is None:
            return ca.EXPLORE
        self.pair = [first.step, frame.step]
        if self.branch == "S" and "F" in self.mode:
            depth = self.eyes.depth(frame)
            if depth is not None and depth > self.limit:
                return self.resume("F")
        return ca.stop("confirmed")


class OneVote(ca.Planner):
    """Use a second image for alignment without requiring a second positive vote."""

    def scan(self, frame):
        if not self.eyes.vote(frame):
            return ca.EXPLORE
        self.origin = frame
        self.pair = [frame.step]
        if self.branch == "S":
            depth = self.eyes.depth(frame)
            if depth is not None and depth > self.limit:
                return self.resume("F")
        return ca.Action("approach", "peek", 12.0)

    def blocked(self, frame):
        # Recovery needs budget for only one further search observation.
        yaw = ca.wrap(self.origin.yaw - frame.yaw)
        if self.branch != "S" or frame.step + int(abs(yaw) > 0.01) + 1 > ca.BUDGET:
            return ca.stop("blocked")
        if not self.stationary(frame):
            return ca.stop("drift")
        return ca.Action("approach", "reset", yaw) if abs(yaw) > 0.01 else self.resume("R")


def controller(arm, api, category, instruction):
    if arm not in ARMS:
        raise ValueError(arm)
    eyes = {"direct": Direct, "noqa": SinglePass}.get(arm, ca.Percipient)
    planner = {"direct": StopOnPair, "stop": StopOnPair, "noapproach": StopOnPair,
               "one": OneVote}.get(arm, ca.Planner)
    mode = {"direct": "S", "stop": "S", "norecovery": "S", "noapproach": "F"}.get(arm, "RF")
    return planner(eyes(api, category, instruction), mode, 2.25, "cautious")


def explore(arm, controller, reach):
    if arm == "frontier":
        from run_min_integrated import observations
    else:
        from frontier_gain import observations
    return observations(controller, reach)
