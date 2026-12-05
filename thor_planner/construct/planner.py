"""Text-only planner. Perception and stopping stay with the gated verifier."""

import json
import math

import build_general as bg
import run_live as live
from verifiers import complete

# 0–1000 normalized boxes. A model missing from this map raises when a box is converted.
BBOX_SCALE = {
    "qwen3-vl-8b": 1000,
    "qwen/qwen3-vl-8b-instruct": 1000,
}
MERGE_M = 0.75
RADII = {"near": 1.0, "mid": 2.25, "far": 4.0}
SCAN_TURNS = 12
SCAN_STEP = 30
FORBIDDEN_KEYS = {"roles", "dist", "px", "objectId", "violates", "kinds"}


def require_bbox_scale(model):
    scale = BBOX_SCALE.get(model) if isinstance(BBOX_SCALE, dict) else None
    if scale is None:
        raise RuntimeError("BBOX_SCALE is unset")
    return scale


def wrap_deg(value):
    return (float(value) + 540.0) % 360.0 - 180.0


def bearing_deg(cx, width, height, fov):
    """Horizontal bearing in degrees. Positive is to the right. fov is vertical."""
    tan_h = math.tan(math.radians(fov / 2.0)) * float(width) / float(height)
    return math.degrees(math.atan((float(cx) - width / 2.0) / (width / 2.0) * tan_h))


def box_center_x(box, width, model):
    scale = require_bbox_scale(model)
    x1, _y1, x2, _y2 = [float(value) for value in box]
    center = (x1 + x2) / 2.0
    return center / float(scale) * float(width)


def _pixel_box(box, width, height, scale):
    x1, y1, x2, y2 = [float(value) for value in box]
    if scale == "norm1000":
        if max(x1, y1, x2, y2) > 1000.0:
            return None
        x1, x2 = x1 / 1000.0 * width, x2 / 1000.0 * width
        y1, y2 = y1 / 1000.0 * height, y2 / 1000.0 * height
    if min(x1, y1) < -1.0 or x2 > width + 1.0 or y2 > height + 1.0:
        return None
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def convention_for_frame(objects, width, height, gt_pixels):
    """Pick pixels or norm1000 by which box still contains the ground-truth mask."""
    if not objects or gt_pixels <= 0:
        return None
    votes = []
    for obj in objects:
        areas = {}
        for scale in ("pixels", "norm1000"):
            area = _pixel_box(obj["bbox_2d"], width, height, scale)
            if area is not None and area + 1e-6 >= float(gt_pixels):
                areas[scale] = area
        if not areas:
            continue
        votes.append(min(areas, key=lambda scale: (areas[scale] - gt_pixels, scale)))
    if not votes or len(set(votes)) != 1:
        return None
    return votes[0]


def convention_from_frames(frames):
    scales = [convention_for_frame(item["objects"], item["width"], item["height"], item["gt_pixels"]) for item in frames]
    if not scales or any(scale is None for scale in scales) or len(set(scales)) != 1:
        return None
    return scales[0]


def _json_object(raw):
    start = (raw or "").find("{")
    if start < 0:
        raise ValueError("no json")
    data, _end = json.JSONDecoder().raw_decode(raw[start:])
    if not isinstance(data, dict):
        raise ValueError("not an object")
    return data


def parse_localize(raw):
    """Keep at most three objects. A parse failure is an empty list."""
    try:
        objects = _json_object(raw).get("objects")
        if not isinstance(objects, list):
            return []
    except (ValueError, json.JSONDecodeError, TypeError):
        return []
    kept = []
    for item in objects:
        if len(kept) == 3:
            break
        if not isinstance(item, dict):
            continue
        box = item.get("bbox_2d")
        distance = item.get("distance")
        if distance not in RADII or not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            coords = [float(value) for value in box]
        except (TypeError, ValueError):
            continue
        kept.append({"bbox_2d": coords, "distance": distance})
    return kept


def parse_planner(raw, allow_ask):
    """A bad reply, or a second ask, becomes explore."""
    try:
        data = _json_object(raw)
        action = data.get("action")
        if action == "scan":
            return {"action": "scan"}
        if action == "explore":
            return {"action": "explore"}
        if action == "go":
            bearing = float(data["bearing_deg"])
            meters = float(data["meters"])
            if not math.isfinite(bearing) or not math.isfinite(meters):
                raise ValueError("non finite")
            bearing = min(180.0, max(-180.0, bearing))
            meters = 3.0 if meters > 3.0 else meters
            if meters <= 0:
                meters = 1e-3
            return {"action": "go", "bearing_deg": bearing, "meters": meters}
        if action == "ask":
            question = data.get("question")
            if allow_ask and isinstance(question, str) and question.strip():
                return {"action": "ask", "question": question.strip()}
    except (ValueError, json.JSONDecodeError, TypeError, KeyError):
        pass
    return {"action": "explore"}


def world_point(position, yaw, bearing, distance_bin):
    radius = RADII[distance_bin]
    heading = math.radians(float(yaw) + float(bearing))
    return {
        "x": float(position["x"]) + radius * math.sin(heading),
        "z": float(position["z"]) + radius * math.cos(heading),
    }


def merge_sighting(candidates, sighting):
    for candidate in candidates:
        if math.hypot(candidate["x"] - sighting["x"], candidate["z"] - sighting["z"]) <= MERGE_M:
            candidate.update(sighting)
            return candidates
    candidates.append(sighting)
    return candidates


def direction_bins(position, yaw, reach, seen):
    totals = [0] * 12
    unseen = [0] * 12
    farthest = [0.0] * 12
    for index, point in enumerate(reach or []):
        dx = float(point["x"]) - float(position["x"])
        dz = float(point["z"]) - float(position["z"])
        distance = math.hypot(dx, dz)
        relative = wrap_deg(math.degrees(math.atan2(dx, dz)) - float(yaw))
        sector = int((relative + 180.0) // 30.0)
        if sector >= 12:
            sector = 0
        if sector < 0:
            sector = 0
        totals[sector] += 1
        farthest[sector] = max(farthest[sector], distance)
        if index not in seen:
            unseen[sector] += 1
    rows = []
    for sector in range(12):
        share = 0.0 if totals[sector] == 0 else unseen[sector] / float(totals[sector])
        rows.append({"free_m": round(farthest[sector], 3), "unexplored": round(share, 3)})
    return rows


def public_candidate(candidate, position, yaw):
    dx = candidate["x"] - float(position["x"])
    dz = candidate["z"] - float(position["z"])
    bearing = wrap_deg(math.degrees(math.atan2(dx, dz)) - float(yaw))
    return {
        "bearing_now_deg": round(bearing, 1),
        "distance_now_m": round(math.hypot(dx, dz), 3),
        "bin": candidate["bin"],
        "gate": bool(candidate["gate"]),
        "accepted": bool(candidate["accepted"]),
        "qa": list(candidate.get("qa") or [])[-8:],
    }


def info_pool(instruction, position, yaw, step, steps_left, candidates, reach, seen, last_move, requests):
    ordered = sorted(
        candidates,
        key=lambda item: math.hypot(item["x"] - float(position["x"]), item["z"] - float(position["z"])),
    )[:6]
    pool = {
        "instruction": instruction,
        "pose": {
            "x": round(float(position["x"]), 3),
            "z": round(float(position["z"]), 3),
            "yaw": round(float(yaw), 1),
            "step": int(step),
            "steps_left": int(steps_left),
        },
        "candidates": [public_candidate(item, position, yaw) for item in ordered],
        "directions": direction_bins(position, yaw, reach, seen),
        "last_move": {
            "requested": last_move.get("requested"),
            "moved": round(float(last_move.get("moved") or 0.0), 3),
            "blocked": bool(last_move.get("blocked")),
        },
        "requests": list(requests)[-3:],
    }
    _reject_ground_truth(pool)
    return pool


def _reject_ground_truth(node):
    if isinstance(node, dict):
        leaked = FORBIDDEN_KEYS.intersection(node)
        if leaked:
            raise RuntimeError("ground truth in planner pool")
        for value in node.values():
            _reject_ground_truth(value)
    elif isinstance(node, list):
        for value in node:
            _reject_ground_truth(value)


def qa_lines(decision):
    lines = []
    for pair in decision.get("qa_trace") or []:
        lines.append("Q: " + str(pair.get("question") or ""))
        lines.append("A: " + str(pair.get("answer") or ""))
    return lines[-8:]


def gate_raw(decision):
    for call in (decision.get("log") or {}).get("calls") or []:
        if call.get("role") == "gate":
            return call.get("raw") or ""
    return ((decision.get("log") or {}).get("raw")) or ""


def shortest_corners(controller, event, target):
    from thor_min import shortest_corners as impl
    return impl(controller, event, target)


def turn_to(controller, event, tx, tz):
    from thor_min import turn_to as impl
    return impl(controller, event, tx, tz)


def _camera():
    package = bg.load_package()
    return package.W, package.H, package.FOV


class PlannerStream:
    """Yield a frame for every rotation and move. The planner runs only at decision points."""

    def __init__(self, controller, reach, task, client, model, extra_body, step_log=None, max_steps=300):
        self.controller = controller
        self.reach = list(reach or [])
        self.instruction = task.get("task_text") or task.get("instruction") or ""
        self.category = bg.type_word(task.get("type") or "object")
        self.client = client
        self.model = model
        self.extra_body = extra_body
        self.step_log = step_log
        self.max_steps = max_steps
        self.calls = []
        self.candidates = []
        self.requests = []
        self.seen = set()
        self.queue = []
        self.scan_left = 0
        self.just_scanned = False
        self.plan_finished = False
        self.last_move = None
        self.remaining = 0
        self.move_record = {"requested": None, "moved": 0.0, "blocked": False}
        self.planner_steps = []
        self._system = None
        self._start_scan()
        self._events = self._iterate()

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._events)

    def send(self, _budget):
        return self._events.send(_budget)

    def take_calls(self):
        found = self.calls
        self.calls = []
        return found

    def _start_scan(self):
        self.queue = [{"op": "rotate"} for _ in range(SCAN_TURNS)]
        self.scan_left = SCAN_TURNS
        self.just_scanned = False
        self.plan_finished = False
        self.move_record = {"requested": "scan", "moved": 0.0, "blocked": False}

    def _iterate(self):
        while True:
            event = self._produce()
            if event is None:
                return
            yield event

    def _produce(self):
        while self.queue:
            action = self.queue.pop(0)
            event, failed = self._execute(action)
            if failed:
                self.queue.clear()
                self.scan_left = 0
                self.move_record["blocked"] = True
                self.plan_finished = True
            if event is None:
                continue
            if action["op"] == "rotate":
                self.scan_left = max(0, self.scan_left - 1)
                if self.scan_left == 0:
                    self.just_scanned = True
            elif not self.queue:
                self.plan_finished = True
            return event
        return None

    def _execute(self, action):
        if action["op"] == "rotate":
            event = self.controller.step(action="RotateRight", degrees=SCAN_STEP, raise_for_failure=True)
            live.mark_seen(self.seen, self.reach, event)
            return event, False
        if action["op"] == "turn":
            previous = self.controller.last_event
            turned = turn_to(self.controller, previous, action["x"], action["z"])
            if turned is previous:
                return None, False
            live.mark_seen(self.seen, self.reach, turned)
            return turned, not turned.metadata.get("lastActionSuccess", True)
        origin = self.controller.last_event.metadata["agent"]["position"]
        event = self.controller.step(action="MoveAhead", moveMagnitude=live.GRID_STEP)
        success = bool(event.metadata.get("lastActionSuccess", False))
        if success:
            moved = live.horiz(origin, event.metadata["agent"]["position"])
            self.move_record["moved"] = float(self.move_record.get("moved") or 0.0) + float(moved)
            live.mark_seen(self.seen, self.reach, event)
            remaining = live.horiz(event.metadata["agent"]["position"], action)
            previous = live.horiz(origin, action)
            if remaining >= live.ARRIVE_M and remaining < previous - 1e-4:
                self.queue.insert(0, action)
            elif remaining >= live.ARRIVE_M:
                return event, True
        return event, not success

    def observe(self, step, item, decision, frame_path):
        localize = self._call(
            self._localize_messages(frame_path), "localize", 200,
        )
        objects = parse_localize(localize.get("raw") or "")
        self._add_sightings(objects, item, decision)
        trigger = self.just_scanned or self.plan_finished or (
            bool(decision.get("accept")) and not decision.get("stopped")
        )
        finished_move = {
            "requested": self.move_record.get("requested"),
            "moved": self.move_record.get("moved"),
            "blocked": bool(self.move_record.get("blocked")),
        }
        self.just_scanned = False
        self.plan_finished = False
        planned = None
        request = None
        if trigger and not decision.get("stopped"):
            planned, request = self._decide(step, item)
        self._write(step, decision, localize.get("raw") or "", planned, request, finished_move)

    def _decide(self, step, item):
        pool = self._pool(step, item, True)
        reply = self._call(self._planner_messages(pool), "planner", 200)
        self.planner_steps.append(step)
        action = parse_planner(reply.get("raw") or "", True)
        request = None
        raw = reply.get("raw") or ""
        if action["action"] == "ask":
            answered = self._call(
                self._request_messages(frame_question=action["question"], frame_path=self._frame),
                "request", 150,
            )
            request = {"question": action["question"], "answer": answered.get("raw") or ""}
            self.requests.append(request)
            follow_pool = self._pool(step, item, False)
            follow = self._call(self._planner_messages(follow_pool), "planner", 200)
            self.planner_steps.append(step)
            raw = [raw, follow.get("raw") or ""]
            action = parse_planner(follow.get("raw") or "", False)
        self._apply(action, item)
        return {"pool": pool, "planner_raw": raw, "action": action["action"]}, request

    def _apply(self, action, item):
        self.move_record = {"requested": action["action"], "moved": 0.0, "blocked": False}
        self.scan_left = 0
        if action["action"] == "scan":
            self._start_scan()
            return
        if action["action"] == "go":
            self.queue = self._go_actions(item, action["bearing_deg"], action["meters"])
        else:
            self.queue = self._explore_actions(item)
        self.plan_finished = False
        self.just_scanned = False

    def _go_actions(self, item, bearing, meters):
        position = item["agent_pos"]
        heading = math.radians(float(item["agent_yaw"]) + float(bearing))
        point = {
            "x": float(position["x"]) + float(meters) * math.sin(heading),
            "y": float(position.get("y") or 0.0),
            "z": float(position["z"]) + float(meters) * math.cos(heading),
        }
        if not self.reach:
            return []
        goal = min(self.reach, key=lambda place: (live.horiz(place, point), place.get("x", 0), place.get("z", 0)))
        return self._path_actions(goal)

    def _explore_actions(self, item):
        frontier = [index for index in range(len(self.reach)) if index not in self.seen]
        if not frontier:
            return []
        origin = item["agent_pos"]
        goal_index = min(frontier, key=lambda index: (live.horiz(origin, self.reach[index]), index))
        self.seen.add(goal_index)
        return self._path_actions(self.reach[goal_index])

    def _path_actions(self, goal):
        event = self.controller.last_event
        corners = shortest_corners(self.controller, event, goal)[1:]
        actions = []
        for corner in corners:
            actions.append({"op": "turn", "x": float(corner["x"]), "z": float(corner["z"])})
            actions.append({
                "op": "move", "x": float(corner["x"]), "y": float(corner.get("y") or 0.0), "z": float(corner["z"]),
            })
        return actions

    def _add_sightings(self, objects, item, decision):
        if not objects:
            return
        width, _height, fov = _camera()
        position = item["agent_pos"]
        yaw = item["agent_yaw"]
        lines = qa_lines(decision)
        gate = bool((decision.get("log") or {}).get("gate_passed"))
        accepted = bool(decision.get("accept"))
        for obj in objects:
            center = box_center_x(obj["bbox_2d"], width, self.model)
            bearing = bearing_deg(center, width, *_camera()[1:])
            point = world_point(position, yaw, bearing, obj["distance"])
            merge_sighting(self.candidates, {
                "x": point["x"],
                "z": point["z"],
                "bin": obj["distance"],
                "gate": gate,
                "accepted": accepted,
                "qa": lines,
            })

    def _pool(self, step, item, allow_ask):
        pool = info_pool(
            self.instruction, item["agent_pos"], item["agent_yaw"], step,
            max(0, self.max_steps - int(step)), self.candidates, self.reach, self.seen,
            self.move_record, self.requests,
        )
        pool["ask_allowed"] = bool(allow_ask)
        return pool

    def _planner_messages(self, pool):
        if self._system is None:
            from pathlib import Path
            self._system = (Path(__file__).resolve().parents[1] / "prompts" / "planner_system.txt").read_text()
        return [
            {"role": "system", "content": self._system},
            {"role": "user", "content": json.dumps(pool, ensure_ascii=True)},
        ]

    def _localize_messages(self, frame_path):
        self._frame = frame_path
        text = (
            "Find every {category} in the image. Reply with JSON only: "
            '{{"objects": [{{"bbox_2d": [x1, y1, x2, y2], "distance": "near"}}]}}. '
            'distance is "near" (under 1.5 m), "mid" (1.5 to 3 m) or "far" (over 3 m). '
            'If there is none, reply {{"objects": []}}.'
        ).format(category=self.category)
        return [{"role": "user", "content": [
            {"type": "image_path", "path": str(frame_path)},
            {"type": "text", "text": text},
        ]}]

    def _request_messages(self, frame_question, frame_path):
        from verifiers import _prompt
        return [
            {"role": "system", "content": _prompt("gpt-vision-active_perception_system.txt")},
            {"role": "user", "content": [
                {"type": "image_path", "path": str(frame_path)},
                {"type": "text", "text": frame_question},
            ]},
        ]

    def _call(self, messages, role, max_tokens):
        result = complete(
            self.client, self.model, messages, role,
            extra_body=self.extra_body, max_tokens=max_tokens,
        )
        self.calls.append(result)
        return result

    def _write(self, step, decision, localize_raw, planned, request, finished_move):
        if self.step_log is None:
            return
        row = {
            "step": step,
            "gate_raw": gate_raw(decision),
            "localize_raw": localize_raw,
            "accept": bool(decision.get("accept")),
        }
        if planned is not None:
            row["pool"] = planned.get("pool")
            row["planner_raw"] = planned.get("planner_raw")
            row["request"] = request
            row["move"] = finished_move
        with open(self.step_log, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
