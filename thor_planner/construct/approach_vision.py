"""Multi-turn perception and geometry for the THOR approach controller."""

import json
import math
import re
from math import atan2, cos, degrees, hypot, radians, sin, tan

from build_general import type_word
import verifiers

MODEL = "qwen3-vl-plus"

MATCH_PROMPT = """Two consecutive selected camera views, A then B, of one room. Instruction: {task}
Localize a SINGLE physical target instance satisfying the non-distance requirements in BOTH views. Ignore the distance requirement. Track by appearance, surrounding landmarks and relative placement. If different instances are likely or only one view shows it, set same to false. If identity cannot be resolved use false. Use tight 2D rectangular boxes only. Coordinates are integers in [0,1000] relative to the whole width and height in each view, [left,top,right,bottom]. For a missing object use null. No depth or 3D coordinates. Only return a JSON object with keys same (boolean), A (box or null), B (box or null)."""


def depth_prompt(category):
    """The depth request. The category word is the only substitution."""
    return (
        "Locate every "
        + category
        + " in the image. Output a JSON list with one entry per instance: "
        + '[{"bbox_3d": [x_center, y_center, z_center, x_size, y_size, z_size, roll, pitch, yaw], "label": "'
        + category
        + '"}]. Units are meters in the camera frame. Output only the JSON.'
    )


def _strip_fences(raw):
    return re.sub(r"```(?:json|JSON)?", "", raw or "").strip()


def _nine(value):
    if not isinstance(value, (list, tuple)) or len(value) != 9:
        return None
    try:
        coords = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(item) for item in coords):
        return None
    return coords


def parse_depth_boxes(raw):
    """9-number boxes from bbox_3d or bbox_2d. An empty list means none were found."""
    text = _strip_fences(raw)
    starts = [index for index in (text.find("{"), text.find("[")) if index >= 0]
    if not starts:
        return []
    try:
        data, _end = json.JSONDecoder().raw_decode(text[min(starts) :])
    except json.JSONDecodeError:
        return []
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict) and isinstance(data.get("objects"), list):
        items = data["objects"]
    elif isinstance(data, dict):
        items = [data]
    else:
        return []
    boxes = []
    for item in items:
        if not isinstance(item, dict):
            continue
        coords = _nine(item.get("bbox_3d"))
        if coords is None:
            coords = _nine(item.get("bbox_2d"))
        if coords is not None:
            boxes.append(coords)
    return boxes


def wrap(degrees):
    return (degrees + 180) % 360 - 180


def bbox(value):
    """Accept only non-degenerate boxes in the model's 0..1000 coordinates."""
    if value is None:
        return None
    if (
        not isinstance(value, list)
        or len(value) != 4
        or not all(type(x) in (float, int) and 0 <= x <= 1000 for x in value)
        or value[2] - value[0] < 3
        or value[3] - value[1] < 3
    ):
        raise ValueError("Invalid box")
    return value


def bearing(box):
    """Horizontal angle for a 4:3 image, 60 degree vertical FOV and 30 degree pitch."""
    x = ((box[0] + box[2]) / 1000.0 - 1) * 4 / 3 * tan(radians(30))
    y = (1 - (box[1] + box[3]) / 1000.0) * tan(radians(30))
    return degrees(atan2(x, cos(radians(30)) + y * sin(radians(30))))


def consistent_turn(first, second, boxes):
    """Return a signed turn, or None when the two views cannot be matched."""
    if not boxes["same"] or not boxes["A"] or not boxes["B"]:
        return None
    h1, h2 = bearing(boxes["A"]), bearing(boxes["B"])
    gap = abs(wrap(first.yaw + h1 - second.yaw - h2))
    # Allow more parallax after translation.
    stationary = hypot(first.xyz[0] - second.xyz[0], first.xyz[2] - second.xyz[2]) < 0.08
    if gap > (12 if stationary else 32):
        return None
    return 0 if abs(h2) < 5 else max(-40, min(40, round(h2)))


def decode(raw, *, review=False):
    try:
        data = json.loads(_strip_fences(raw))
        if not isinstance(data, dict) or type(data["same"]) is not bool:
            raise ValueError("Missing identity judgment")
        if review and (
            type(data["matches"]) is not bool or data["far"] not in ("yes", "no", "unknown")
        ):
            raise ValueError("Invalid motion review")
        return dict(
            same=data["same"], matches=data.get("matches"), A=bbox(data["A"]), B=bbox(data["B"])
        )
    except (ValueError, TypeError, KeyError, AttributeError):
        return dict(same=False, matches=False, A=None, B=None)


def brake_prompt(task):
    return (
        task.removesuffix(" It must be within about 1.5 meters of you.")
        + """
Two RGB photographs of the same room were taken immediately before and after walking a short step forward. Locate the SAME physical instance satisfying the request in A and B. Use its visual context and landmarks. Give tight boxes for that same instance, normalized to 0..1000 as [left,top,right,bottom]. If missing or uncertain leave the box null. For the current view B, classify whether that target is clearly further than 1.5 meters from the camera. Answer unknown if depth is ambiguous. Return only JSON {"same":true,"matches":true,"A":[l,t,r,b],"B":[l,t,r,b],"far":"yes|no|unknown"}. Do not guess identity from object category alone."""
    )


def risk(r):
    # Extrapolate the outward drift of the leading edges over just one command.
    if not (r["same"] and r["matches"] and r["A"] and r["B"]):
        return False
    a, b = r["A"], r["B"]
    return any(2 * b[j] - a[j] <= 0 and b[j] < a[j] for j in (0, 1)) or any(
        2 * b[j] - a[j] >= 1000 and b[j] > a[j] for j in (2, 3)
    )


class Percipient:
    """Use the existing gated Active Q&A loop, with additional visual checks at the trigger."""

    def __init__(self, api, kind, task):
        self.api, self.kind, self.task = api, kind, task
        self.calls = 0

    def _stage(self, name):
        # The optional replay client records which stage made each call.
        if hasattr(self.api, "arm"):
            self.api.arm = name

    def _request(self, messages, max_tokens):
        result = verifiers.complete(
            self.api,
            MODEL,
            messages,
            "perception",
            extra_body={"enable_thinking": False},
            max_tokens=max_tokens,
        )
        if result.get("error"):
            raise RuntimeError("Incomplete visual response")
        self.calls += 1
        return result

    def vote(self, frame):
        self._stage("single")
        result = verifiers.verify_gated_active(
            dict(type=self.kind, task_text=self.task), frame.path, http=self._request
        )
        return result["accept"]

    def depth(self, frame):
        self._stage("depth")
        parts = [
            dict(type="image_path", path=str(frame.path)),
            dict(type="text", text=depth_prompt(type_word(self.kind))),
        ]
        raw = self._request([dict(role="user", content=parts)], 384)["raw"]
        return min((b[2] for b in parse_depth_boxes(raw) if min(b[2:6]) > 0), default=None)

    def _pair(self, a, b, prompt, limit):
        parts = [
            dict(type="text", text="View A"),
            dict(type="image_path", path=str(a.path)),
            dict(type="text", text="View B"),
            dict(type="image_path", path=str(b.path)),
            dict(type="text", text=prompt),
        ]
        return self._request([dict(role="user", content=parts)], limit)["raw"]

    def boxes(self, a, b, peek=False):
        self._stage("peek" if peek else "single")
        return decode(self._pair(a, b, MATCH_PROMPT.format(task=self.task), 240))

    def leaving(self, a, b):
        self._stage("after1")
        raw = self._pair(a, b, brake_prompt(self.task), 175)
        return risk(decode(raw, review=True))
