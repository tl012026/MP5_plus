"""Ground truth for one MineDojo frame, and an oracle Percipient that answers from it.

The oracle stands in for MineLLM, so a run measures everything except perception:
the Patroller still writes the questions and decides when to stop, but every
answer is read from the simulator. Percipient also logs scene_ground_truth()
next to every answer from MineLLM or a GPT vision model, so those answers can be
scored against the same frames.

What counts as in view:
- Blocks and entities come from obs["rays"]. A ray counts when its (yaw, pitch)
  offset projects inside a pinhole camera with vertical field of view fov_v_deg
  and the frame's aspect ratio.
- Block hits stop at lidar_range (10 blocks in configs/code_default.yaml), so
  farther blocks, such as distant water, are missing. Entity hits are not cut at
  that range: on real observations pigs 19 to 38 blocks away were reported, and
  they were visible in the frames.
- An entity is dropped when a solid block on the same ray is closer. Past
  lidar_range there is no block to test, so a distant entity behind terrain can
  still be reported.
- Biome, time, weather and brightness come from obs["location_stats"].

Thresholds come from lfnav's calibration on origin/master
(configs/lfnav/default.yaml, calibrate_env_state 2026-11-08): it is day when
sun_brightness >= 0.42, and the scene is bright enough when light_level >= 13.
The 70 degree vertical field of view is lfnav's uncalibrated default.
"""

from __future__ import annotations

import math
import re

DEFAULT_FOV_V_DEG = 70.0
DEFAULT_IMAGE_HW = (512, 820)
TIME_DAY_MIN_SUN = 0.42
BRIGHT_MIN_LIGHT = 13.0
# A solid block this much closer than an entity on the same ray hides the entity.
OCCLUSION_SLACK = 0.5
# lfnav's probe of real observations: a miss is the name "air" (block) or "null" (entity).
MISS_NAMES = {"", "air", "null", "none", "cave air", "void air"}
NOT_CREATURES = {
    "item", "xp orb", "experience orb", "arrow", "painting", "item frame", "falling block",
    "primed tnt", "boat", "minecart", "leash knot", "fireball", "armor stand",
}

# Vanilla Minecraft 1.11 biome ids. Checked on real observations: specified_biome
# forest gave biome_id 4 and specified_biome plains gave 1.
BIOME_NAMES = {
    0: "ocean", 1: "plains", 2: "desert", 3: "extreme hills", 4: "forest", 5: "taiga",
    6: "swampland", 7: "river", 8: "nether", 9: "the end", 10: "frozen ocean",
    11: "frozen river", 12: "ice plains", 13: "ice mountains", 14: "mushroom island",
    15: "mushroom island shore", 16: "beach", 17: "desert hills", 18: "forest hills",
    19: "taiga hills", 20: "extreme hills edge", 21: "jungle", 22: "jungle hills",
    23: "jungle edge", 24: "deep ocean", 25: "stone beach", 26: "cold beach",
    27: "birch forest", 28: "birch forest hills", 29: "roofed forest", 30: "cold taiga",
    31: "cold taiga hills", 32: "mega taiga", 33: "mega taiga hills",
    34: "extreme hills plus", 35: "savanna", 36: "savanna plateau", 37: "mesa",
    38: "mesa plateau f", 39: "mesa plateau", 127: "the void", 129: "sunflower plains",
    130: "desert m", 131: "extreme hills m", 132: "flower forest", 133: "taiga m",
    134: "swampland m", 140: "ice plains spikes", 149: "jungle m", 151: "jungle edge m",
    155: "birch forest m", 156: "birch forest hills m", 157: "roofed forest m",
    158: "cold taiga m", 160: "mega spruce taiga", 161: "mega spruce taiga hills",
    162: "extreme hills plus m", 163: "savanna m", 164: "savanna plateau m",
    165: "mesa bryce", 166: "mesa plateau f m", 167: "mesa plateau m",
}

CATEGORY_ORDER = ("creature", "block", "biome", "time", "weather", "brightness")
# Words that route a question (and the questioner's query type) to a category.
CATEGORY_WORDS = {
    "creature": ("creature", "mob", "animal", "entity", "entities", "monster"),
    "block": ("block", "terrain", "ground", "vegetation", "plant", "material"),
    "biome": (
        "biome", "ecology", "forest", "plain", "desert", "savanna", "taiga", "jungle",
        "swamp", "swampland", "mesa", "beach", "ocean", "mountain", "hill", "tundra",
    ),
    "time": (
        "time", "datetime", "day", "daytime", "night", "nighttime", "morning", "evening",
        "noon", "midnight", "sunset", "sunrise", "dusk", "dawn",
    ),
    "weather": (
        "weather", "rain", "raining", "rainy", "rainyday", "sunny", "sunnyday", "storm",
        "stormy", "thunder", "snowing", "cloud", "cloudy",
    ),
    "brightness": (
        "bright", "brightness", "brightly", "light", "lighting", "lit", "dark", "darkness",
        "dim", "illuminated", "illumination",
    ),
}
MOB_TARGETS = (
    "pig", "cow", "sheep", "chicken", "wolf", "horse", "rabbit", "llama", "squid",
    "villager", "zombie", "skeleton", "creeper", "spider", "enderman", "slime", "witch",
    "ocelot", "mooshroom", "bat", "polar bear", "donkey", "mule",
)
# A named block target and the ray block names that count as seeing it.
BLOCK_TARGETS = {
    "tree": ("wood", "log", "leaves"),
    "wood": ("wood", "log"),
    "log": ("wood", "log"),
    "leaves": ("leaves",),
    "grass": ("grass", "tallgrass"),
    "water": ("water",),
    "sand": ("sand",),
    "stone": ("stone",),
    "dirt": ("dirt",),
    "flower": ("flower",),
    "lava": ("lava",),
    "snow": ("snow",),
    "cactus": ("cactus",),
}
COUNTABLE = set(MOB_TARGETS) | {"tree", "log", "flower", "cactus"}


class OracleObservationError(RuntimeError):
    """The oracle was asked about a frame but has no observation for it."""


def _flat(value):
    """Flatten a numpy array, list or scalar into a list of Python values."""
    if value is None:
        return []
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        value = tolist()
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            out.extend(_flat(item) if isinstance(item, (list, tuple)) else [item])
        return out
    return [value]


def _first(value):
    items = _flat(value)
    return items[0] if items else None


def _float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _at(values, index):
    number = _float(values[index]) if index < len(values) else None
    return math.inf if number is None else number


def _truthy(value):
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


def _name(raw):
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "replace")
    return str(raw).strip().lower().replace("_", " ")


def _round(distance):
    return round(distance, 1) if distance is not None and math.isfinite(distance) else None


def _has_word(text, word):
    """Whole-word match, allowing a plural s/es and trailing digits (leaves2)."""
    return re.search(r"(?<![a-z])" + re.escape(word) + r"(?:s|es)?(?![a-z])", text) is not None


def ray_in_view(yaw_rad, pitch_rad, fov_v_deg=DEFAULT_FOV_V_DEG, image_hw=DEFAULT_IMAGE_HW):
    """True when a lidar ray offset lands inside the frame of a pinhole camera.

    The ray is the view direction turned by yaw, then tilted by pitch, so its
    horizontal image coordinate is tan(yaw) and its vertical one is
    tan(pitch) / cos(yaw). This is exact while the agent looks level.
    """
    if abs(yaw_rad) >= math.pi / 2:
        return False
    height, width = image_hw
    tan_v = math.tan(math.radians(float(fov_v_deg)) / 2.0)
    tan_h = tan_v * float(width) / float(height)
    if abs(math.tan(yaw_rad)) > tan_h + 1e-9:
        return False
    return abs(math.tan(pitch_rad)) <= tan_v * math.cos(yaw_rad) + 1e-9


def scene_ground_truth(obs, fov_v_deg=DEFAULT_FOV_V_DEG, image_hw=DEFAULT_IMAGE_HW):
    """What a perfect perceiver would report for this observation, as plain JSON types."""
    if not isinstance(obs, dict):
        raise OracleObservationError("no MineDojo observation for this frame")
    rays = obs.get("rays") or {}
    block_names = _flat(rays.get("block_name"))
    block_dists = _flat(rays.get("block_distance"))
    solid = _flat(rays.get("is_solid"))
    entity_names = _flat(rays.get("entity_name"))
    entity_dists = _flat(rays.get("entity_distance"))
    yaws = _flat(rays.get("ray_yaw"))
    pitches = _flat(rays.get("ray_pitch"))
    count = max(len(block_names), len(entity_names))
    angles = count > 0 and len(yaws) >= count and len(pitches) >= count

    blocks, entities, in_view = {}, {}, 0
    for i in range(count):
        if angles and not ray_in_view(float(yaws[i]), float(pitches[i]), fov_v_deg, image_hw):
            continue
        in_view += 1
        block = _name(block_names[i]) if i < len(block_names) else ""
        block_d = _at(block_dists, i)
        hit = block not in MISS_NAMES
        if hit:
            seen = blocks.setdefault(block, [0, block_d])
            seen[0] += 1
            seen[1] = min(seen[1], block_d)
        entity = _name(entity_names[i]) if i < len(entity_names) else ""
        if entity in MISS_NAMES:
            continue
        entity_d = _at(entity_dists, i)
        hides = hit and (_truthy(solid[i]) if i < len(solid) else True)
        if hides and block_d + OCCLUSION_SLACK < entity_d:
            continue
        entities[entity] = min(entities.get(entity, math.inf), entity_d)

    view = obs.get("oracle_view")
    if isinstance(view, dict):
        # The creative16 runner (eval/run_creative16.py) puts here what lfnav's judge sees:
        # visible hits on the image-aligned rays, HUD patches left out. Prefer it to MP5's grid.
        entities = {e["name"]: e["distance"] for e in view.get("entities") or []}
        blocks = {b["name"]: [b["rays"], b["distance"]] for b in view.get("blocks") or []}
        in_view = view.get("rays_in_view", in_view)
        count = view.get("rays_total", count)

    loc = obs.get("location_stats") or {}
    biome_id = _float(_first(loc.get("biome_id")))
    biome_id = int(biome_id) if biome_id is not None else None
    sun = _float(_first(loc.get("sun_brightness")))
    raining = _first(loc.get("is_raining"))
    light = _float(_first(loc.get("light_level")))
    return {
        "entities": [
            {"name": name, "distance": _round(dist)}
            for name, dist in sorted(entities.items(), key=lambda kv: (kv[1], kv[0]))
        ],
        "blocks": [
            {"name": name, "rays": hits, "distance": _round(dist)}
            for name, (hits, dist) in sorted(blocks.items(), key=lambda kv: (-kv[1][0], kv[0]))
        ],
        "biome_id": biome_id,
        "biome": BIOME_NAMES.get(biome_id) if biome_id is not None else None,
        "time": None if sun is None else ("day" if sun >= TIME_DAY_MIN_SUN else "night"),
        "sun_brightness": None if sun is None else round(sun, 3),
        "weather": None if raining is None else ("rain" if _truthy(raining) else "clear"),
        "light_level": light,
        "brightness": None if light is None else (
            "sufficient" if light >= BRIGHT_MIN_LIGHT else "insufficient"),
        "rays_in_view": in_view,
        "rays_total": count,
        "fov_filtered": angles,
        "fov_v_deg": float(fov_v_deg),
        "source": "lfnav_aligned_rays" if isinstance(view, dict) else "mp5_lidar",
    }


def _distance_phrase(distance):
    if distance is None:
        return "at an unknown distance"
    blocks = max(1, int(round(distance)))
    return f"about {blocks} block{'s' if blocks != 1 else ''} away"


def _target_sentence(gt, target):
    if target in BLOCK_TARGETS:
        aliases = BLOCK_TARGETS[target]
        found = [b for b in gt["blocks"] if any(_has_word(b["name"], a) for a in aliases)]
    else:
        found = [e for e in gt["entities"] if _has_word(e["name"], target)]
    article = "a " if target in COUNTABLE else ""
    if not found:
        return f"No, I cannot see {article}{target}."
    names = sorted({item["name"] for item in found})
    detail = f" ({', '.join(names)})" if names != [target] else ""
    distances = [item["distance"] for item in found if item["distance"] is not None]
    nearest = min(distances) if distances else None
    return f"Yes, I can see {article}{target}{detail}, {_distance_phrase(nearest)}."


def _creature_sentence(gt):
    seen = [e for e in gt["entities"] if e["name"] not in NOT_CREATURES]
    if not seen:
        return "There are no creatures in view."
    listed = ", ".join(f"{e['name']} ({_distance_phrase(e['distance'])})" for e in seen)
    return f"The creatures in view are: {listed}."


def _block_sentence(gt):
    if not gt["blocks"]:
        return "No blocks are in view."
    return "The blocks in view are: " + ", ".join(b["name"] for b in gt["blocks"]) + "."


def _biome_sentence(gt):
    if gt["biome"]:
        return f"This is a {gt['biome']} biome."
    if gt["biome_id"] is not None:
        return f"This is an unknown biome (id {gt['biome_id']})."
    return "I cannot tell the biome."


def _time_sentence(gt):
    return {"day": "It is daytime.", "night": "It is nighttime."}.get(
        gt["time"], "I cannot tell the time of day.")


def _weather_sentence(gt):
    return {"rain": "It is raining.", "clear": "The weather is clear, with no rain."}.get(
        gt["weather"], "I cannot tell the weather.")


def _brightness_sentence(gt):
    level = gt["light_level"]
    if gt["brightness"] == "sufficient":
        return f"The scene is brightly lit (light level {level:g})."
    if gt["brightness"] == "insufficient":
        return f"The scene is dark (light level {level:g})."
    return "I cannot tell the brightness."


SENTENCES = {
    "creature": _creature_sentence,
    "block": _block_sentence,
    "biome": _biome_sentence,
    "time": _time_sentence,
    "weather": _weather_sentence,
    "brightness": _brightness_sentence,
}


def route_question(question, query_type=None):
    """Return (named targets, categories) mentioned by the question or its query type."""
    text = " ".join(str(part) for part in (query_type, question) if part).lower()
    targets = [t for t in MOB_TARGETS + tuple(BLOCK_TARGETS) if _has_word(text, t)]
    categories = [c for c in CATEGORY_ORDER if any(_has_word(text, w) for w in CATEGORY_WORDS[c])]
    return targets, categories


def answer_question(gt, question, query_type=None):
    """Answer one question from ground truth. Unrecognized questions get a full description."""
    targets, categories = route_question(question, query_type)
    if not targets and not categories:
        categories = list(CATEGORY_ORDER)
    sentences = [_target_sentence(gt, t) for t in targets]
    sentences += [SENTENCES[c](gt) for c in categories]
    return " ".join(sentences)


class OraclePercipient:
    """Answers Percipient questions from the simulator instead of the image."""

    def __init__(self, obs_provider, fov_v_deg=DEFAULT_FOV_V_DEG, image_hw=DEFAULT_IMAGE_HW):
        if not callable(obs_provider):
            raise TypeError("obs_provider must be callable")
        self.obs_provider = obs_provider
        self.fov_v_deg = float(fov_v_deg)
        self.image_hw = tuple(image_hw)

    def ground_truth(self):
        return scene_ground_truth(self.obs_provider(), self.fov_v_deg, self.image_hw)

    def query(self, human_message, image_path=None, query_type=None):
        # image_path is unused; the answer comes from the observation of the same frame.
        return answer_question(self.ground_truth(), human_message, query_type)
