#!/usr/bin/env python3
"""Automatic pre-judging of a Table 3 context episode from its .events.jsonl. No API calls.

The agent writes a "find_success" event when perception accepts a frame (structured_actions.py
on wz/context-tasks). Its "obs" holds biome_id, is_raining, sun_brightness, light levels,
lidar block/entity names (rays within 10 blocks, +-60 deg) and voxel block names (5-block
cube). Each condition in the task's "check" (configs/context_tasks.json) is checked against
the LAST find_success event:

  target / near   name (via "aliases") in lidar entities, lidar blocks or voxel blocks
  biome           biome name from biome_id is in the list
  time            day if sun_brightness >= day_sun_brightness_min, else night
  weather         rain <-> is_raining
  bright          same as time == day (MineDojo has no direct brightness reading)

Each check is True, False or None (no data). auto = "fail" if any check is False, "pass" if
all are True, else "unknown". Things only a person can judge from the frame: whether the
target is actually in view, and spatial relations such as "next to".

    python3 tools/context_checks.py EVENTS_JSONL TASK_ID [--profiles configs/context_tasks.json]
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_PROFILES = REPO / "configs/context_tasks.json"


def load_profiles(path=None):
    return json.loads(Path(path or DEFAULT_PROFILES).read_text())


def read_events(path):
    out = []
    p = Path(path)
    if not p.is_file():
        return out
    for line in p.open(encoding="utf-8", errors="replace"):
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def _first(x):
    if isinstance(x, list):
        return x[0] if x else None
    return x


def check_episode(events, task_id, profiles):
    """Return a dict with the last find_success event, per-check results and an overall verdict."""
    task = profiles.get("tasks", {}).get(task_id)
    finds = [e for e in events if e.get("event") == "find_success"]
    perc = [e for e in events if e.get("event") == "perception_call"]
    end = next((e for e in reversed(events) if e.get("event") == "episode_end"), None)
    res = {"task_id": task_id, "found": bool(finds), "find_success_count": len(finds),
           "perception_calls": len(perc), "outcome": (end or {}).get("outcome"),
           "steps": (end or {}).get("steps"), "frame": None, "step_at_find": None,
           "checks": {}, "observed": {}, "auto": "no_find"}
    if task is None:
        res["auto"] = "no_profile"
        return res
    if not finds:
        return res
    f = finds[-1]
    obs = f.get("obs") or {}
    res["frame"] = f.get("image_path")
    res["step_at_find"] = f.get("step")
    names = set(obs.get("lidar_entities") or []) | set(obs.get("lidar_blocks") or []) | set(obs.get("voxel_blocks") or [])
    aliases = profiles.get("aliases", {})
    biome = profiles.get("biome_ids", {}).get(str(_first(obs.get("biome_id"))).split(".")[0])
    sun = _first(obs.get("sun_brightness"))
    rain = _first(obs.get("is_raining"))
    day = None if sun is None else float(sun) >= float(profiles.get("day_sun_brightness_min", 0.5))
    res["observed"] = {"biome": biome, "sun_brightness": sun, "is_raining": rain,
                       "light_level": _first(obs.get("light_level")),
                       "lidar_entities": obs.get("lidar_entities"), "near_blocks": sorted(names - set(obs.get("lidar_entities") or []))}
    chk = task.get("check", {})

    def present(what):
        al = set(aliases.get(what, [what]))
        return bool(al & names) if names else None

    if "target" in chk:
        res["checks"]["target_nearby"] = present(chk["target"])
    for n in chk.get("near", []):
        res["checks"][f"near_{n}"] = present(n)
    if "biome" in chk:
        res["checks"]["biome"] = None if biome is None else biome in chk["biome"]
    if "time" in chk:
        res["checks"]["time"] = None if day is None else (day if chk["time"] == "day" else not day)
    if "weather" in chk:
        res["checks"]["weather"] = None if rain is None else (bool(rain) if chk["weather"] == "rain" else not bool(rain))
    if chk.get("bright"):
        res["checks"]["bright"] = day
    vals = list(res["checks"].values())
    res["auto"] = "fail" if any(v is False for v in vals) else ("pass" if vals and all(v is True for v in vals) else "unknown")
    return res


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--profiles")]
    prof = DEFAULT_PROFILES
    for i, a in enumerate(sys.argv):
        if a == "--profiles":
            prof = sys.argv[i + 1]
            args = [x for x in args if x != prof]
    if len(args) != 2:
        sys.exit("usage: python3 tools/context_checks.py EVENTS_JSONL TASK_ID [--profiles FILE]")
    print(json.dumps(check_episode(read_events(args[0]), args[1], load_profiles(prof)), indent=1, default=str))


if __name__ == "__main__":
    main()
