#!/usr/bin/env python3
"""Check that every Table 3 episode started in the world its config asked for.

    python3 tools/check_context_env.py RUN_DIR [RUN_DIR ...] [--profiles configs/context_tasks.json]

For each row of RUN_DIR/episodes.tsv with a creative task, reads the "env_ready" event that
run_agent.record_env_ready writes after reset, setup commands, start time and warm-up
(before the agent's first step), the episode config, and the agent's stdout log, and checks:

  biome     specified_biome (or biome= from the list) == biome at the spawn point
  time      start_at_night -> night, start_time 6000 -> day (sun_brightness threshold from the
            profiles); not set -> not checked
  weather   initial_weather rain/thunder -> is_raining, clear -> not raining
  peaceful  "setup command: /difficulty peaceful" in stdout and no "Invalid cmd" line
  mobs      every initial_mobs name seen by the lidar during the 360-degree turn
  frozen    allow_time_passage false -> sun_brightness at the last find_success / episode
            snapshot is on the same side (day/night) as at the start (when there is one)

Prints a markdown table (ok / NO / - per check) and exits 1 if any check is NO or an episode
has no env_ready event. Standard library only.
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from context_checks import load_profiles, read_events  # noqa: E402


def first(x):
    return x[0] if isinstance(x, list) and x else x


def main():
    args = sys.argv[1:]
    prof = None
    if "--profiles" in args:
        i = args.index("--profiles")
        prof = args[i + 1]
        del args[i:i + 2]
    if not args:
        sys.exit(__doc__)
    profiles = load_profiles(prof)
    ids = profiles.get("biome_ids", {})
    day_min = float(profiles.get("day_sun_brightness_min", 0.5))
    cols = ["biome", "time", "weather", "peaceful", "mobs", "frozen"]
    print("| run | episode | seed | " + " | ".join(cols) + " | observed |")
    print("|---|---|---|" + "---|" * len(cols) + "---|")
    bad = n = 0
    for run in map(Path, args):
        for m in csv.DictReader((run / "episodes.tsv").open(newline=""), delimiter="\t"):
            if "creative" not in Path(m.get("task_path", "")).parts or m.get("status") not in ("done", "agent_timeout"):
                continue
            n += 1
            ev = read_events(m.get("events_path") or "")
            ready = next((e for e in ev if e.get("event") == "env_ready"), None)
            if ready is None:
                bad += 1
                print(f"| {run.name} | {m['task_name']} | {m['seed']} | " + " | ".join("?" for _ in cols)
                      + " | **no env_ready event** |")
                continue
            try:
                env = json.loads(Path(m["config"]).read_text())["env"]
            except (OSError, ValueError, KeyError):
                env = ready.get("settings") or {}
            obs = ready.get("obs") or {}
            biome = ids.get(str(first(obs.get("biome_id"))).split(".")[0])
            sun = first(obs.get("sun_brightness"))
            rain = first(obs.get("is_raining"))
            day = None if sun is None else float(sun) >= day_min
            ents = ready.get("entities_360") or {}
            try:
                log = Path(m.get("stdout_path") or "").read_text(errors="replace")
            except OSError:
                log = ""
            r = {}
            if env.get("specified_biome"):
                r["biome"] = biome == env["specified_biome"]
            if env.get("start_at_night"):
                r["time"] = day is False
            elif env.get("start_time") is not None:
                r["time"] = day is True
            w = env.get("initial_weather")
            if w in ("rain", "thunder"):
                r["weather"] = bool(rain)
            elif w == "clear":
                r["weather"] = not bool(rain)
            if any("peaceful" in c for c in env.get("setup_commands") or []):
                r["peaceful"] = "setup command: /difficulty peaceful" in log and "Invalid cmd" not in log
            if env.get("initial_mobs"):
                r["mobs"] = all(mob in ents for mob in set(env["initial_mobs"]))
            if env.get("allow_time_passage") is False and day is not None:
                later = [e for e in ev if e.get("event") == "find_success"]
                end = next((e for e in reversed(ev) if e.get("event") == "episode_end"), None)
                snap = (later[-1].get("obs") if later else None) or (end or {}).get("obs_snapshot") \
                    or ((end or {}).get("death") or {}).get("obs") or {}
                s2 = first(snap.get("sun_brightness"))
                if s2 is not None:
                    r["frozen"] = (float(s2) >= day_min) == day
            if any(v is False for v in r.values()):
                bad += 1
            cells = ["-" if k not in r else ("ok" if r[k] else "**NO**") for k in cols]
            seen = f"{biome}, sun {sun if sun is None else round(float(sun), 2)}, rain {rain}, mobs {ents or '{}'}"
            print(f"| {run.name} | {m['task_name']} | {m['seed']} | " + " | ".join(cells) + f" | {seen} |")
    print(f"\n{n} episodes checked, {bad} with a problem.")
    sys.exit(1 if bad or not n else 0)


if __name__ == "__main__":
    main()
