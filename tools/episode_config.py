#!/usr/bin/env python3
"""Write one episode's config: a base YAML plus max_steps and the task's context settings.

    python3 tools/episode_config.py BASE_CONFIG MAX_STEPS TASK_JSON OUT_JSON \
        [--profiles configs/context_tasks.json] [--biome NAME]

The task's profile is looked up by the task file's basename (e.g. "2-4" for
tasks/creative/2-4.json). Process tasks have no profile and only get max_steps.
The profile file's "env_defaults" (applied to every task with a profile, e.g.
setup_commands ["/difficulty peaceful"]) and then the task's own "env" entries override config.env (MineDojo settings read by run_agent.py:
specified_biome, start_at_night, start_time, allow_time_passage, initial_weather,
initial_mobs, setup_commands, ...). For a task with "rotate_biome": true, --biome is required and sets
specified_biome; for any other task --biome is refused. The output is JSON, which
config.load_config reads as YAML. Prints the env settings that were applied.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "MP5_agent/agent"))
from config import load_config, validate_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("max_steps", type=int)
    ap.add_argument("task")
    ap.add_argument("out")
    ap.add_argument("--profiles", default=str(REPO / "configs/context_tasks.json"))
    ap.add_argument("--biome", default="")
    a = ap.parse_args()

    cfg = load_config(a.base)
    cfg.pop("_path", None)
    cfg["eval"]["max_steps"] = a.max_steps
    task_id = Path(a.task).stem
    doc = json.loads(Path(a.profiles).read_text()) if Path(a.profiles).is_file() else {}
    profiles = doc.get("tasks", {})
    prof = profiles.get(task_id)
    applied = {}
    if prof is None:
        if "creative" in Path(a.task).parts:
            sys.exit(f"no profile for creative task {task_id!r} in {a.profiles}")
        if a.biome:
            sys.exit(f"--biome given for {task_id!r}, which has no profile")
    else:
        applied.update(doc.get("env_defaults", {}))
        applied.update(prof.get("env", {}))
        if prof.get("rotate_biome"):
            if not a.biome:
                sys.exit(f"task {task_id!r} rotates biomes; give biome=<name> in the list")
            applied["specified_biome"] = a.biome
        elif a.biome:
            sys.exit(f"task {task_id!r} has a fixed biome ({applied.get('specified_biome')}); remove biome= from the list")
        cfg["env"].update(applied)
    validate_config(cfg)
    Path(a.out).write_text(json.dumps(cfg, indent=1))
    print(json.dumps(applied, sort_keys=True))


if __name__ == "__main__":
    main()
