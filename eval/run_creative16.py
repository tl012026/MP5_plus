#!/usr/bin/env python3
"""Run MP5 on the shared creative16-v3 scenes (benchmark/creative16/README.md, "MP5 hookup").

The scene comes from lfnav.env.scene.make_scene_env (spec, difficulty, seed, configs/lfnav/main.yaml);
nothing here places blocks or summons mobs. MP5 runs on that env through MP5SceneEnv, and
every step is judged with lfnav.gt.judge (SR-a / SR-b on the image-aligned rays).

Modes
  llm    MP5 as published: Planner, Patroller and Percipient (--answer-model, e.g. oracle).
  gt     MP5's Find with no LLM; the episode stops on the first step whose frame meets SR-a.
  never  MP5's Find with no LLM and no stop: a probe of the scene, time and weather.

Start-up ablation (--startup; stock MP5 is "stock"):
  stock       MP5's warmup action, a 90-degree left turn before the judge starts (env.warmup_action).
  noturn      the warmup action becomes a no-op step, so Find starts on the scene's own heading.
  lookaround  no-op warmup, then four judged 90-degree left turns (a full look around) before Find.

Deviations from creative16-v3 (see docs/mp5_creative16.md):
  - MP5's own 24x24 lidar grid (range 10) is appended after lfnav's rays (extra_lidar_rays);
    MP5's actions index those rays. lfnav's aligned and wide rays are unchanged.
  - MP5's start inventory (dirt, coal) is given after the scene is built; its movement uses dirt.

  python eval/run_creative16.py --mode gt --tasks 1-1 4-4 --seeds 9 19 --out OUT [--shard 0/3]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
AGENT = REPO / "MP5_agent" / "agent"
for p in (str(REPO), str(AGENT), str(REPO / "eval")):
    if p not in sys.path:
        sys.path.insert(0, p)

from lfnav.config import load_config  # noqa: E402
from lfnav.geom import patch_grid  # noqa: E402
from lfnav.gt.camera import patch_ignore  # noqa: E402
from lfnav.gt.judge import aligned_target_distance, judge_episode, judge_stop  # noqa: E402
from lfnav.gt.scene_state import mapped_biome, resolve_label, scene_state_from_obs  # noqa: E402
from lfnav.obsutil import position_of  # noqa: E402
from lfnav.types import TaskSpec  # noqa: E402

from creative16_report import inspected_steps_of  # noqa: E402

PROTOCOL_CONFIG = REPO / "configs" / "lfnav" / "main.yaml"
SPECS = REPO / "lfnav" / "tasks" / "specs"
ALL_TASKS = [f"{a}-{b}" for a in range(1, 5) for b in range(1, 5)]
# Minecraft 1.11 biome ids, printed next to lfnav's table so the two can be compared.
VANILLA_BIOMES = {0: "ocean", 1: "plains", 2: "desert", 3: "extreme_hills", 4: "forest", 5: "taiga",
                  6: "swampland", 7: "river", 12: "ice_flats", 16: "beaches", 18: "forest_hills",
                  21: "jungle", 24: "deep_ocean", 27: "birch_forest", 29: "roofed_forest",
                  35: "savanna", 129: "mutated_plains", 132: "mutated_forest"}
NOOP = [0, 0, 0, 12, 12, 0, 0, 0]
STARTUPS = {"stock": None, "noturn": {"warmup_action": NOOP, "lookaround_turns": 0},
            "lookaround": {"warmup_action": NOOP, "lookaround_turns": 4}}
MC_DEATH = re.compile(r"\[Server thread/INFO\]: MineDojoAgent0 (.+)$")


# ---------------------------------------------------------------- configs

def mp5_lidar_rays(env_cfg):
    """The ray list MP5's make_minedojo_env builds (run_agent.py), in the same order."""
    p0, p1, ps = env_cfg["lidar_pitch"]
    y0, y1, ys = env_cfg["lidar_yaw"]
    return [(float(np.pi * pitch / 180), float(np.pi * yaw / 180), float(env_cfg["lidar_range"]))
            for pitch in np.arange(p0, p1, ps) for yaw in np.arange(y0, y1, ys)]


def protocol_cfg(mp5_config, voxel_radius=None):
    cfg = load_config(PROTOCOL_CONFIG)
    cfg["extra_lidar_rays"] = mp5_lidar_rays(mp5_config["env"])
    env, mine = mp5_config["env"], cfg.get("minedojo") or {}
    same = {"task_id": "task_id", "image_size": "image_size", "voxel_radius": "voxel_radius",
            "spawn_rate": "spawn_rate", "break_speed_multiplier": "break_speed_multiplier"}
    diff = {k: (env.get(k), mine.get(v)) for k, v in same.items()
            if env.get(k) is not None and list(np.atleast_1d(env.get(k))) != list(np.atleast_1d(mine.get(v)))}
    if diff:
        raise RuntimeError(f"MP5 env settings differ from creative16's MineDojo settings: {diff}")
    if voxel_radius is not None:
        cfg["minedojo"] = dict(mine, voxel_radius=int(voxel_radius))
    return cfg


def load_spec(task_id):
    return TaskSpec.from_dict(json.loads((SPECS / f"{task_id}.json").read_text()))


def mp5_task_file(spec, where):
    """MP5's task list for one creative16 spec. The text is the spec's description."""
    path = Path(where) / "creative" / f"{spec.id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([{
        "task": spec.target, "quantity": 1, "material": None, "tool": None, "platform": None,
        "tips": None, "description": spec.description,
    }], indent=2))
    return path


# ---------------------------------------------------------------- env adapter

def _arrays(loc):
    """lfnav turns location_stats into Python scalars; MP5 expects MineDojo's arrays."""
    out = {}
    for key, val in (loc or {}).items():
        if key == "pos":
            out[key] = None if val is None else np.asarray(val, dtype=float)
        elif isinstance(val, (bool, int, float, np.number)):
            out[key] = np.asarray([val])
        else:
            out[key] = val
    return out


class MP5SceneEnv:
    """The creative16 env as MP5 sees it.

    reset() returns the scene make_scene_env built (a second reset would drop the mobs).
    step() hands MP5 its own lidar rays as obs["rays"], MineDojo-style location_stats, voxels
    cut to MP5's radius, and obs["oracle_view"]: what the judge sees on the aligned rays.
    The latest full lfnav observation stays in self.lfnav_obs for the judge.
    """

    apply_start_inventory = True

    def __init__(self, env, obs, cfg, mp5_voxel_radius):
        self.env = env
        self.cfg = cfg
        self.extra = env.ray_plan["extra"]
        self.first = obs
        self.lfnav_obs = obs
        self.vr = int(mp5_voxel_radius)
        h, w = cfg.get("image_hw", [224, 364])
        n_h, n_w = patch_grid(int(h), int(w), int(cfg.get("patch", 14)))
        self.ignored = patch_ignore(int(h), int(w), n_h, n_w, cfg.get("camera_calib") or {})
        self.subrays = max(1, int(cfg.get("aligned_subrays", 1))) ** 2
        self.in_view = sum(not cell for row in self.ignored for cell in row) * self.subrays

    def oracle_view(self, obs):
        blocks, entities = {}, {}
        for ray in obs.get("lfnav_rays") or []:
            if "visible_hits" not in ray:
                continue  # per-label duplicates of a cell
            i, j = int(ray["row"]), int(ray["col"])
            if self.ignored[i][j]:
                continue
            for hit in ray["visible_hits"]:
                name, dist = hit.get("raw"), hit.get("distance")
                if not name or dist is None:
                    continue
                if hit.get("kind") == "entity":
                    entities[name] = min(entities.get(name, math.inf), float(dist))
                else:
                    seen = blocks.setdefault(name, [0, float(dist)])
                    seen[0] += 1
                    seen[1] = min(seen[1], float(dist))
        return {
            "entities": [{"name": n, "distance": round(d, 1)} for n, d in sorted(entities.items(), key=lambda kv: kv[1])],
            "blocks": [{"name": n, "rays": c, "distance": round(d, 1)}
                       for n, (c, d) in sorted(blocks.items(), key=lambda kv: -kv[1][0])],
            "rays_in_view": self.in_view,
            "rays_total": len(obs.get("lfnav_rays") or []),
        }

    def _mp5(self, obs):
        self.lfnav_obs = obs
        out = dict(obs)
        e0, e1 = self.extra
        rays = obs.get("rays")
        if isinstance(rays, dict):
            out["rays"] = {k: (v[e0:e1] if hasattr(v, "__len__") and len(v) >= e1 else v) for k, v in rays.items()}
        out["location_stats"] = _arrays(obs.get("location_stats"))
        vox = obs.get("voxels")
        if isinstance(vox, dict):
            cut = {}
            for k, v in vox.items():
                arr = np.asarray(v)
                r = (arr.shape[0] - 1) // 2 if arr.ndim == 3 else None
                cut[k] = arr[r - self.vr:r + self.vr + 1, r - self.vr:r + self.vr + 1, r - self.vr:r + self.vr + 1] \
                    if r is not None and r > self.vr else v
            out["voxels"] = cut
        out["oracle_view"] = self.oracle_view(obs)
        return out

    def reset(self, *args, **kwargs):
        return self._mp5(self.first)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return self._mp5(obs), reward, done, info

    def set_inventory(self, items):
        return self.env._env.set_inventory(items)

    def close(self):
        self.env.close()

    def __getattr__(self, name):
        return getattr(self.env, name)


# ---------------------------------------------------------------- per-step judge

class StepJudge:
    """Runs after every env step (EnvWrapper.step_hook): SR-a, path, time and weather."""

    def __init__(self, adapter, spec, cfg, mode, every=100):
        self.adapter, self.spec, self.cfg, self.mode, self.every = adapter, spec, cfg, mode, every
        self.met_steps, self.missing, self.timeline = [], {}, []
        self.first_met_step = None
        self.target_seen = False
        self.path = 0.0
        self.start = self.prev = None
        self.judge_s = 0.0
        self.n = 0

    def __call__(self, _obs, step):
        from env_wrapper import EpisodeStop

        t0 = time.perf_counter()
        self.n += 1
        obs = self.adapter.lfnav_obs
        scene = scene_state_from_obs(obs, self.cfg)
        verdict = judge_stop(self.spec, scene, None)
        if scene.object(self.spec.target).present >= 0.5:
            self.target_seen = True
        pos = position_of(obs, self.cfg)
        if pos is not None:
            if self.start is None:
                self.start = list(pos)
            if self.prev is not None:
                self.path += math.hypot(pos[0] - self.prev[0], pos[-1] - self.prev[-1])
            self.prev = list(pos)
        for m in verdict["missing"]:
            self.missing[m] = self.missing.get(m, 0) + 1
        if verdict["sr_a"]:
            self.met_steps.append(step)
            if self.first_met_step is None:
                self.first_met_step = step
        if step % self.every == 0:
            loc = obs.get("location_stats") or {}
            self.timeline.append({
                "step": step, "sun_brightness": loc.get("sun_brightness"), "is_raining": loc.get("is_raining"),
                "light_level": loc.get("light_level"), "biome_id": loc.get("biome_id"),
                "pos": [round(v, 1) for v in pos] if pos else None, "sr_a": verdict["sr_a"],
            })
        self.judge_s += time.perf_counter() - t0
        if self.mode == "gt" and verdict["sr_a"]:
            raise EpisodeStop(step, "sr_a")


# ---------------------------------------------------------------- one episode

def classify(outcome, stop_sr_a, first_met_step, stop_step, steps_limit):
    """A-E as in eval/creative16_breakdown.py, on every step instead of perceived frames."""
    if outcome == "death":
        return "E"
    if outcome == "error":
        return "X"
    if outcome == "self_reported" and stop_step is not None and stop_step <= steps_limit:
        return "A" if stop_sr_a else "B"
    met = first_met_step is not None and first_met_step <= steps_limit
    return "C" if met else "D"


def death_cause(run_dir):
    for log in sorted(Path(run_dir).glob("logs/mc_*.log")):
        for line in log.read_text(errors="replace").splitlines():
            m = MC_DEATH.search(line)
            if m and not any(s in m.group(1) for s in ("joined the game", "left the game", "lost connection")):
                return m.group(1).strip()
    return None


def save_rgb(obs, path):
    from PIL import Image
    rgb = np.asarray(obs.get("rgb"))
    if rgb.ndim == 3 and rgb.shape[0] == 3:
        rgb = rgb.transpose(1, 2, 0)
    Image.fromarray(rgb.astype(np.uint8)).save(path)


def start_state(adapter, spec, cfg, obs):
    """What the oracle reads on the start frame (Prompt 3, step 1)."""
    loc = obs.get("location_stats") or {}
    bid = loc.get("biome_id")
    view = adapter.oracle_view(obs)
    water = None
    vox = (obs.get("voxels") or {}).get("block_name")
    if vox is not None:
        arr = np.asarray(vox)
        r = (arr.shape[0] - 1) // 2
        idx = np.argwhere(np.vectorize(lambda s: "water" in str(s).lower())(arr))
        dists = [float(np.linalg.norm(i - r)) for i in idx]
        water = {"voxel_radius": r, "nearest": round(min(dists), 1) if dists else None,
                 "within_10": bool(dists and min(dists) <= 10)}
    scene = scene_state_from_obs(obs, cfg)
    verdict = judge_stop(spec, scene, aligned_target_distance(obs, cfg, spec.target))
    return {
        "biome_id": bid,
        "biome_lfnav": mapped_biome(bid, (cfg.get("obs_keys") or {}).get("biome_id_to_name")),
        "biome_vanilla_1_11": VANILLA_BIOMES.get(int(bid)) if bid is not None else None,
        "sun_brightness": loc.get("sun_brightness"),
        "time": None if loc.get("sun_brightness") is None else (
            "day" if loc["sun_brightness"] >= float(cfg["time_day_min"]) else "night"),
        "is_raining": loc.get("is_raining"),
        "light_level": loc.get("light_level"),
        "creatures_in_view": view["entities"],
        "blocks_in_view": [{"name": b["name"], "distance": b["distance"]} for b in view["blocks"]
                           if resolve_label(b["name"], cfg["labels"]["aliases"], cfg["labels"]["objects"])],
        "water": water,
        "sr_a": verdict["sr_a"],
        "missing": verdict["missing"],
    }


def run_one(task_id, seed, mode, mp5_config, out, difficulty, max_steps, voxel_radius=None):
    from lfnav.env.scene import make_scene_env
    from run_agent import run_episode, run_find_only

    spec = load_spec(task_id)
    ep_dir = Path(out) / task_id / str(seed)
    ep_dir.mkdir(parents=True, exist_ok=True)
    cfg = protocol_cfg(mp5_config, voxel_radius)
    mp5_config = json.loads(json.dumps(mp5_config))
    mp5_config["eval"]["max_steps"] = int(max_steps)
    t0 = time.time()
    record = {"task": task_id, "difficulty": difficulty, "seed": seed, "policy": f"mp5-{mode}",
              "find_mode": mode, "max_steps": int(max_steps), "protocol": "creative16-v3",
              "startup": {"warmup_action": list(mp5_config["env"]["warmup_action"]),
                          "lookaround_turns": int(mp5_config["env"].get("lookaround_turns") or 0)}}
    if mode == "llm":
        record["policy"] = f"mp5-{mp5_config['percipient']['answer_model']}-{mp5_config['percipient']['answer_method']}"
    for name, overrides in STARTUPS.items():
        if overrides and record["startup"] == overrides:
            record["policy"] += f"-{name}"
    env = None
    prev = os.getcwd()
    os.chdir(ep_dir)  # MineDojo writes ./logs/mc_*.log here
    try:
        env, obs, initial = make_scene_env(spec, difficulty, seed, cfg)
    finally:
        os.chdir(prev)
    try:
        record["initial_metrics"] = initial
        adapter = MP5SceneEnv(env, obs, cfg, mp5_config["env"]["voxel_radius"])
        save_rgb(obs, ep_dir / "start.png")
        # Read from make_scene_env's observation, i.e. BEFORE MP5's warmup action (a 90-degree left turn,
        # configs/*.yaml env.warmup_action) and the start-inventory no-ops, which run on the raw env
        # before EnvWrapper exists; the per-step judge starts after them.
        record["start_state"] = start_state(adapter, spec, cfg, obs)
        judge = StepJudge(adapter, spec, cfg, mode)
        if mode == "llm":
            task_file = mp5_task_file(spec, ep_dir / "task")
            result = run_episode(task_file, seed, mp5_config, ep_dir / "mp5", env=adapter, step_hook=judge)
        else:
            result = run_find_only(spec.target, seed, mp5_config, ep_dir / "mp5", adapter, mode,
                                   step_hook=judge, task_text=spec.description)
        record["mp5"] = {k: v for k, v in result.items() if k != "obs_snapshot"}
        if mode == "llm":  # frames the Percipient was asked about: the paper's failure rule checks these
            record["inspected_steps"] = inspected_steps_of(ep_dir / "mp5.events.jsonl")
        outcome = result.get("outcome")
        stop_obs = adapter.lfnav_obs
        stopped = outcome == "self_reported"
        steps = int(result.get("steps") or 0)
        scene = scene_state_from_obs(stop_obs, cfg)
        dist = aligned_target_distance(stop_obs, cfg, spec.target)
        verdict = judge_episode(spec, stopped, steps, scene, dist, judge.path, judge.start,
                                position_of(stop_obs, cfg), max_steps=int(max_steps),
                                radius=float((cfg.get("judge") or {}).get("radius", 3.0)),
                                initial_target_distance=initial.get("initial_target_distance"))
        record.update({k: verdict.get(k) for k in ("sr_a", "sr_b", "false_stop", "timeout", "path_length",
                                                    "spl", "missing", "reason", "distance_blocks")})
        record.update({
            "steps": steps,
            "outcome": outcome,
            "initial_target_distance": initial.get("initial_target_distance"),
            "difficulty_unmet": bool(initial.get("difficulty_unmet", False)),
            "target_never_seen": not judge.target_seen,
            "first_met_step": judge.first_met_step,
            "met_steps": judge.met_steps,
            "missing_steps": judge.missing,
            "timeline": judge.timeline,
            "judge_s": round(judge.judge_s, 1),
            "judged_steps": judge.n,
        })
        record["category"] = classify(outcome, bool(verdict.get("sr_a")) if stopped else False,
                                      judge.first_met_step, steps if stopped else None, int(max_steps))
        if outcome == "death":
            record["death_cause"] = death_cause(ep_dir)
        save_rgb(stop_obs, ep_dir / "end.png")
    except Exception as exc:
        record.update({"outcome": "error", "category": "X", "error": repr(exc), "traceback": traceback.format_exc()})
    finally:
        record["elapsed_s"] = round(time.time() - t0, 1)
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
    (Path(out) / task_id / f"{seed}.json").write_text(json.dumps(record, indent=2, default=_json))
    return record


def _json(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def main(argv=None):
    from config import load_config as load_mp5_config

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=("llm", "gt", "never"), required=True)
    ap.add_argument("--tasks", nargs="+", default=ALL_TASKS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[9, 19, 29, 39, 49])
    ap.add_argument("--difficulty", default="easy")
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--config", default=str(REPO / "configs" / "openrouter.yaml"), help="MP5 config")
    ap.add_argument("--answer-model", default=None, help="llm mode: mllm, gpt-vision or oracle")
    ap.add_argument("--answer-method", default=None, help="llm mode: active or caption")
    ap.add_argument("--voxel-radius", type=int, default=None,
                    help="observation only (probe): bigger voxel cube for the water check; MP5 still gets its own")
    ap.add_argument("--startup", choices=sorted(STARTUPS), default="stock",
                    help="start-up ablation (gt/never modes): stock MP5 turn, no turn, or a 4 x 90 degree look-around")
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th episode starting at i")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    mp5_config = load_mp5_config(args.config)
    if args.answer_model:
        mp5_config["percipient"]["answer_model"] = args.answer_model
    if args.answer_method:
        mp5_config["percipient"]["answer_method"] = args.answer_method
    if STARTUPS[args.startup]:
        if args.mode == "llm":
            ap.error("--startup is implemented for --mode gt/never only")
        mp5_config["env"].update(STARTUPS[args.startup])
    i, n = (int(v) for v in args.shard.split("/"))
    jobs = [(t, s) for s in args.seeds for t in args.tasks][i::n]
    out = Path(args.out)
    for task_id, seed in jobs:
        if args.skip_done and (out / task_id / f"{seed}.json").exists():
            continue
        rec = run_one(task_id, seed, args.mode, mp5_config, out, args.difficulty, args.max_steps, args.voxel_radius)
        print(f"{task_id} seed {seed}: {rec.get('category')} {rec.get('outcome')} steps={rec.get('steps')} "
              f"first_met={rec.get('first_met_step')} {rec.get('elapsed_s')}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
