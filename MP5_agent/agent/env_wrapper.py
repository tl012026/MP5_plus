"""Count env.step calls and abort on timeout or death. Does not change the action."""

from __future__ import annotations

from collections import deque

import numpy as np


class EpisodeTimeout(Exception):
    def __init__(self, steps):
        super().__init__(f"episode exceeded max_steps at step {steps}")
        self.steps = steps


class EpisodeDeath(Exception):
    def __init__(self, steps, life, damage=None):
        super().__init__(f"agent died at step {steps} (life={life})")
        self.steps = steps
        self.life = life
        self.damage = damage or []      # last damage records before death (see EnvWrapper)


def _as_float(value):
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return None
        return float(np.asarray(value).reshape(-1)[0])
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def read_life(obs):
    """
    MineDojo privileged observation `life_stats` (see MineDojo Observation Space docs /
    minedojo/sim/wrappers/ar_nn/nn_observation.py): `life` is health in [0, 20].
    Death is life <= 0. Some builds also expose `is_alive` (bool).
    """
    if obs is None or not isinstance(obs, dict):
        return None
    stats = obs.get("life_stats")
    if stats is None:
        return None
    if isinstance(stats, dict):
        if "is_alive" in stats:
            alive = stats["is_alive"]
            if isinstance(alive, np.ndarray):
                alive = bool(np.asarray(alive).reshape(-1)[0])
            if alive is False:
                return 0.0
        return _as_float(stats.get("life"))
    return None


def is_dead(obs):
    life = read_life(obs)
    return life is not None and life <= 0.0


HOSTILE = {"zombie", "skeleton", "spider", "cave_spider", "creeper", "witch", "enderman", "slime",
           "zombie_villager", "husk", "stray", "silverfish", "zombie_pigman", "blaze", "ghast"}


def _plain(v):
    if isinstance(v, np.ndarray):
        v = v.tolist()
        return v[0] if isinstance(v, list) and len(v) == 1 else v
    if isinstance(v, (np.generic,)):
        return v.item()
    return v


def damage_record(obs, step, life_before, life_after, recent_y=()):
    """Evidence about one hit. MineDojo's damage_source observation is all zeros in this build
    (checked 2026-12-07 with fall and zombie damage), so it is kept only if non-zero; the cause
    has to be read from the rest: fall_m (drop from the highest y of the last 60 steps),
    hostile mobs the lidar rays see (only within its +-60 degree cone, 10 m), oxygen and the
    blocks at head and feet (suffocation, drowning, lava), light level, food."""
    rec = {"step": step, "life_before": round(life_before, 2), "life_after": round(life_after, 2)}
    ds = obs.get("damage_source")
    if isinstance(ds, dict):
        vals = {k: _plain(v) for k, v in ds.items()}
        if any(v not in (0, 0.0, False, None) for v in vals.values()):
            rec["damage_source"] = vals
    loc = obs.get("location_stats")
    if isinstance(loc, dict):
        for k in ("pos", "light_level", "sky_light_level", "sun_brightness", "can_see_sky"):
            if k in loc:
                rec[k] = _plain(loc[k])
        if recent_y and "pos" in loc:
            rec["fall_m"] = round(max(recent_y) - float(np.asarray(loc["pos"]).reshape(-1)[1]), 2)
    ls = obs.get("life_stats")
    if isinstance(ls, dict):
        for k in ("food", "oxygen", "armor"):
            if k in ls:
                rec[k] = _plain(ls[k])
    rays = obs.get("rays")
    if isinstance(rays, dict) and "entity_name" in rays:
        names = [str(x) for x in np.asarray(rays["entity_name"]).reshape(-1)]
        dist = np.asarray(rays.get("entity_distance", np.full(len(names), np.nan)), dtype=float).reshape(-1)
        seen = {}
        for n, d in zip(names, dist):
            if n in HOSTILE:
                seen[n] = round(float(min(seen.get(n, np.inf), d)), 1)
        rec["hostile_in_view"] = seen
    vox = obs.get("voxels")
    if isinstance(vox, dict) and "block_name" in vox:
        v = np.asarray(vox["block_name"])
        r = v.shape[0] // 2
        rec["head_block"] = str(v[r, r + 1, r]) if v.ndim == 3 and v.shape[1] > r + 1 else None
        rec["feet_block"] = str(v[r, r, r]) if v.ndim == 3 else None
    return rec


class EnvWrapper:
    def __init__(self, env, max_steps, logger=None):
        self._env = env
        self.max_steps = int(max_steps)
        self.steps = 0
        self.logger = logger
        self.last_obs = None
        self.last_life = None
        self.damage = []                # every hit this episode (bounded below)
        self.recent_y = deque(maxlen=60)

    def step(self, action):
        result = self._env.step(action)
        self.steps += 1
        obs = result[0] if isinstance(result, (tuple, list)) else result
        self.last_obs = obs
        life = read_life(obs) if isinstance(obs, dict) else None
        if life is not None and self.last_life is not None and life < self.last_life - 1e-6:
            rec = damage_record(obs, self.steps, self.last_life, life, self.recent_y)
            if len(self.damage) < 500:
                self.damage.append(rec)
            if self.logger is not None:
                try:
                    self.logger.emit("damage", **rec)
                except Exception:
                    pass
        if life is not None:
            self.last_life = life
        try:
            self.recent_y.append(float(np.asarray(obs["location_stats"]["pos"]).reshape(-1)[1]))
        except Exception:
            pass
        if self.steps > self.max_steps:
            raise EpisodeTimeout(self.steps)
        if is_dead(obs):
            raise EpisodeDeath(self.steps, life, self.damage[-5:])
        return result

    def reset(self, *args, **kwargs):
        obs = self._env.reset(*args, **kwargs)
        self.last_obs = obs
        self.last_life = read_life(obs) if isinstance(obs, dict) else None
        return obs

    def __getattr__(self, name):
        return getattr(self._env, name)
