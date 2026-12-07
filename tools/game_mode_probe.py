#!/usr/bin/env python3
"""Check a MineDojo game-mode setting against MP5's movement before using it in Table 3 runs.

Run inside the MineDojo container (no MineLLM, no API key):
    source /scratch/wz2999/mp5_env.sh; export MP5=$HOME/MP5_plus PYTHONPATH=$HOME/MP5_plus
    xvfb-run -a python tools/game_mode_probe.py CONFIG_JSON --seed 10001 \
        --cmd "/gamemode creative" [--cmd ...] [--night-steps 600] --out probe.json

CONFIG_JSON is an episode config from tools/episode_config.py. After reset (and the
config's start_time) the --cmd commands are run through run_agent.apply_setup_commands
(the same path as config.env.setup_commands in real episodes). Then on the spot:
  1. hold_jump      jump+forward held 20 steps, as move_one_block(jumpornot=1) does
  2. jump_sleep     1 jump+forward step, then sleep() (5 no-ops), x6: the agent's usual rhythm
  3. jump_tap       jump+forward / no-op alternating x10 (worst case: a double tap)
  4. move_one_block structured_actions.move_one_block(env, d, 0, 1) for d in 0, 2, 1, 3, x2
After each, 40 no-ops: "flying" means the block under the feet is air and the player did not
fall. Then two checks that the mode really applied: fall_test (/tp 12 blocks up and land;
survival takes fall damage, creative does not) and zombie_test (/summon zombie 3 blocks
away; survival is attacked, peaceful removes it, creative is ignored by it). Then
--night-steps no-op steps record health and hostile entities seen by lidar.
Finally the env is closed and the user's java processes are listed for 70 s, to see what
the batch script's reaper waits for. Writes a JSON report and prints a summary.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "MP5_agent/agent"))

NOOP = [0, 0, 0, 12, 12, 0, 0, 0]
HOSTILE = {"zombie", "skeleton", "spider", "creeper", "witch", "enderman", "cave_spider",
           "slime", "zombie_villager", "husk", "stray"}


def pos(o):
    return [round(float(v), 2) for v in o["location_stats"]["pos"]]


def below_is_air(o):
    v = o["voxels"]["block_name"]
    r = v.shape[0] // 2
    return str(v[r, r - 1, r]) == "air"


def settle(env, o, n=40):
    ys = []
    for _ in range(n):
        o, _, done, _ = env.step(NOOP)
        ys.append(float(o["location_stats"]["pos"][1]))
    flying = below_is_air(o) and (max(ys) - min(ys)) < 0.05
    return o, {"y_after": round(ys[-1], 2), "y_range_settle": round(max(ys) - min(ys), 2),
               "below_air": bool(below_is_air(o)), "flying": bool(flying)}


def run_seq(env, o, name, fn):
    p0 = pos(o)
    ymax = p0[1]
    for a in fn():
        o, _, _, _ = env.step(a)
        ymax = max(ymax, float(o["location_stats"]["pos"][1]))
    o, s = settle(env, o)
    s.update(name=name, start=p0, end=pos(o), y_max_during=round(ymax, 2))
    return o, s


def java_procs():
    out = subprocess.run(["ps", "-u", str(os.getuid()), "-o", "pid=,etimes=,args="],
                         capture_output=True, text=True).stdout
    return [("GradleDaemon " if "GradleDaemon" in l else "") + l.strip()[:120]
            for l in out.splitlines() if "java" in l and "ps -u" not in l]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--seed", type=int, default=10001)
    ap.add_argument("--cmd", action="append", default=[])
    ap.add_argument("--night-steps", type=int, default=600)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from config import load_config
    from run_agent import make_minedojo_env, apply_start_time, apply_setup_commands
    import structured_actions as sa
    from runtime import runtime
    runtime.save_frames = False

    cfg = load_config(a.config)
    rep = {"config": a.config, "seed": a.seed, "cmds": a.cmd, "env": {k: cfg["env"].get(k) for k in
           ("specified_biome", "start_at_night", "start_time", "allow_time_passage")}}
    env = make_minedojo_env(cfg, a.seed)
    env.reset()
    apply_start_time(env, cfg)
    cfg["env"]["setup_commands"] = a.cmd
    apply_setup_commands(env, cfg)
    o, _, _, _ = env.step(list(cfg["env"]["warmup_action"]))
    o = sa.sleep(env, 4)
    rep["obs_keys"] = sorted(o.keys())
    rep["life_stats_keys"] = sorted(o.get("life_stats", {}).keys())
    rep["damage_keys"] = sorted(o["damage_source"].keys()) if "damage_source" in o else None
    rep["start"] = {"pos": pos(o), "life": float(o["life_stats"]["life"][0]) if "life_stats" in o else None}

    seqs = [
        ("hold_jump", lambda: [[1, 0, 1, 12, 12, 0, 0, 0]] * 20),
        ("jump_sleep", lambda: ([[1, 0, 1, 12, 12, 0, 0, 0]] + [NOOP] * 5) * 6),
        ("jump_tap", lambda: [[1, 0, 1, 12, 12, 0, 0, 0], NOOP] * 10),
    ]
    rep["sequences"] = []
    for name, fn in seqs:
        o, s = run_seq(env, o, name, fn)
        rep["sequences"].append(s)
    p0 = pos(o)
    for _ in range(2):
        for d in (0, 2, 1, 3):
            sa.move_one_block(env, d, 0, 1)
    o, s = settle(env, sa.sleep(env))
    s.update(name="move_one_block", start=p0, end=pos(o))
    rep["sequences"].append(s)

    def life(o):
        return float(o["life_stats"]["life"][0])

    def zombies(o):
        return sum(str(n) == "zombie" for n in o["rays"]["entity_name"].ravel())

    l0 = life(o)
    o, _, _, _ = env.execute_cmd("/tp ~ ~12 ~")
    lmin = l0
    for _ in range(80):
        o, _, _, _ = env.step(NOOP)
        lmin = min(lmin, life(o))
    rep["fall_test"] = {"life_before": l0, "life_min_after_fall": lmin, "y_end": pos(o)[1]}
    o, _, _, _ = env.execute_cmd("/summon zombie ~3 ~ ~")
    l0, lmin, seen = life(o), life(o), 0
    for t in range(100):
        act = [0, 0, 0, 12, 12, 0, 0, 0]
        if t % 20 == 0:
            act[4] = 18  # turn so the lidar sweeps around
        o, _, _, _ = env.step(act)
        lmin = min(lmin, life(o))
        seen = max(seen, zombies(o))
    rep["zombie_test"] = {"life_before": l0, "life_min": lmin, "max_zombie_rays": seen}
    o, _, _, _ = env.execute_cmd("/kill @e[type=zombie]")

    lives, hostile, dmg = [], {}, []
    for t in range(a.night_steps):
        o, _, done, _ = env.step(NOOP)
        lives.append(float(o["life_stats"]["life"][0]))
        names = [str(n) for n in o["rays"]["entity_name"].ravel()] if "rays" in o else []
        for n in names:
            if n in HOSTILE:
                hostile[n] = hostile.get(n, 0) + 1
        if "damage_source" in o and float(o["damage_source"].get("damage_amount", [0])[0]) > 0:
            dmg.append({"step": t, **{k: (v.tolist() if hasattr(v, "tolist") else v)
                                      for k, v in o["damage_source"].items()}})
        if done:
            break
    rep["idle"] = {"steps": len(lives), "life_min": min(lives) if lives else None,
                   "life_end": lives[-1] if lives else None, "hostile_ray_hits": hostile,
                   "damage_events": dmg[:20], "sun_brightness": float(o["location_stats"]["sun_brightness"][0])}
    env.close()
    t0 = time.time()
    rep["java_after_close"] = []
    for _ in range(8):
        rep["java_after_close"].append({"t": round(time.time() - t0), "procs": java_procs()})
        time.sleep(10)
    Path(a.out).write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: rep[k] for k in ("cmds", "start", "damage_keys")}, default=str))
    for s in rep["sequences"]:
        print(f"{s['name']:15s} flying={s['flying']} start={s['start']} end={s['end']} "
              f"y_max={s.get('y_max_during')} below_air={s['below_air']}")
    print("fall_test:", rep["fall_test"], "zombie_test:", rep["zombie_test"])
    print("idle:", json.dumps(rep["idle"], default=str)[:600])
    print("java after close:", [(x["t"], len(x["procs"])) for x in rep["java_after_close"]])


if __name__ == "__main__":
    main()
