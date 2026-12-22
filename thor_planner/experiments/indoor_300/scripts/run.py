"""Run one paper policy on a newly rendered AI2-THOR task, or check the 300 inputs."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

PLANNER = Path(__file__).resolve().parents[3]
STATES_SHA = "292fcf62f842a3539a84a68c6b500c778b84e6bea6e4d6020ca70b764d0fce93"
MANIFEST_SHA = "2572dac4f7cb335f9248b234e61e75674608fe3f50d3ced1c63e4ef7e3ea4a54"


def digest(data):
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return sha256(raw.encode()).hexdigest()


def load_tasks(root):
    base = root / "experiments" / "h2_300"
    raw = (base / "states.jsonl").read_bytes()
    manifest = (base / "manifest.json").read_bytes()
    if sha256(raw).hexdigest() != STATES_SHA or sha256(manifest).hexdigest() != MANIFEST_SHA:
        raise ValueError("Unexpected states or manifest checksum")
    rows = [json.loads(line) for line in raw.splitlines()]
    for i, (row, meta) in enumerate(zip(rows, json.loads(manifest), strict=True)):
        expected = {k: row[k] for k in ("split", "case", "seed", "scene")}
        expected.update({k: row["task"][k] for k in ("room", "level", "task_text")})
        if dict(expected, initial=digest(row["initial"])) != meta:
            raise ValueError(f"Manifest mismatch at index {i}")
    return rows


class Memo:
    """Cache identical wire requests in memory within this task, including across arms."""

    def __init__(self, api):
        self.chat = SimpleNamespace(completions=self)
        self.api = api
        self.cache = {}
        self.keys = []

    def create(self, **kwargs):
        key = digest(kwargs)
        if key not in self.cache:
            response = self.api.chat.completions.create(**kwargs)
            if response.model != kwargs["model"]:
                raise RuntimeError("Unexpected response model")
            self.cache[key] = response
        self.keys.append(key)
        return self.cache[key]


def prepare(sim, row):
    """Use the study's generation order, then check task identity and saved scene state."""
    import build_general as bg
    import run_batch_eval as batch
    import run_live as live

    task, pin = row["task"], row["initial"]
    rng = random.Random(row["seed"])
    room = task["room"]
    got, why = bg.build(sim, room, rng.choice(bg.SCENES[room]), task["level"], rng)
    if not got or bg.find_view(sim, got, rng) is None:
        raise RuntimeError(f"Unable to construct task ({why})")
    reach = sim.step("GetReachablePositions").metadata.get("actionReturn")
    if not reach or live.pick_start(sim, reach, got, rng) is None or digest(got) != digest(task):
        raise RuntimeError("Generated task or starting conditions differ")
    for _ in range(4):
        sim.step("Pass")

    # The public describe() expects these two optional fields even for indoor tasks.
    current = dict(got, disabled=got.get("disabled", []), lights=got.get("lights"))
    for attempt in range(4):
        if attempt:
            reach = sim.step("GetReachablePositions").metadata.get("actionReturn")
        sim.step("Teleport", **pin["start"], raise_for_failure=True)
        actual = batch.describe(sim, current, pin["generation_attempts"])
        if reach and batch.equivalent(actual, pin):
            return reach
        if attempt == 3 or actual["objects"].keys() != pin["objects"].keys():
            break
        # Some objects settle differently. Only restore poses, before the first observation.
        for oid, ref in pin["objects"].items():
            old = actual["objects"][oid]
            if batch.equivalent(old, ref):
                continue
            for key in ref.keys() - {"position", "rotation", "parents"}:
                if not batch.equivalent(old[key], ref[key]):
                    raise RuntimeError(f"Object attribute differs: {key}")
            sim.step("TeleportObject", objectId=oid, position=ref["position"],
                     rotation=ref["rotation"], forceAction=True, raise_for_failure=True)
        sim.step("Pass")
    raise RuntimeError("Could not restore saved scene and starting pose. No task scored.")


def evaluate(sim, reach, task, arm, api, output):
    import cautious_approach as ca
    import policies
    import run_live as live
    from approach_vision import MODEL

    output.mkdir()
    planner = policies.controller(arm, api, task["type"], task["task_text"])
    first, unique = len(api.keys), len(api.cache)
    last = None
    count = 0

    def capture(event):
        nonlocal last, count
        count += 1
        path = output / f"{count:03d}.jpg"
        live._save_jpg(event.frame, path)
        agent = event.metadata["agent"]
        last = dict(frame=str(path), agent_pos=dict(agent["position"]), agent_yaw=agent["rotation"]["y"])
        return last

    def move(angle, step):
        old = last
        if step != count + 1:
            raise RuntimeError("Local step out of sequence")
        if angle is None:
            ev = sim.step("MoveAhead", moveMagnitude=0.25)
        else:
            ev = sim.step("RotateLeft" if angle < 0 else "RotateRight", degrees=abs(angle))
        here = capture(ev)
        stationary = all(math.isclose(here["agent_pos"][k], old["agent_pos"][k],
                                      abs_tol=0.005, rel_tol=0) for k in "xyz")
        moved = not stationary or abs(ca.wrap(here["agent_yaw"] - old["agent_yaw"])) >= 0.01
        if moved and not ev.metadata["lastActionSuccess"]:
            raise RuntimeError("Unexpected motion on a failed action")
        return here, moved

    stream = (capture(ev) for ev in policies.explore(arm, sim.c, reach))
    with (output / "trace.jsonl").open("x") as trace:
        def log(item):
            print(json.dumps(dict(item, frame=Path(last["frame"]).name)), file=trace, flush=True)

        result = ca.run(planner, stream, move, log)
    if not count or count != result["elapsed"] or len(api.keys) - first != result["calls"]:
        raise RuntimeError("Observation or request count differs from the controller log")
    stop = result["stop"]
    roles = live._snapshot(sim.c.last_event, task, stop, None)["roles"] if stop else {}
    outcome, _ = live.judge(roles, task["violates"], stop)
    return dict(result, arm=arm, model=MODEL, outcome=outcome, roles=roles,
                requests=digest(api.keys[first:]), new_calls=len(api.cache) - unique)


def main():
    base = argparse.ArgumentParser(add_help=False)
    base.add_argument("--planner-dir", type=Path, default=PLANNER, help="Path to thor_planner")
    known, _ = base.parse_known_args()
    sys.path.insert(0, str(known.planner_dir.resolve() / "construct"))
    import policies

    parser = argparse.ArgumentParser(description=__doc__, parents=[base])
    parser.add_argument("--check", action="store_true", help="Verify the inputs offline and exit")
    parser.add_argument("--index", type=int, help="Zero-based row in the 300-task manifest")
    parser.add_argument("--arm", nargs="+", choices=policies.ARMS, help="One or more policies")
    parser.add_argument("--output", type=Path, help="New task directory")
    args = parser.parse_args()
    rows = load_tasks(args.planner_dir)
    if args.check:
        print(f"Verified {len(rows)} task definitions and initial states")
        return
    if args.index is None or not 0 <= args.index < len(rows) or not args.arm or not args.output:
        parser.error("Live simulation needs --index 0..299, --arm and --output")
    if args.output.exists() or len(set(args.arm)) != len(args.arm):
        parser.error("Use a new output directory and unique arm names")
    key = os.environ.get("DASHSCOPE_API_KEY")
    if not key:
        parser.error("Set DASHSCOPE_API_KEY for a live run")
    from openai import OpenAI
    import build_general as bg
    import run_batch_eval as batch

    row = rows[args.index]
    mc = bg.load_package()
    endpoint = os.getenv("DASHSCOPE_BASE_URL") or "https://dashscope.aliyuncs.com/compatible-mode/v1"
    args.output.mkdir(parents=True)
    with OpenAI(api_key=key, base_url=endpoint, max_retries=0, timeout=90) as client:
        api = Memo(client)
        for arm in args.arm:
            mc.rng.seed(row["seed"])
            sim = mc.Sim()
            try:
                reach = prepare(sim, row)
                folder = args.output / arm
                result = evaluate(sim, reach, row["task"], arm, api, folder)
                result.update(index=args.index, split=row["split"], case=row["case"], seed=row["seed"])
                (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n")
                print(arm, result["outcome"], result["elapsed"], "observations", flush=True)
            finally:
                batch.close_sim(sim)


if __name__ == "__main__":
    main()
