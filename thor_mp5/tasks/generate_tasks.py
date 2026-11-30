"""Sample v3 search episodes from a scene's native object metadata.

Nothing is moved, spawned, or removed. A pair is one positive episode and one
negative episode about the same target. The negative episode makes exactly one
condition false.

    python generate_tasks.py --pairs-per-level 10 --seed 0 --out tasks_v3.jsonl
    python generate_tasks.py --dry-run 4 --seed 0
"""

import argparse
import json
import random
import sys
from itertools import combinations, product
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from load_task import (  # noqa: E402
    DIM_ORDER,
    FAR_M,
    NEAR_M,
    RoleError,
    assess,
    find_by_id,
    horizontal_distance,
    make_controller,
    on_surfaces_for,
    parent_types,
    pose_record,
    project_target,
    reachable_positions,
    ref_distances,
    shut_in_closed,
    spatial_ambiguous,
    teleport,
)

ROOM_ORDER = ("kitchen", "bedroom", "living", "bathroom")
REDISTRIBUTE_ORDER = ("kitchen", "living", "bedroom", "bathroom")
OBJECT_DIMS = ("state", "support", "spatial")
STATE_WORD = {
    "isOpen": "open",
    "isDirty": "dirty",
    "isToggled": "turned on",
}


def load_named_vocab(path):
    with open(path) as handle:
        vocab = yaml.safe_load(handle)
    missing = [name for name, room in vocab["rooms"].items() if "scene_ids" not in room]
    if missing:
        raise SystemExit(f"vocab rooms missing scene_ids: {missing}")
    return vocab


def default_fixture():
    return Path(__file__).resolve().parent / "tests" / "fixtures" / "metadata_fixture.json"


def load_metadata(path):
    with open(path) as handle:
        return json.load(handle)


def room_quotas(pairs_per_level, vocab):
    base = vocab["level_room_counts"]
    total = sum(int(base[room]) for room in ROOM_ORDER)
    if pairs_per_level == total:
        return {room: int(base[room]) for room in ROOM_ORDER}
    raw = {room: pairs_per_level * int(base[room]) / total for room in ROOM_ORDER}
    floors = {room: int(raw[room]) for room in ROOM_ORDER}
    left = pairs_per_level - sum(floors.values())
    ranked = sorted(ROOM_ORDER, key=lambda room: (raw[room] - floors[room], int(base[room])), reverse=True)
    for room in ranked[:left]:
        floors[room] += 1
    return floors


def level_can_fill(level, dims):
    dims = set(dims)
    level = int(level)
    if level == 1:
        return bool(dims & {"state", "support"})
    if level == 2:
        return len(dims & set(OBJECT_DIMS)) >= 2
    if level == 3:
        return {"state", "support", "spatial"} <= dims
    if level == 4:
        return {"state", "support", "spatial", "context"} <= dims
    raise RuntimeError(f"unknown level {level}")


def phrase(name):
    parts = []
    chunk = ""
    for char in str(name):
        if char.isupper() and chunk:
            parts.append(chunk)
            chunk = char
        else:
            chunk += char
    if chunk:
        parts.append(chunk)
    return " ".join(part.lower() for part in parts)


def article(text):
    return "an" if str(text)[:1].lower() in "aeiou" else "a"


def excluded_ref_types(vocab, target_type):
    banned = {target_type}
    banned.update(vocab.get("containers") or [])
    banned.update(vocab.get("closed_containers") or [])
    for room in vocab["rooms"].values():
        banned.update(room.get("open_surfaces") or [])
    return banned


def condition_phrase(cond):
    dim = cond["dim"]
    if dim == "state":
        return f"that is {STATE_WORD[cond['field']]}"
    if dim == "support":
        where = "on" if cond["rel"] == "on" else "in"
        return f"{where} the {phrase(cond['receptacle'])}"
    if dim == "spatial":
        return f"next to the {phrase(cond['ref_type'])}"
    if dim == "context":
        return ", with the lights off"
    raise RuntimeError(f"unknown dim {dim}")


def fixed_question(target_type, cond):
    name = phrase(target_type)
    dim = cond["dim"]
    if dim == "state":
        return f"Is the {name} {STATE_WORD[cond['field']]}?"
    if dim == "support":
        rel = "on" if cond["rel"] == "on" else "in"
        surface = phrase(cond["receptacle"])
        return f"Is the {name} {rel} {article(surface)} {surface}?"
    if dim == "spatial":
        ref = phrase(cond["ref_type"])
        return f"Is the {name} next to {article(ref)} {ref}?"
    if dim == "context":
        return "Are the lights in the room off?"
    raise RuntimeError(f"unknown dim {dim}")


def render_instruction(target_type, conditions):
    by_dim = {cond["dim"]: cond for cond in conditions}
    sentence = f"Find the {phrase(target_type)}"
    for dim in ("state", "support", "spatial"):
        if dim in by_dim:
            sentence += " " + condition_phrase(by_dim[dim])
    if "context" in by_dim:
        sentence += ", with the lights off"
    return sentence + "."


def render_questions(target_type, conditions):
    ordered = sorted(conditions, key=lambda cond: DIM_ORDER.index(cond["dim"]))
    return [fixed_question(target_type, cond) for cond in ordered]


def _state_spec(vocab, target_type):
    return (vocab.get("states") or {}).get(target_type)


def _can_set(obj, spec, want):
    have = bool(obj.get(spec["property"]))
    if have == want:
        return True
    action = spec["true_action"] if want else spec["false_action"]
    return bool(action)


def _state_actions(obj, spec, want):
    have = bool(obj.get(spec["property"]))
    if have == want:
        return []
    action = spec["true_action"] if want else spec["false_action"]
    if not action:
        return None
    return [{"objectName": obj.get("name"), "action": action}]


def _support_options(obj, objects, room, vocab):
    kinds = set(parent_types(obj, objects))
    options = []
    for kind in on_surfaces_for(room, vocab):
        if kind in kinds:
            options.append({"dim": "support", "rel": "on", "receptacle": kind})
    for kind in vocab.get("containers") or []:
        if kind in kinds:
            options.append({"dim": "support", "rel": "in", "receptacle": kind})
    return options


def _spatial_near(obj, objects, vocab):
    banned = excluded_ref_types(vocab, obj.get("objectType"))
    present = {}
    for other in objects:
        present.setdefault(other.get("objectType"), []).append(other)
    options = []
    for ref_type in sorted(present):
        if ref_type in banned:
            continue
        dists = ref_distances(obj, objects, ref_type)
        if not dists or any(spatial_ambiguous(dist) for dist in dists):
            continue
        if min(dists) <= NEAR_M:
            options.append({
                "dim": "spatial",
                "rel": "next_to",
                "ref_type": ref_type,
                "max_dist": NEAR_M,
            })
    return options


def _context_option(objects):
    if any(obj.get("objectType") == "LightSwitch" for obj in objects):
        return [{"dim": "context", "field": "lights", "value": "off"}]
    return []


def catalog(obj, objects, room, vocab):
    options = {"state": [], "support": [], "spatial": [], "context": []}
    spec = _state_spec(vocab, obj.get("objectType"))
    if spec and _can_set(obj, spec, True) and _can_set(obj, spec, False):
        options["state"].append({
            "dim": "state",
            "type": obj.get("objectType"),
            "field": spec["property"],
            "value": True,
        })
    options["support"] = _support_options(obj, objects, room, vocab)
    options["spatial"] = _spatial_near(obj, objects, vocab)
    options["context"] = _context_option(objects)
    return options


def dim_plans(level, options):
    dims = {dim for dim, choices in options.items() if choices}
    level = int(level)
    if level == 1:
        return [[dim] for dim in ("state", "support") if dim in dims]
    if level == 2:
        pool = [dim for dim in OBJECT_DIMS if dim in dims]
        return [list(combo) for combo in combinations(pool, 2)]
    if level == 3 and {"state", "support", "spatial"} <= dims:
        return [["state", "support", "spatial"]]
    if level == 4 and {"state", "support", "spatial", "context"} <= dims:
        return [["state", "support", "spatial", "context"]]
    return []


def _sort_conditions(conditions):
    return sorted(conditions, key=lambda cond: DIM_ORDER.index(cond["dim"]))


def _neg_replacements(cond, obj, objects, room, vocab):
    dim = cond["dim"]
    if dim in ("state", "context"):
        return [dict(cond)]
    if dim == "support":
        present = {item.get("objectType") for item in objects}
        parents = set(parent_types(obj, objects))
        alts = []
        for kind in on_surfaces_for(room, vocab):
            if kind in present and kind not in parents:
                alts.append({"dim": "support", "rel": "on", "receptacle": kind})
        for kind in vocab.get("containers") or []:
            if kind in present and kind not in parents:
                alts.append({"dim": "support", "rel": "in", "receptacle": kind})
        alts.sort(key=lambda item: item["receptacle"])
        return alts
    if dim == "spatial":
        banned = excluded_ref_types(vocab, obj.get("objectType"))
        present = sorted({item.get("objectType") for item in objects})
        alts = []
        for ref_type in present:
            if ref_type in banned:
                continue
            dists = ref_distances(obj, objects, ref_type)
            if dists and all(dist >= FAR_M for dist in dists):
                alts.append({
                    "dim": "spatial",
                    "rel": "next_to",
                    "ref_type": ref_type,
                    "max_dist": NEAR_M,
                })
        return alts
    return []


def _candidates(meta, room, vocab):
    closed = list(vocab.get("closed_containers") or [])
    targets = set(vocab["rooms"][room]["targets"])
    found = []
    for obj in meta["objects"]:
        if obj.get("objectType") not in targets:
            continue
        if shut_in_closed(obj, meta["objects"], closed):
            continue
        found.append(obj)
    return found


def _spot_visible(spot, object_id):
    return object_id in set(spot.get("visible") or [])


def _ref_visible(spot, target, objects, spatial):
    """A near reference must be visible. A far reference (the negative) must be visible too."""
    max_dist = float(spatial.get("max_dist", NEAR_M))
    refs = [ref for ref in objects if ref.get("objectType") == spatial["ref_type"]]
    near = [
        ref for ref in refs
        if horizontal_distance(ref["position"], target["position"]) <= max_dist
    ]
    wanted = near or refs
    return any(_spot_visible(spot, ref["objectId"]) for ref in wanted)


def _candidate_spot(meta, target, objects, conditions, vocab):
    spatial = next((cond for cond in conditions if cond["dim"] == "spatial"), None)
    limit = float(vocab.get("visibility_m", 1.0))
    for spot in meta.get("reachable") or []:
        if horizontal_distance(spot["position"], target["position"]) > limit:
            continue
        if not _spot_visible(spot, target["objectId"]):
            continue
        if spatial is None or _ref_visible(spot, target, objects, spatial):
            return spot
    return None


def _start_spot(meta, target, vocab):
    limit = float(vocab.get("start_distance_m", 2.0))
    for spot in meta.get("reachable") or []:
        if horizontal_distance(spot["position"], target["position"]) < limit:
            continue
        if _spot_visible(spot, target["objectId"]):
            continue
        return spot
    return None


def _start_pose(meta, target, objects, pos_conditions, neg_conditions, vocab):
    if "reachable" not in meta:
        return {"deferred": True}
    if _candidate_spot(meta, target, objects, pos_conditions, vocab) is None:
        return None
    if _candidate_spot(meta, target, objects, neg_conditions, vocab) is None:
        return None
    spot = _start_spot(meta, target, vocab)
    if spot is None:
        return None
    return pose_record(spot["position"])


def _episode(polarity, conditions, obj, objects, level, scene, room, vocab, lights_off, violated, start, seed):
    spec = _state_spec(vocab, obj.get("objectType"))
    state_cond = next((cond for cond in conditions if cond["dim"] == "state"), None)
    actions = []
    if state_cond and spec:
        want = False if violated is not None and conditions[violated]["dim"] == "state" and polarity == "neg" else True
        if polarity == "pos":
            want = True
        actions = _state_actions(obj, spec, want)
        if actions is None:
            return None
    episode = {
        "schema": "v3",
        "polarity": polarity,
        "level": int(level),
        "scene": scene,
        "room": room,
        "target_type": obj.get("objectType"),
        "target_id": obj.get("objectId"),
        "conditions": conditions,
        "instruction": render_instruction(obj.get("objectType"), conditions),
        "fixed_questions": render_questions(obj.get("objectType"), conditions),
        "setup": {"state_actions": actions, "lights_off": bool(lights_off)},
        "start_pose": start,
        "max_steps": int(vocab.get("max_steps", 250)),
        "seed": int(seed),
    }
    if polarity == "neg":
        episode["violated"] = violated
    projected = project_target(objects, episode)
    try:
        episode["others"] = assess(projected, episode, vocab)
    except RoleError:
        return None
    if start is None:
        return None
    return episode


def iter_pairs(level, obj, meta, scene, room, vocab, seed):
    objects = meta["objects"]
    options = catalog(obj, objects, room, vocab)
    for plan in dim_plans(level, options):
        ordered = sorted(plan, key=DIM_ORDER.index)
        pools = [options[dim] for dim in ordered]
        for combo in product(*pools):
            conditions = _sort_conditions(list(combo))
            for index, cond in enumerate(conditions):
                for replacement in _neg_replacements(cond, obj, objects, room, vocab):
                    neg_conditions = list(conditions)
                    neg_conditions[index] = replacement
                    violated = index
                    pos_lights = any(item["dim"] == "context" for item in conditions)
                    neg_lights = pos_lights and conditions[index]["dim"] != "context"
                    start = _start_pose(meta, obj, objects, conditions, neg_conditions, vocab)
                    if start is None:
                        continue
                    pos = _episode(
                        "pos", conditions, obj, objects, level, scene, room, vocab,
                        pos_lights, None, start, seed,
                    )
                    neg = _episode(
                        "neg", neg_conditions, obj, objects, level, scene, room, vocab,
                        neg_lights, violated, start, seed,
                    )
                    if pos and neg:
                        yield pos, neg


def room_can_fill(level, room, vocab, cache):
    for scene in vocab["rooms"][room]["scene_ids"]:
        meta = cache.get(scene)
        if not meta:
            continue
        for obj in _candidates(meta, room, vocab):
            if any(iter_pairs(level, obj, meta, scene, room, vocab, seed=0)):
                return True
    return False


def assign_level_quotas(pairs_per_level, vocab, cache):
    """Move an infeasible room's whole quota round-robin onto the feasible rooms."""
    base = room_quotas(pairs_per_level, vocab)
    quotas = {}
    lines = []
    gifts = {}
    for level in (1, 2, 3, 4):
        feasible = [room for room in REDISTRIBUTE_ORDER if room_can_fill(level, room, vocab, cache)]
        if not feasible:
            raise SystemExit(f"no feasible room for level {level}")
        counts = {room: (base[room] if room in feasible else 0) for room in ROOM_ORDER}
        gifts[level] = {}
        for room in REDISTRIBUTE_ORDER:
            if room in feasible or base[room] == 0:
                continue
            given = {dest: 0 for dest in feasible}
            sequence = []
            for index in range(base[room]):
                dest = feasible[index % len(feasible)]
                given[dest] += 1
                counts[dest] += 1
                sequence.append(dest)
            gifts[level][room] = sequence
            parts = [f"{dest}:{given[dest]}" for dest in REDISTRIBUTE_ORDER if given.get(dest)]
            lines.append(
                f"QUOTA level={level} from={room} moved={base[room]} to={','.join(parts)}"
            )
        if sum(counts.values()) != pairs_per_level:
            raise SystemExit(f"level {level} quota sum {sum(counts.values())} != {pairs_per_level}")
        quotas[level] = counts
    return {"quotas": quotas, "lines": lines, "gifts": gifts}


def sample_pair(rng, level, room, vocab, cache, seed):
    """Pick a positive spec, then one of its conditions, uniformly, to make false."""
    specs = {}
    scenes = [scene for scene in vocab["rooms"][room]["scene_ids"] if scene in cache]
    for scene in scenes:
        meta = cache[scene]
        for obj in _candidates(meta, room, vocab):
            for pos, neg in iter_pairs(level, obj, meta, scene, room, vocab, seed):
                key = (pos["scene"], pos["target_id"], json.dumps(pos["conditions"], sort_keys=True))
                bucket = specs.setdefault(key, {"pos": pos, "by_index": {}})
                bucket["by_index"].setdefault(neg["violated"], []).append(neg)
    if not specs:
        raise RuntimeError(f"no feasible L{level} pair in {room}")
    bucket = rng.choice(list(specs.values()))
    index = rng.choice(sorted(bucket["by_index"]))
    neg = rng.choice(bucket["by_index"][index])
    return bucket["pos"], neg


def episode_obeys_level(episode):
    conditions = episode["conditions"]
    dims = [cond["dim"] for cond in conditions]
    if dims != sorted(dims, key=DIM_ORDER.index):
        return False
    if len(dims) != len(set(dims)):
        return False
    level = int(episode["level"])
    if level == 1:
        return dims in (["state"], ["support"])
    if level == 2:
        return len(dims) == 2 and set(dims) <= set(OBJECT_DIMS)
    if level == 3:
        return dims == ["state", "support", "spatial"]
    if level == 4:
        return dims == ["state", "support", "spatial", "context"]
    return False


def _stamp(pair, pair_id, seed):
    for episode in pair:
        episode["pair_id"] = pair_id
        episode["seed"] = int(seed)
    return pair


def write_summary(path, pairs_per_level, lines):
    body = [
        "# Task generation summary",
        "",
        f"Requested {pairs_per_level} pairs per level.",
        "",
    ]
    if lines:
        body.extend(lines)
    else:
        body.append("No quota moves.")
    body.extend([
        "",
        "Judge: a positive episode succeeds only when the agent stops at the target. "
        "A negative episode succeeds only when the agent never stops. "
        "Any stop in a negative episode is a false stop.",
        "",
    ])
    path.write_text("\n".join(body) + "\n")


def _apply_and_pose(controller, episode, vocab):
    from load_task import load_task

    load_task(controller, episode, vocab)
    positions = reachable_positions(controller)
    objects = controller.last_event.metadata["objects"]
    target = find_by_id(objects, episode["target_id"])
    if target is None:
        raise RoleError("target is missing after setup")
    spatial = next((cond for cond in episode["conditions"] if cond["dim"] == "spatial"), None)
    limit = float(vocab.get("visibility_m", 1.0))
    start_m = float(vocab.get("start_distance_m", 2.0))
    candidate = None
    start = None
    for position in positions:
        for yaw in (0, 90, 180, 270):
            event = teleport(controller, position, yaw)
            if not event.metadata.get("lastActionSuccess", False):
                continue
            fresh = event.metadata["objects"]
            seen = find_by_id(fresh, target["objectId"])
            if seen is None:
                continue
            dist = horizontal_distance(position, seen["position"])
            if candidate is None and dist <= limit and seen.get("visible"):
                if spatial is None or _live_ref_visible(event, fresh, seen, spatial):
                    candidate = True
            if start is None and dist >= start_m and not seen.get("visible"):
                start = pose_record(position, yaw)
        if candidate and start:
            break
    if not candidate or start is None:
        raise RoleError("no viewpoint for the episode")
    episode["start_pose"] = start
    return episode


def _live_ref_visible(event, objects, target, spatial):
    max_dist = float(spatial.get("max_dist", NEAR_M))
    refs = [ref for ref in objects if ref.get("objectType") == spatial["ref_type"]]
    near = [
        ref for ref in refs
        if horizontal_distance(ref["position"], target["position"]) <= max_dist
    ]
    for ref in near or refs:
        current = find_by_id(event.metadata["objects"], ref["objectId"])
        if current and current.get("visible"):
            return True
    return False


def generate(args, vocab, cache, controller):
    plan = assign_level_quotas(args.pairs_per_level, vocab, cache)
    for line in plan["lines"]:
        print(line, flush=True)
    rng = random.Random(args.seed)
    episodes = []
    for level in (1, 2, 3, 4):
        for room in ROOM_ORDER:
            for index in range(plan["quotas"][level][room]):
                pos, neg = _sample_ready(rng, level, room, vocab, cache, args, controller)
                pair_id = f"L{level}-{room}-{index:02d}"
                _stamp((pos, neg), pair_id, args.seed)
                for episode in (pos, neg):
                    episodes.append(episode)
                    print(f"ok {episode['pair_id']} {episode['polarity']} {episode['instruction']}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as handle:
        for episode in episodes:
            handle.write(json.dumps(episode) + "\n")
    summary = out.with_name(out.stem + "_summary.md")
    write_summary(summary, args.pairs_per_level, plan["lines"])
    print(f"wrote {out} ({len(episodes)} episodes)", flush=True)


def _sample_ready(rng, level, room, vocab, cache, args, controller):
    last = None
    for _attempt in range(max(1, args.max_retries)):
        pos, neg = sample_pair(rng, level, room, vocab, cache, args.seed)
        try:
            for episode in (pos, neg):
                pose = episode.get("start_pose")
                if controller is not None and isinstance(pose, dict) and pose.get("deferred"):
                    _apply_and_pose(controller, episode, vocab)
            return pos, neg
        except RoleError as exc:
            last = exc
    raise RuntimeError(f"no viewpoint for L{level} {room}") from last


def read_cache(controller, vocab):
    cache = {}
    for room in ROOM_ORDER:
        for scene in vocab["rooms"][room]["scene_ids"]:
            controller.reset(scene=scene)
            cache[scene] = {"objects": list(controller.last_event.metadata["objects"])}
    return cache


def verify_reason(episode, vocab, cache):
    """Why this restored episode cannot show its target, or None when it can.

    The target must still exist, must not be shut inside a closed container,
    and must be visible from a reachable pose within visibility_m.
    """
    meta = cache.get(episode.get("scene"))
    if not meta:
        return "missing"
    try:
        objects = project_target(list(meta["objects"]), episode)
    except (KeyError, TypeError):
        return "missing"
    target = find_by_id(objects, episode.get("target_id"))
    if target is None:
        return "missing"
    closed = list(vocab.get("closed_containers") or [])
    if shut_in_closed(target, objects, closed):
        return "hidden"
    limit = float(vocab.get("visibility_m", 1.0))
    for spot in meta.get("reachable") or []:
        if horizontal_distance(spot["position"], target["position"]) > limit:
            continue
        if episode["target_id"] in set(spot.get("visible") or []):
            return None
    return "not_visible"


def verify_file(path, vocab, cache):
    failed = 0
    total = 0
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            total += 1
            episode = json.loads(line)
            reason = verify_reason(episode, vocab, cache)
            if reason:
                failed += 1
                print(
                    f"VERIFY_FAIL {episode.get('pair_id')} {episode.get('polarity')} {reason}",
                    flush=True,
                )
    print(f"VERIFY total={total} failed={failed}", flush=True)
    return 1 if failed else 0


def dry_run(args, vocab, cache):
    rng = random.Random(args.seed)
    for index in range(args.dry_run):
        level = (index % 4) + 1
        room = ROOM_ORDER[(index // 4) % 4]
        pos, neg = sample_pair(rng, level, room, vocab, cache, args.seed)
        _stamp((pos, neg), f"L{level}-{room}-d{index:02d}", args.seed)
        for episode in (pos, neg):
            print(json.dumps(episode))


def parse_args():
    parser = argparse.ArgumentParser(description="Sample v3 pairs from native scene metadata.")
    parser.add_argument("--pairs-per-level", type=int, default=10,
                        help="Full run: number of pairs to sample at each level.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="tasks_v3.jsonl")
    parser.add_argument("--vocab", default=str(Path(__file__).with_name("vocab.yaml")))
    parser.add_argument("--metadata", default="", help="JSON metadata. Dry-run uses the built-in fixture when omitted.")
    parser.add_argument("--platform", default=None)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--max-retries", type=int, default=8)
    parser.add_argument("--dry-run", type=int, default=0, metavar="N",
                        help="Print N pairs (positive and negative) and exit.")
    parser.add_argument("--verify", default="", metavar="FILE",
                        help="Restore each episode in FILE. Exit 1 if a target is missing, hidden, or not visible within 1.0 m.")
    return parser.parse_args()


def main():
    args = parse_args()
    vocab = load_named_vocab(args.vocab)
    if args.verify:
        path = args.metadata or str(default_fixture())
        raise SystemExit(verify_file(args.verify, vocab, load_metadata(path)))
    if args.dry_run:
        path = args.metadata or str(default_fixture())
        dry_run(args, vocab, load_metadata(path))
        return
    controller = make_controller(platform=args.platform, width=args.width, height=args.height)
    try:
        cache = read_cache(controller, vocab)
        generate(args, vocab, cache, controller)
    finally:
        controller.stop()


if __name__ == "__main__":
    main()
