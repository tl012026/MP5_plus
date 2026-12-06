"""Run one generated kitchen search online. From thor_mp5: python -m construct.run_min_integrated."""

import argparse
import json
import math
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

# The existing construct scripts import their siblings as top-level modules.
if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_general as bg
import run_live as live
from infer_offline import confirm_stop
from verifiers import VERIFIERS, complete, dashscope_client, verify_gated_active

RUN_VERIFIERS = {**VERIFIERS, "gated_active": verify_gated_active}


def prepare(sim, mc, level):
    """Keep the generated world alive, then choose a start away from the answer."""
    failures = {}
    for attempt in range(1, 61):
        scene = mc.rng.choice(mc.KITCHENS)
        task, why = mc.build(sim, scene, level, mc.rng.choice(mc.COMBOS[level]))
        if task is not None:
            if mc.find_view(sim, task) is None:
                why = "no_valid_view"
            else:
                reach = sim.step("GetReachablePositions", raise_for_failure=True).metadata["actionReturn"]
                if live.pick_start(sim, reach, task, mc.rng) is not None:
                    if "support" in task["kinds"]:
                        task["req"]["support_word"] = task["req"]["support"]
                    instruction = bg.instruction_text(task["type"], task["kinds"], task["req"], task["anchor"])
                    task["task_text"] = bg.task_text_for(instruction)
                    task["violates"] = {role: role[2:] for role in task["roles"] if role.startswith("d_")}
                    return task, reach, attempt
                why = "no_start"
        failures[why] = failures.get(why, 0) + 1
    raise RuntimeError(f"Could not generate a playable L{level} task in 60 attempts: {failures}")


def observations(c, reach, seen=None, include_start=True):
    """Yield the starting view and each new scan, turn or move in frontier exploration."""
    from thor_min import SCAN_DEG, shortest_corners, turn_to

    ev = c.last_event  # pick_start has already placed the agent
    if seen is None:
        seen = set()
    live.mark_seen(seen, reach, ev)
    if include_start:
        yield ev
    while True:
        for _ in range(360 // SCAN_DEG):
            ev = c.step(action="RotateRight", degrees=SCAN_DEG, raise_for_failure=True)
            live.mark_seen(seen, reach, ev)
            yield ev
        frontier = set(range(len(reach))) - seen
        if not frontier:
            return
        origin = ev.metadata["agent"]["position"]
        goal = min(frontier, key=lambda i: (live.horiz(origin, reach[i]), i))
        seen.add(goal)
        for corner in shortest_corners(c, ev, reach[goal])[1:]:
            turned = turn_to(c, ev, corner["x"], corner["z"])
            if turned is not ev:
                ev = turned
                live.mark_seen(seen, reach, ev)
                yield ev
                if not ev.metadata["lastActionSuccess"]:
                    break
            # mc.Sim uses snapToGrid and a 0.25 m grid.
            distance = live.horiz(ev.metadata["agent"]["position"], corner)
            while distance >= live.ARRIVE_M:
                ev = c.step(action="MoveAhead", moveMagnitude=live.GRID_STEP)
                live.mark_seen(seen, reach, ev)
                yield ev
                remaining = live.horiz(ev.metadata["agent"]["position"], corner)
                if not ev.metadata["lastActionSuccess"] or remaining >= distance - 1e-4:
                    break
                distance = remaining
            else:
                continue
            break  # this corner is blocked or grid-snapped beyond reach


class _ApproachStream:
    """Keep motion feedback separate from simulator events consumed by existing callers."""

    def __init__(self, c, reach, stats, trace):
        self.last_move = None
        self.remaining = 0
        self.events = _approach_events(c, reach, stats, trace, self)

    def __iter__(self):
        return self

    def __next__(self):
        return self.send(None)

    def send(self, budget):
        self.last_move = None
        return self.events.send(budget)


def approach_observations(c, reach, stats, trace=None):
    return _ApproachStream(c, reach, stats, trace)


def _approach_events(c, reach, stats, trace, motion):
    """Receive a forward-move budget after each verified frame. A collision yields no duplicate frame."""
    seen = set()
    normal = observations(c, reach, seen)
    remaining = step = 0
    first_move = False
    while True:
        if remaining:
            remaining -= 1
            event = c.step(action="MoveAhead", moveMagnitude=live.GRID_STEP)
            success = event.metadata["lastActionSuccess"]
            motion.last_move = (success, first_move)
            first_move = False
            stats["approach_attempts"] += 1
            if trace is not None:
                row = dict(event="approach_move", from_step=step, to_step=step + 1 if success else None,
                           success=success, error=event.metadata.get("errorMessage", ""))
                print(json.dumps(row), file=trace, flush=True)
            if not success:
                remaining = 0
                continue
            stats["approach_moves"] += 1
            live.mark_seen(seen, reach, event)
            # Replan from the new pose, retaining the explored frontier. Do not verify this frame twice.
            normal = observations(c, reach, seen, include_start=False)
        else:
            event = next(normal, None)
            if event is None:
                return
        step += 1
        motion.remaining = remaining
        requested = yield event
        if not remaining:
            remaining = requested or 0
            first_move = bool(remaining)


def verify_active_traced(verify, task, frame_path, item, client, model, trace, step, extra_body=None):
    def emit(event, **fields):
        print(json.dumps(dict(step=step, event=event, **fields)), file=trace, flush=True)

    def record_call(messages, max_tokens):
        content = messages[-1]["content"]
        is_answer = isinstance(content, list)
        role = "answerer" if is_answer else "questioner"
        if max_tokens is not None:
            role = "gate"
        result = complete(client, model, messages, role, extra_body=extra_body, max_tokens=max_tokens)
        question = next((p["text"] for p in content if p["type"] == "text"), None) if is_answer else None
        emit("call", role=role, question=question, raw=result["raw"],
             prompt_tokens=result["prompt_tokens"], completion_tokens=result["completion_tokens"])
        return result

    emit("frame", roles=item["roles"])
    result = verify(task, frame_path, step=item, client=client, model=model, http=record_call)
    emit("decision", accept=result["accept"], rounds=result["log"]["rounds"],
         parse_fail=result["log"]["parse_fail"])
    return result


def diagnostic_truth(event, item, task):
    roles = item["roles"]
    target = roles.get("target") or {}
    role_by_id = {oid: role for role, oid in task.get("roles", {}).items()}
    masks = getattr(event, "instance_masks", None) or {}
    nearest = None
    for obj in event.metadata.get("objects", []):
        if obj.get("objectType") != task.get("type") or obj.get("distance") is None:
            continue
        oid = obj["objectId"]
        role = role_by_id.get(oid)
        px = roles[role]["px"] if role in roles else live.mask_pixels(masks.get(oid))
        dist = float(obj["distance"])
        if px < live.IN_VIEW_PX or (nearest and dist >= nearest["distance"]):
            continue
        nearest = dict(object_id=oid, role=role, distance=dist, pixels=px,
                       condition_state=task.get("spec", {}).get(role),
                       violated_condition=task.get("violates", {}).get(role),
                       dirty=obj.get("isDirty"), filled=obj.get("isFilledWithLiquid"),
                       parents=obj.get("parentReceptacles") or [])
    return dict(target_object_id=task.get("roles", {}).get("target"),
                target_visible=(target.get("px") or 0) >= live.IN_VIEW_PX,
                target_pixels=target.get("px"), target_distance=target.get("dist"),
                nearest_visible_same_type=nearest, position=item.get("agent_pos"), yaw=item.get("agent_yaw"))


def gate_answer(log):
    """Raw gate reply. Active and fixed have no gate, so this is empty."""
    for call in log.get("calls") or []:
        if call.get("role") == "gate":
            raw = call.get("raw")
            return raw.strip() if isinstance(raw, str) else raw
    return None


def write_diagnostic(output, row, move=None):
    # Motion fields refer to the action leaving this row. arrived_by_approach describes its input.
    if row is None:
        return
    if move is not None or any(row[k] for k in ("gate_passed", "arrived_by_approach", "window_reset", "stopped")):
        row.update(approach_attempted=move is not None, approach_succeeded=bool(move and move[0]))
        print(json.dumps(row), file=output, flush=True)


def append_trace(path, row, move=None):
    """One JSONL row per live step, including the step where the run stops."""
    if path is None or row is None:
        return
    recorded = dict(row)
    recorded.update(approach_attempted=move is not None, approach_succeeded=bool(move and move[0]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(recorded) + "\n")


def request_body(args):
    """Disable thinking on every call when the run asks for it."""
    if getattr(args, "no_thinking", False):
        return {"enable_thinking": False}
    return getattr(args, "extra_body", None)


def view_tags(step, gate_yes, accepted, stopped):
    """Tags for the views saved from one live frame."""
    tags = []
    if step == 1 or step % 10 == 0:
        tags.append("periodic")
    if gate_yes:
        tags.append("gate_yes")
    if accepted:
        tags.append("accepted")
    if stopped:
        tags.append("stop")
    return tags


def save_views(frame_dir, step, rgb, tags):
    if frame_dir is None or not tags:
        return
    frame_dir.mkdir(parents=True, exist_ok=True)
    for tag in tags:
        live._save_jpg(rgb, frame_dir / f"step{step:03d}_{tag}.jpg")


def _xz(point):
    if not isinstance(point, dict) or "x" not in point or "z" not in point:
        return None
    return (float(point["x"]), float(point["z"]))


def _role_positions(event, task):
    metadata = getattr(event, "metadata", None) or {}
    by_id = {obj.get("objectId"): obj for obj in metadata.get("objects") or []}
    found = {}
    for role, oid in (task.get("roles") or {}).items():
        point = _xz((by_id.get(oid) or {}).get("position"))
        if point is not None:
            found[role] = point
    return found


def save_trajectory_map(path, route, roles):
    """Top-down map from agent and object positions in THOR metadata."""
    from PIL import Image, ImageDraw
    target = roles.get("target")
    distractors = [point for role, point in roles.items() if role != "target"]
    points = list(route)
    if target is not None:
        points.append(target)
    points.extend(distractors)
    if not points:
        return
    xs = [point[0] for point in points]
    zs = [point[1] for point in points]
    min_x, max_x = min(xs), max(xs)
    min_z, max_z = min(zs), max(zs)
    span = max(max_x - min_x, max_z - min_z, 1.0)
    size, margin = 640, 48
    scale = (size - 2 * margin) / span

    def pixel(point):
        return (margin + (point[0] - min_x) * scale, size - margin - (point[1] - min_z) * scale)

    image = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(image)
    if len(route) >= 2:
        draw.line([pixel(point) for point in route], fill=(30, 30, 30), width=2)
    for point in route:
        x, y = pixel(point)
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(30, 30, 30))
    if route:
        x, y = pixel(route[0])
        draw.rectangle((x - 7, y - 7, x + 7, y + 7), outline=(20, 90, 200), width=3)
        draw.text((x + 10, y - 8), "start", fill=(20, 90, 200))
    if target is not None:
        x, y = pixel(target)
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), outline=(20, 140, 40), width=3)
        draw.text((x + 10, y - 8), "target", fill=(20, 140, 40))
    for index, point in enumerate(distractors, start=1):
        x, y = pixel(point)
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), outline=(180, 40, 40), width=3)
        draw.text((x + 10, y - 8), f"distractor {index}", fill=(180, 40, 40))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=92)


def evaluate(events, task, args, frame_path, client=None, trace=None, diagnostic=None):
    accepted = []
    calls = tokens = steps = 0
    usage_complete = True
    stop_step = None
    stop_roles = None
    reason = "explored_all"
    verify = RUN_VERIFIERS[args.verifier]
    events = iter(events)
    body = request_body(args)
    approach_steps = getattr(args, "approach_steps", 0)
    mode = getattr(args, "approach_mode", "always")
    low = getattr(args, "approach_min_dist", 1.1)
    high = getattr(args, "approach_max_dist", 1.8)
    reset_on_reject = getattr(args, "reset_window_on_approach_reject", False)
    window, trigger_distances = [], []
    boundary_skips = reject_resets = 0
    row = previous_estimate = None
    request_moves = 0
    passed, skipped = [], []
    route, role_pos = [], {}
    frame_dir = getattr(args, "frame_dir", None)
    trace_path = getattr(args, "trace_path", None)
    stage_usage = {name: dict(api_calls=0, prompt_tokens=0, completion_tokens=0)
                   for name in ("gate", "active")}
    while steps < args.max_steps:
        try:
            event = events.send(request_moves) if request_moves else next(events)
        except StopIteration:
            event = None
        move = getattr(events, "last_move", None)
        if move and move[1]:
            trigger_distances.append(previous_estimate)
        write_diagnostic(diagnostic, row, move)
        append_trace(trace_path, row, move)
        row = None
        if event is None:
            break
        arrived = bool(move and move[0])
        steps += 1
        request_moves = 0
        item = live._snapshot(event, task, steps, frame_path.name)
        agent = _xz(item.get("agent_pos"))
        if agent is not None:
            route.append(agent)
        role_pos.update(_role_positions(event, task))
        rgb = event.frame
        if args.verifier != "gt":
            live._save_jpg(rgb, frame_path)
        if trace is None:
            decision = verify(
                task, frame_path, step=item, client=client, model=args.model, extra_body=body,
            )
        else:
            decision = verify_active_traced(
                verify, task, frame_path, item, client, args.model, trace, steps, extra_body=body,
            )
        log = decision["log"]
        if "gate_passed" in log:
            (passed if log["gate_passed"] else skipped).append(steps)
            for call in log["calls"]:
                stage = stage_usage["gate" if call["role"] == "gate" else "active"]
                stage["api_calls"] += 1
                for key in ("prompt_tokens", "completion_tokens"):
                    value = call[key]
                    stage[key] = None if value is None or stage[key] is None else stage[key] + value
        calls += len(log["calls"])
        tokens += log["tokens"]
        if any(call[key] is None for call in log["calls"] for key in ("prompt_tokens", "completion_tokens")):
            usage_complete = False
        previous_estimate = decision.get("estimated_distance")
        window = [s for s in window if s > steps - args.confirm_window]
        reset = bool(arrived and reset_on_reject and not decision["accept"])
        if reset:
            window.clear()
            reject_resets += 1
        if decision["accept"]:
            accepted.append(steps)
            window.append(steps)
            stop_step = confirm_stop(window[-args.confirm_k:], args.confirm_k, args.confirm_window)
            if stop_step is not None:
                stop_roles = item["roles"]
                reason = "confirm_stop"
            elif approach_steps and steps < args.max_steps and not getattr(events, "remaining", 0):
                if mode == "always" or (previous_estimate is not None and low <= previous_estimate <= high):
                    request_moves = approach_steps
                else:
                    boundary_skips += 1
        if diagnostic is not None or trace_path is not None:
            row = dict(step=steps, gate_answer=gate_answer(log), gate_passed=log.get("gate_passed"),
                       accepted=decision["accept"], estimated_distance=previous_estimate,
                       qa_trace=decision.get("qa_trace", []), position=item.get("agent_pos"),
                       yaw=item.get("agent_yaw"), arrived_by_approach=arrived, window_reset=reset,
                       window_accept_steps=list(window), stopped=stop_step is not None,
                       ground_truth=diagnostic_truth(event, item, task))
        step_log = getattr(args, "step_log", None)
        if step_log and args.verifier != "gt":
            with open(step_log, "a", encoding="utf-8") as handle:
                handle.write(json.dumps({"step": steps, "accept": bool(decision["accept"])}) + "\n")
        save_views(
            frame_dir, steps, rgb,
            view_tags(steps, bool(log.get("gate_passed")), bool(decision["accept"]), stop_step is not None),
        )
        if stop_step is not None:
            break
        if steps == args.max_steps:
            reason = "max_steps"
            break
    write_diagnostic(diagnostic, row)
    append_trace(trace_path, row)
    outcome, kind = live.judge(stop_roles, task["violates"], stop_step)
    result = dict(steps=steps, stop_reason=reason, stop_step=stop_step, accepted_steps=accepted,
                outcome=outcome, success=outcome == "success", violated_condition=kind,
                api_calls=calls, total_tokens=tokens if usage_complete else None,
                model=getattr(args, "model", None), extra_body=body)
    result.update(approach_mode=mode, approach_min_dist=low, approach_max_dist=high,
                  reset_window_on_approach_reject=reset_on_reject, approach_skipped_by_boundary=boundary_skips,
                  approach_trigger_distances=trigger_distances, approach_reject_resets=reject_resets)
    if args.verifier == "gated_active":
        result.update(gate_passed_steps=passed, gate_skipped_steps=skipped, stage_usage=stage_usage)
        for key in ("prompt_tokens", "completion_tokens"):
            values = [stage[key] for stage in stage_usage.values()]
            result[key] = None if None in values else sum(values)
    if frame_dir is not None:
        save_trajectory_map(frame_dir / "map.jpg", route, role_pos)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verifier", choices=sorted(RUN_VERIFIERS), default="gt")
    parser.add_argument("--model", help="VLM model for fixed or active")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--level", type=int, choices=(1, 2, 3), default=2,
                        help="Construct level supported by the live verifier prompts")
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--confirm-k", type=int, default=2)
    parser.add_argument("--confirm-window", type=int, default=4)
    parser.add_argument("--trace-jsonl", type=Path, help="Write active frame metadata, Q&A and decisions as they arrive")
    parser.add_argument("--approach-steps", type=int, default=0,
                        help="Forward moves after an unconfirmed acceptance (default 0)")
    parser.add_argument("--approach-mode", choices=("always", "boundary"), default="always")
    parser.add_argument("--approach-min-dist", type=float, default=1.1)
    parser.add_argument("--approach-max-dist", type=float, default=1.8)
    parser.add_argument("--reset-window-on-approach-reject", action="store_true")
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--trace-out", type=Path, help="Append diagnostic frame rows as JSONL")
    args = parser.parse_args(argv)
    if not (0 <= args.approach_min_dist <= args.approach_max_dist < math.inf):
        parser.error("approach bounds must be finite, nonnegative and ordered")
    if args.trace_out and args.trace_jsonl and args.trace_out.resolve() == args.trace_jsonl.resolve():
        parser.error("use separate files for --trace-out and --trace-jsonl")
    if args.approach_steps < 0:
        parser.error("--approach-steps must be nonnegative")
    if args.verifier == "gated_active" and not args.model:
        args.model = os.environ.get("VLM_MODEL")
    if args.trace_jsonl and args.verifier not in ("active", "gated_active"):
        parser.error("--trace-jsonl requires active or gated_active")
    if args.verifier != "gt" and not args.model:
        parser.error("--model is required for this VLM verifier")
    if args.max_steps < 1 or not 1 <= args.confirm_k <= args.confirm_window:
        parser.error("need max-steps >= 1 and 1 <= confirm-k <= confirm-window")

    from generate import mc  # generate.py exposes make_construct_pkg.make_construct here

    mc.rng.seed(args.seed)
    client = None if args.verifier == "gt" else dashscope_client()
    sim = mc.Sim()
    try:
        task, reach, attempts = prepare(sim, mc, args.level)
        trace_file = args.trace_jsonl.open("x") if args.trace_jsonl else nullcontext()
        diag_file = args.trace_out.open("a", encoding="utf-8") if args.trace_out else nullcontext()
        with trace_file as trace, diag_file as diagnostic, TemporaryDirectory(prefix="thor-min-") as tmp:
            stats = dict(approach_moves=0, approach_attempts=0)
            events = (approach_observations(sim.c, reach, stats, trace) if args.approach_steps
                      else observations(sim.c, reach))
            result = evaluate(events, task, args, Path(tmp) / "frame.jpg", client, trace, diagnostic)
            result.update(approach_steps_cfg=args.approach_steps, **stats)
        print(json.dumps(dict(seed=args.seed, level=args.level, scene=task["scene"],
                              task=task["task_text"], generation_attempts=attempts, verifier=args.verifier,
                              confirm_k=args.confirm_k, confirm_window=args.confirm_window, **result)),
              flush=True)
    finally:
        sim.c.stop()


if __name__ == "__main__":
    main()
