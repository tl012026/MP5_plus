"""Record frontier explorations without a model. Frames are what infer_offline reads."""

import argparse
import json
from pathlib import Path

import run_live as live
from run_batch_eval import (
    build_attempt,
    cell_seed,
    place_saved_start,
    read,
    start_simulator,
)
from run_min_integrated import observations


def snapshot_steps(events, task, episode_id, save_frame, max_steps):
    """Save the starting view and each later scan, turn, or move, up to max_steps."""
    rows = []
    for event in events:
        number = len(rows) + 1
        rel = f"frames/{episode_id}/{number:04d}.jpg"
        save_frame(event.frame, rel)
        rows.append(live._snapshot(event, task, number, rel))
        if number >= max_steps:
            break
    return rows


def episode_record(task, seed, start, steps, end_reason):
    return {
        "id": f"seed{seed}",
        "seed": seed,
        "room": task.get("room"),
        "scene": task.get("scene"),
        "level": task.get("level"),
        "kinds": task.get("kinds"),
        "req": task.get("req"),
        "anchor": task.get("anchor"),
        "type": task.get("type"),
        "roles": task.get("roles"),
        "violates": task.get("violates"),
        "spec": task.get("spec"),
        "instruction": task.get("instruction"),
        "task_text": task.get("task_text"),
        "start_pose": start,
        "steps": steps,
        "end_reason": end_reason,
    }


def _saved_ids(path):
    found = set()
    if not path.exists():
        return found
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("id"):
            found.add(row["id"])
    return found


def record_cells(root, cells, indices, attempts, saved_tasks, mc, max_steps=300):
    """Rebuild each saved task, require the same start, then explore without a verifier."""
    root = Path(root)
    (root / "frames").mkdir(parents=True, exist_ok=True)
    (root / "errors").mkdir(parents=True, exist_ok=True)
    episodes_path = root / "episodes.jsonl"
    done = _saved_ids(episodes_path)
    sim = None
    recorded = errors = 0
    try:
        for offset, cell in enumerate(cells):
            index = int(indices[offset])
            attempt = int(attempts[offset])
            seed = cell_seed(index, attempt)
            episode_id = f"seed{seed}"
            if episode_id in done:
                print(f"seed {seed} cached", flush=True)
                recorded += 1
                continue
            expected = read(Path(saved_tasks) / f"seed{seed}.json")
            if not expected:
                _write_error(root, seed, "saved task file is missing")
                errors += 1
                continue
            try:
                if sim is None:
                    sim = start_simulator(mc)
                task, reach, why = build_attempt(sim, cell["room"], cell["level"], seed)
                if task is None:
                    raise RuntimeError("task build failed: " + str(why))
                place_saved_start(sim, task, attempt + 1, expected)
                frame_dir = root / "frames" / episode_id

                def save_frame(frame, rel, directory=frame_dir):
                    directory.mkdir(parents=True, exist_ok=True)
                    live._save_jpg(frame, directory / Path(rel).name)

                steps = snapshot_steps(
                    observations(sim.c, reach), task, episode_id, save_frame, max_steps,
                )
                reason = "max_steps" if len(steps) >= max_steps else "explored"
                row = episode_record(task, seed, expected.get("start"), steps, reason)
                with episodes_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row) + "\n")
                    handle.flush()
                recorded += 1
                print(f"seed {seed} steps {len(steps)} {reason}", flush=True)
            except Exception as exc:
                _write_error(root, seed, str(exc))
                errors += 1
                print(f"seed {seed} error {exc}", flush=True)
    finally:
        if sim is not None:
            try:
                sim.c.stop()
            except Exception:
                pass
    return recorded, errors


def _write_error(root, seed, message):
    path = Path(root) / "errors" / f"seed{seed}.json"
    path.write_text(json.dumps({"seed": seed, "status": "error", "message": message}) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=Path, required=True)
    parser.add_argument("--saved-tasks", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=300)
    args = parser.parse_args(argv)
    document = json.loads(args.cells.read_text(encoding="utf-8"))
    cells = document["cells"]
    indices = document.get("cell_indices")
    attempts = document.get("attempts")
    if not indices or not attempts or len(indices) != len(cells) or len(attempts) != len(cells):
        parser.error("cells json needs cell_indices and attempts aligned with cells")
    from generate import mc
    recorded, errors = record_cells(
        args.out_dir, cells, indices, attempts, args.saved_tasks, mc, args.max_steps,
    )
    print(f"recorded {recorded} errors {errors}", flush=True)
    return 0 if errors == 0 and recorded == len(cells) else 1


if __name__ == "__main__":
    raise SystemExit(main())
