"""Run one seeded THOR task with gated Active Q&A and Frontier Gain."""

import argparse
import json
import os
from pathlib import Path

import build_general as bg
import run_batch_eval as batch
import run_live as live
from approach_vision import MODEL
from cautious_approach import BUDGET, WINDOW, navigate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--room", choices=sorted(bg.SCENES), required=True)
    parser.add_argument("--level", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--output", type=Path, required=True, help="New episode directory")
    parser.add_argument("--policy", choices=("cautious", "G"), default="cautious")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Use a new output directory for each episode")
    key = os.environ.get("VLM_API_KEY") or os.environ.get("DASHSCOPE_API_KEY")
    if not key:
        parser.error("Set DASHSCOPE_API_KEY or VLM_API_KEY for the Qwen client")
    endpoint = (
        os.environ.get("VLM_BASE_URL")
        or os.environ.get("DASHSCOPE_BASE_URL")
        or "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    from openai import OpenAI

    api = OpenAI(api_key=key, base_url=endpoint, max_retries=0, timeout=90)
    sim = None
    try:
        mc = bg.load_package()
        mc.rng.seed(args.seed)
        sim = mc.Sim()
        task, reach, reason = batch.build_attempt(sim, args.room, args.level, args.seed)
        if task is None:
            raise RuntimeError(f"Could not construct seed {args.seed} ({reason})")
        start = live.agent_pose(sim.c.last_event)
        decision = navigate(
            sim.c, reach, task["type"], task["task_text"], api, args.output, policy=args.policy
        )

        # Only the evaluator reads the target's identity, mask and ground-truth range.
        stop = decision["stop"]
        roles = live._snapshot(sim.c.last_event, task, stop, None)["roles"] if stop else {}
        outcome, _ = live.judge(roles, task.get("violates"), stop)
        result = dict(
            seed=args.seed,
            room=args.room,
            level=args.level,
            scene=task["scene"],
            task=task["task_text"],
            start_x_z_yaw=start,
            model=MODEL,
            policy=args.policy,
            confirm_k=2,
            confirm_window=WINDOW,
            budget=BUDGET,
            outcome=outcome,
            **decision,
        )
        batch.save(args.output / "result.json", result)
        print(json.dumps(result))
    finally:
        batch.close_sim(sim)
        api.close()


if __name__ == "__main__":
    main()
