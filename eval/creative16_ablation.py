#!/usr/bin/env python3
"""Compare a start-up ablation run of eval/run_creative16.py with stock gt_stop, episode by episode.

  python eval/creative16_ablation.py --stock result/creative16_gt_stop/episodes \
      --ablation result/creative16_gt_lookaround/episodes [--out report.md]

Both runs are gt mode, so an episode stops on its first frame that meets SR-a, and the stop step is
the step MP5 first had a valid frame. Stop-step buckets:
  0     the start frame (look-around: the scene's own heading; stock: the view after the 90-degree turn)
  1-4   the look-around turns (stock: the first walking steps)
  >4    walking
Animal episodes are the cow and pig tasks without 4-3 (water is not placed there): 7 tasks x 5 seeds.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ANIMAL = ("1-3", "1-4", "2-3", "2-4", "3-3", "3-4", "4-4")
GROUPS = {
    "animal (cow/pig, 4-3 excluded)": lambda t: t in ANIMAL,
    "tree (x-1)": lambda t: t.endswith("-1"),
    "grass (x-2)": lambda t: t.endswith("-2"),
    "4-3 (cow near water)": lambda t: t == "4-3",
    "all": lambda t: True,
}


def load(run_dir):
    out = {}
    for path in sorted(Path(run_dir).glob("*/*.json")):
        rec = json.loads(path.read_text())
        if isinstance(rec, dict) and "category" in rec:
            out[(rec["task"], int(rec["seed"]))] = rec
    return out


def bucket(rec):
    """Stop-step bucket of a found (A) episode, else None."""
    if rec.get("category") != "A":
        return None
    step = int(rec.get("steps") or 0)
    return "0" if step == 0 else ("1-4" if step <= 4 else ">4")


def group_rows(stock, abl):
    rows = []
    for name, keep in GROUPS.items():
        keys = sorted(k for k in abl if keep(k[0]))
        found_s = sum(stock[k]["category"] == "A" for k in keys if k in stock)
        found_a = sum(abl[k]["category"] == "A" for k in keys)
        b = Counter(bucket(abl[k]) for k in keys)
        rows.append({"episodes": name, "n": len(keys), "stock found": found_s, "ablation found": found_a,
                     "at 0": b["0"], "at 1-4": b["1-4"], "at >4": b[">4"]})
    return rows


def paired(stock, abl, keep):
    keys = sorted(k for k in abl if k in stock and keep(k[0]))
    table = Counter((stock[k]["category"], abl[k]["category"]) for k in keys)
    changed = [(k[0], k[1], stock[k]["category"], abl[k]["category"], stock[k].get("steps"), abl[k].get("steps"))
               for k in keys if stock[k]["category"] != abl[k]["category"]]
    return keys, table, changed


def md_table(rows):
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def report(stock, abl):
    parts = ["## Found, by group (stop-step buckets are for the ablation run)", "", md_table(group_rows(stock, abl)), ""]
    keys, table, changed = paired(stock, abl, GROUPS["animal (cow/pig, 4-3 excluded)"])
    cats = sorted({c for pair in table for c in pair})
    rows = [{"stock \\ ablation": s, **{a: table.get((s, a), 0) for a in cats}} for s in cats]
    parts += [f"## Paired, animal episodes ({len(keys)})", "", md_table(rows), ""]
    if changed:
        parts += ["Episodes whose category changed:", "",
                  md_table([{"task": t, "seed": s, "stock": cs, "ablation": ca, "stock steps": ss, "ablation steps": sa}
                            for t, s, cs, ca, ss, sa in changed]), ""]
    keys, table, changed = paired(stock, abl, GROUPS["all"])
    parts += [f"## Paired, all episodes ({len(keys)}): {len(changed)} changed category", ""]
    return "\n".join(parts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stock", required=True)
    ap.add_argument("--ablation", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    text = report(load(args.stock), load(args.ablation))
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
