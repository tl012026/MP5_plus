"""Recompute the indoor tables offline using only the Python standard library.

Run python3 verify.py to compare both CSVs byte for byte, or add --write to
regenerate them. The checks cover recorded outcomes, task identities and
Direct's vote rule. They do not rerun the simulator or the vision model.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import random


HERE = Path(__file__).resolve().parent
HISTORY = HERE.parent / "h2_300"
N, BUDGET = 300, 300
DRAWS, SEED = 10_000, 20261221
LABELS = ("success", "stop_far", "false_stop", "stop_empty", "no_stop")
MISSING = {
    "frontier": {19, 20, 87, 89, 129},
    "noqa": {73, 77, 91, 129, 282},
    "one": {32, 77, 87, 91, 110, 111, 124, 129, 282},
}
# Matched tasks, variant successes, full successes, full-only, variant-only.
EXPECTED = {
    "frontier":   (295, 133, 186, 75, 22),
    "noqa":       (295, 124, 187, 90, 27),
    "one":        (291, 150, 183, 63, 30),
    "noapproach": (300, 123, 190, 76, 9),
    "norecovery": (300, 170, 190, 27, 7),
    "stop":       (300, 109, 190, 91, 10),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                     allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def read_csv(name):
    with (HERE / "data" / name).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        require(len(set(fields)) == len(fields), f"{name}: duplicate column")
        for row in reader:
            require(None not in row and None not in row.values(), f"{name}: row width")
            yield row


def main_results():
    tasks = json.loads((HISTORY / "manifest.json").read_bytes())
    final = json.loads((HISTORY / "final.json").read_bytes())
    require(digest(tasks) == final["sha"] ==
            "a496141b57147f1bed341d4e00ff3dbf0b54b1e6744aa0cd680e80303965bf35",
            "Task manifest changed")
    require(digest(final) == "b1b60e2f24fa3e5ec15289aa121b9e039973f1768bd997eec8246eadfbba0296",
            "Full results changed")
    baseline = list(read_csv("direct_300.csv"))
    require(len(tasks) == len(final["rows"]) == len(baseline) == N, "Expected 300 tasks")
    direct, full = [], []
    for i, (task, record, row) in enumerate(zip(tasks, final["rows"], baseline)):
        require(row["index"] == str(i) and all(record[k] == v and row[k] == str(v)
                for k, v in task.items()), f"Task {i}: identity mismatch")
        full.append(record["H2"])
        steps = int(row["direct_elapsed"])
        calls = int(row["direct_calls"])
        votes = json.loads(row["votes"])
        require(row["invalid"] == "0" and 1 <= steps == calls <= BUDGET and
                isinstance(votes, list) and all(type(v) is int and 1 <= v <= steps for v in votes)
                and votes == sorted(set(votes)), f"Task {i}: invalid Direct votes or budget")
        # Two YES steps in a window of ten observations differ by at most nine.
        pair = next(([a, b] for a, b in zip(votes, votes[1:]) if b - a < 10), [])
        outcome = row["direct_outcome"]
        require(json.loads(row["direct_pair"]) == pair and (outcome == "no_stop") == (not pair)
                and row["direct_stop"] == (str(steps) if pair else "")
                and (not pair or pair[-1] == steps), f"Task {i}: wrong first Direct trigger")
        direct.append(dict(outcome=outcome, elapsed=steps, calls=calls))
    require(digest(baseline) == "7eb6a95e1bef6755584cfd8e54d70e622e7ff55e1fc2274d59276ed2ca012cc9",
            "Direct records changed")
    return tasks, direct, full


def ablations(tasks, full):
    scores = {arm: {} for arm in EXPECTED}
    records = list(read_csv("ablations.csv"))
    pairs = {}
    recovery = Counter()
    for row in records:
        arm, i = row["arm"], int(row["index"])
        require(arm in scores and 0 <= i < N and i not in scores[arm],
                f"{arm} task {i}: unknown or repeated pair")
        require(row["initial"] == tasks[i]["initial"] and row["success"] in ("0", "1"),
                f"{arm} task {i}: invalid initial state or result")
        outcome = row["outcome"]
        steps, calls = int(row["elapsed"]), int(row["calls"])
        pair = json.loads(row["pair"])
        stopped = outcome != "no_stop"
        require(outcome in LABELS and (outcome == "success") == bool(int(row["success"]))
                and 1 <= steps <= BUDGET and calls >= 1
                and row["stop"] == (str(steps) if stopped else ""),
                f"{arm} task {i}: inconsistent endpoint")
        expected_size = (1 if arm == "one" else 2) if stopped else 0
        require(isinstance(pair, list) and len(pair) == expected_size
                and all(type(v) is int and 1 <= v <= steps for v in pair)
                and pair == sorted(set(pair)) and (not pair or pair[-1] - pair[0] < 10),
                f"{arm} task {i}: invalid confirmation")
        if arm in ("stop", "norecovery"):
            pairs[arm, i] = pair
        if arm == "norecovery":
            delta = int(full[i]["outcome"] == "success") - int(row["success"])
            if delta:
                recovery[full[i]["branch"], delta] += 1
        scores[arm][i] = int(row["success"])
    for arm, values in scores.items():
        require(set(range(N)) - values.keys() == MISSING.get(arm, set()),
                f"{arm}: unexpected missing tasks")
    require(all(pairs["stop", i] == pairs["norecovery", i] for i in range(N)),
            "Approach comparison used different confirmations")
    require(recovery == {("F", 1): 21, ("F", -1): 2, ("R", 1): 6, ("R", -1): 5},
            "Recovery transitions changed")
    require(digest(records) == "26fae99d550e6016cea7134b55b4d02fc7f606101aa6a63d51d5fa1168f34411",
            "Ablation results changed")
    return scores


def interval(tasks, differences):
    """Paired percentile interval for the task-weighted difference in percentage points."""
    clusters = defaultdict(list)
    for i, delta in differences.items():
        clusters[tasks[i]["scene"]].append(delta)
    blocks = [(len(v), sum(v)) for _, v in sorted(clusters.items())]
    rng = random.Random(SEED)
    estimates = []
    for _ in range(DRAWS):
        # Each draw includes every matched task in each sampled scene, with multiplicity.
        sizes, changes = zip(*rng.choices(blocks, k=len(blocks)))
        estimates.append(100 * sum(changes) / sum(sizes))
    estimates.sort()

    def percentile(q):
        rank = (DRAWS - 1) * q
        j = int(rank)
        return estimates[j] + (rank - j) * (estimates[j + 1] - estimates[j])

    return percentile(.025), percentile(.975)


def tables():
    tasks, direct, full = main_results()
    scores = ablations(tasks, full)
    summary = [["arm", "n", *LABELS, "success_pct", "mean_steps", "mean_calls"]]
    require(sum(a["outcome"] == "stop_far" and b["outcome"] == "success"
                for a, b in zip(direct, full)) == 103, "Direct distant-stop transitions changed")
    for arm, rows in (("direct", direct), ("full", full)):
        counts = Counter(r["outcome"] for r in rows)
        require(set(counts) <= set(LABELS), f"{arm}: unknown outcome")
        means = [sum(r[k] for r in rows) / N for k in ("elapsed", "calls")]
        summary.append([arm, N, *(counts[k] for k in LABELS), f"{100*counts['success']/N:.1f}",
                        *(f"{value:.4f}" for value in means)])

    comparisons = [["arm", "n", "variant_success", "full_success", "variant_pct", "full_pct",
                    "display_drop_pp", "gains", "losses", "paired_delta_pp",
                    "ci95_low_pp", "ci95_high_pp"]]
    success = [int(r["outcome"] == "success") for r in full]
    for arm, values in scores.items():
        differences = {i: success[i] - result for i, result in values.items()}
        counts = Counter(differences.values())
        n, a, b = len(values), sum(values.values()), sum(success[i] for i in values)
        gains, losses = counts[1], counts[-1]
        require((n, a, b, gains, losses) == EXPECTED[arm], f"{arm}: paired counts changed")
        # Display drop uses the overall full rate and the one-decimal variant rate.
        # The paired estimate and interval use only observed pairs, before rounding.
        drop = (round(1000 * sum(success) / N) - round(1000 * a / n)) / 10
        comparisons.append([arm, n, a, b, f"{100*a/n:.1f}", f"{100*b/n:.1f}", f"{drop:.1f}",
                            gains, losses, f"{100 * (b - a) / n:.4f}",
                            *(f"{x:.4f}" for x in interval(tasks, differences))])
    return {"summary.csv": summary, "comparisons.csv": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Replace both generated CSVs")
    args = parser.parse_args()
    results = tables()
    for name, rows in results.items():
        stream = io.StringIO()
        csv.writer(stream, lineterminator="\n").writerows(rows)
        data = stream.getvalue().encode()
        path = HERE / name
        if args.write:
            path.write_bytes(data)
        else:
            require(data == path.read_bytes(), f"{name} differs from the recorded results")
    for arm, n, successes, *_ in results["summary.csv"][1:]:
        print(f"{arm}: {successes}/{n} successes ({successes/n:.1%})")
    action = "Wrote" if args.write else "Verified"
    print(f"{action} both tables for 6 variants, 1,781 pairs and {DRAWS:,} draws per variant.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, TypeError, csv.Error) as exc:
        raise SystemExit(f"Verification failed: {exc}") from exc
