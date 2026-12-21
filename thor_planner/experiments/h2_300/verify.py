"""Validate the H2 release and recompute recorded counts offline (Python 3.10+)."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
PROTOCOL = "2e0d0824157af13feaf11c26924aaab22a5588995da36e1a71c745a2d84bd8b0"
MANIFEST = "a496141b57147f1bed341d4e00ff3dbf0b54b1e6744aa0cd680e80303965bf35"


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def canonical(obj):
    return digest(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode())


def rows(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def check():
    checksums = json.loads((HERE / "sha256.json").read_bytes())
    for name, sha in checksums.items():
        require(digest((HERE / name).read_bytes()) == sha, "Changed file " + name)
    protocol = json.loads((HERE / "protocol.json").read_bytes())
    manifest = json.loads((HERE / "manifest.json").read_bytes())
    final = json.loads((HERE / "final.json").read_bytes())
    require(canonical(protocol) == PROTOCOL == final["protocol"], "Protocol changed")
    require(canonical(manifest) == MANIFEST == final["sha"], "Manifest changed")
    with ZipFile(HERE / "h2_source.zip") as z:
        require(z.testzip() is None, "Archive CRC mismatch")
        for path, sha in protocol["files"].items():
            require(digest(z.read(path)) == sha, "Historical source changed " + path)

    states = [json.loads(line) for line in (HERE / "states.jsonl").read_bytes().splitlines()]
    results = rows("MP5_H2_300.csv")
    require(len(manifest) == len({x["seed"] for x in manifest}) ==
            len({x["initial"] for x in manifest}) == 300, "Repeated seed or initial state")
    expected = {(x["room"], x["level"]): x["n"] for x in protocol["goals"]}
    require(Counter((r["room"], r["level"]) for r in manifest) == expected, "Task counts")
    counts = Counter()
    labels = Counter()
    by_seed = {}
    for item, start, row, record in zip(manifest, states, results, final["rows"], strict=True):
        split, seed = item["split"], str(item["seed"])
        tag = f"{split}/{item['case']}"
        require(all(record[k] == v for k, v in item.items()), tag + " result identity")
        require(all(start[k] == item[k] for k in ("split", "case", "seed", "scene")),
                tag + " state identity")
        require(canonical(start["initial"]) == item["initial"] == row["initial_sha256"],
                tag + " initial hash")
        require(start["task"]["task_text"] == start["initial"]["task"] == item["task_text"],
                tag + " instruction")
        require(all(row[k] == str(v) for k, v in item.items() if k != "initial"),
                tag + " CSV identity")
        h = record["H2"]
        label = h["outcome"]
        require((row["policy"], row["model"], row["planner"], row["active_qa"],
                 row["required_votes"], row["window"], row["step_budget"]) ==
                ("H2", "qwen3-vl-plus", "Frontier Gain", "1", "2", "10", "300"),
                tag + " configuration")
        require(row["cohort"] == ("new" if split == "N137" else "historical"), tag + " cohort")
        require(row["outcome"] == label and int(row["success"]) == (label == "success"),
                tag + " score")
        require(int(row["steps"]) == h["elapsed"] <= 300 and int(row["model_requests"]) ==
                h["calls"] and row["request_order_sha256"] == h["requests"], tag + " trace")
        require((h["stop"] is None) == (label == "no_stop") and
                h["stop"] in (None, h["elapsed"]) and row["stop_step"] == str(h["stop"] or ""),
                tag + " stop")
        require(row["branch"] == h["branch"] and row["reason"] == h["reason"] and
                row["vote_steps"] == " ".join(map(str, h["pair"])), tag + " decision")
        labels[label] += 1
        counts[split, "all"] += 1
        counts[split, "ok"] += int(row["success"])
        by_seed[seed] = row

    require(labels == dict(success=190, no_stop=56, stop_far=20, false_stop=17, stop_empty=17),
            "Unexpected outcome counts")
    for split, pair in (("D99", (66, 99)), ("V33", (23, 31)), ("W33", (23, 33)), ("N137", (78, 137))):
        passed, n = counts[split, "ok"], counts[split, "all"]
        require((passed, n) == pair, split)
        print(f"{split:5} {passed:3}/{n:3}  {passed/n:.1%}")
    print(f"H2    {labels['success']}/{len(manifest)}  {labels['success']/len(manifest):.1%}")
    print(dict(labels))

    historical = rows("ablations/core_per_task.csv")
    require(len(historical) == 163 and {r["seed"] for r in historical} ==
            {k for k, v in by_seed.items() if v["cohort"] == "historical"}, "Historical sample")
    changes = Counter()
    for row in historical:
        h = by_seed[row["seed"]]
        require(h["scene"] == row["scene"] and h["task_text"] == row["instruction"]
                and h["outcome"] == row["H2_outcome"], "Unmatched historical observation")
        changes[int(row["H2_outcome"] == "success") - int(row["G_outcome"] == "success")] += 1
    require((changes[1], changes[-1]) == (3, 1), "G vs H2 pairing")
    print(f"H2 vs G on 163 matched tasks: {changes[1]} gains, {changes[-1]} loss")


if __name__ == "__main__":
    check()
