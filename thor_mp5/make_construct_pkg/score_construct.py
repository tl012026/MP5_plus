"""Score constructed tasks. usage: python score_construct.py construct/questions.jsonl results/preds_construct.jsonl"""
import json
import re
import sys
from collections import defaultdict


def parse(task, raw):
    s = raw.strip().lower()
    if task == "F1_select":
        if "none" in s:
            return "none"
        m = re.search(r"\d+", s)
        return m.group(0) if m else None
    hits = [x for x in re.findall(r"[a-z]+", s) if x in ("yes", "no")]
    return hits[0] if hits else None


def main(qp, pp):
    qs = {json.loads(l)["id"]: json.loads(l) for l in open(qp)}
    by = defaultdict(list)
    nerr = nfail = 0
    for l in open(pp):
        p = json.loads(l)
        if "error" in p:
            nerr += 1
            continue
        q = qs[p["id"]]
        m, t = q["meta"], q["task"]
        a = parse(t, p["raw"])
        nfail += a is None
        ok = a == q["answer"]
        L = f"L{m['level']}"
        by[(t, L, "all")].append(ok)
        if t in ("F1_select", "F3_exist"):
            v = m.get("variant") or ("target present" if q["answer"] not in ("no", "none") else "target hidden")
            by[(t, L, v)].append(ok)
            glass = "Glass" in (m.get("materials") or [])
            by[(t, "all", "has glass object" if glass else "no glass object")].append(ok)
        if t == "F2_verify":
            by[(t, L, "target" if m["role"] == "target" else "distractor")].append(ok)
            by[(t, "all", ("accept " if m["role"] == "target" else "reject ") + m["role"])].append(ok)
            mat = m.get("material") or ""
            if mat:
                by[(t, "all", f"{'accept' if m['role'] == 'target' else 'reject'} | material={mat}")].append(ok)
        by[(t, "all", "+".join(m["kinds"]) or "object")].append(ok)
    print(f"api errors {nerr}, parse failures {nfail}")
    for k in sorted(by, key=lambda k: (k[0], k[1] != "all", k[1], k[2])):
        r = by[k]
        print(f"{k[0]:10s} {k[1]:4s} {k[2]:34s} n={len(r):4d} acc={sum(r) / len(r):.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
