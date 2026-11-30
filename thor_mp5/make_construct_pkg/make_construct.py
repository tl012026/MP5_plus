"""Constructed conditional-target tasks (target + one single-violation distractor per condition).

Levels (count includes Object, as in the team design):
  L1: Object only                     -> no distractor (existence question only)
  L2: Object + 1 condition            -> 1 distractor
  L3: Object + 2 conditions           -> 2 distractors
  L4: Object + 3-4 conditions, always incl. near (spatial) and lights (context)
Object-level kinds: filled, dirty, support (counter / sink), near (next to an appliance).
Context kind: lights (room lights on / off; global, no distractor).
support and near are never combined (a support distractor could not stay "near" the anchor).

Every accepted view is checked:
  all role instances visible (>= MIN_PX), not cut by the frame;
  state kinds: flipping the state changes >= DIRTY_MIN / FILL_MIN of the instance pixels;
  support: pixels right below each instance belong to its parent; parent / sink visible;
  near: target and non-near distractors gap <= NEAR to the anchor, near-distractor gap >= FAR;
  lights: toggling the lights changes mean brightness by >= 15%.
For each task: base image (target present) and a "none" image (target disabled, same view);
if lights is a condition, also a "lights violated" image.
Formats: F1_select (numbered marks), F2_verify (one red box), F3_exist (unmarked yes/no).
Output: construct/images/*.jpg, construct/questions.jsonl, construct/tasks.jsonl (replay info)
"""
import itertools
import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ai2thor.controller import Controller

KITCHENS = [f"FloorPlan{i}" for i in range(1, 31)]
TYPES = ["Mug", "Cup", "Bowl"]
W, H, FOV = 960, 720, 60
MIN_PX = 1500
DIRTY_MIN, FILL_MIN, LIGHT_MIN = 0.04, 0.05, 0.15
NEAR, FAR = 0.20, 0.70
ANCHORS = {"Toaster": "the toaster", "CoffeeMachine": "the coffee machine",
           "Microwave": "the microwave", "StoveBurner": "the stove"}
PER_LEVEL = int(sys.argv[1]) if len(sys.argv) > 1 else 30
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "construct")
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 20261130  # use a different seed for every new batch
rng = random.Random(SEED)


def words(t):
    return {"Mug": "mug", "Cup": "cup", "Bowl": "bowl"}[t]


def font(sz):
    for p in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
              "C:/Windows/Fonts/arialbd.ttf"):
        try:
            return ImageFont.truetype(p, sz)
        except OSError:
            pass
    return ImageFont.load_default(size=sz)  # Pillow >= 10.1


FONT = font(26)


def save_jpg(arr, path):
    Image.fromarray(arr).save(path, quality=92)


def draw_marks(img, boxes, path):
    im = Image.fromarray(img.copy())
    d = ImageDraw.Draw(im)
    for i, (x1, y1, x2, y2) in enumerate(boxes, 1):
        d.rectangle([x1 - 2, y1 - 2, x2 + 2, y2 + 2], outline=(255, 0, 0), width=2)
        tx, ty = x1, max(0, y1 - 34)
        d.rectangle([tx, ty, tx + 30, ty + 32], fill=(255, 0, 0))
        d.text((tx + 7, ty + 2), str(i), fill=(255, 255, 255), font=FONT)
    im.save(path, quality=92)


def draw_box(img, box, path):
    im = Image.fromarray(img.copy())
    x1, y1, x2, y2 = box
    ImageDraw.Draw(im).rectangle([x1 - 2, y1 - 2, x2 + 2, y2 + 2], outline=(255, 0, 0), width=3)
    im.save(path, quality=92)


def aabb(o):
    c = o["axisAlignedBoundingBox"]["center"]
    s = o["axisAlignedBoundingBox"]["size"]
    return np.array([c[a] - s[a] / 2 for a in "xyz"]), np.array([c[a] + s[a] / 2 for a in "xyz"])


def gap(a, b):
    (alo, ahi), (blo, bhi) = aabb(a), aabb(b)
    g = np.maximum(0, np.maximum(alo - bhi, blo - ahi))
    return float(np.sqrt((g ** 2).sum()))


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def hdist(p, q):
    return math.hypot(p["x"] - q["x"], p["z"] - q["z"])


class Sim:
    def __init__(self):
        self.c = None
        self.restart("FloorPlan1")

    def restart(self, scene):
        try:
            if self.c:
                self.c.stop()
        except Exception:
            pass
        extra = {}
        if os.environ.get("THOR_PLATFORM") == "CloudRendering":  # headless Linux with a GPU
            from ai2thor.platform import CloudRendering
            extra["platform"] = CloudRendering
        self.c = Controller(scene=scene, width=W, height=H, fieldOfView=FOV, gridSize=0.25,
                            renderInstanceSegmentation=True, server_timeout=60, **extra)

    def step(self, *a, **k):
        return self.c.step(*a, **k)

    @property
    def objs(self):
        return self.c.last_event.metadata["objects"]

    def get(self, oid):
        return next(o for o in self.objs if o["objectId"] == oid)


# ---------------------------------------------------------------- task spec
COMBOS = {1: [[]],
          2: [["filled"], ["support"], ["near"], ["dirty"]],
          3: [list(p) for p in itertools.combinations(["filled", "dirty", "support", "near"], 2)
              if set(p) != {"support", "near"}],
          4: [["filled", "dirty", "near", "lights"], ["filled", "near", "lights"], ["dirty", "near", "lights"]]}


def sample_spec(level, combo):
    kinds = list(combo)
    req = {}
    if "filled" in kinds:
        req["filled"] = rng.random() < 0.5
    if "dirty" in kinds:
        req["dirty"] = rng.random() < 0.5
    if "support" in kinds:
        req["support"] = rng.choice(["counter", "sink"])
    if "near" in kinds:
        req["near"] = True
    if "lights" in kinds:
        req["lights"] = rng.choice(["on", "off"])
    return kinds, req


def cond_phrases(kinds, req, anchor):
    ps = []
    for k in kinds:
        if k == "filled":
            ps.append("is filled with liquid" if req[k] else "is empty")
        elif k == "dirty":
            ps.append("is dirty" if req[k] else "is clean")
        elif k == "support":
            ps.append("is on the counter" if req[k] == "counter" else "is in the sink")
        elif k == "near":
            ps.append(f"is next to {ANCHORS[anchor]}")
    obj = ps[0] if len(ps) == 1 else (", ".join(ps[:-1]) + (", and " if len(ps) > 2 else " and ") + ps[-1]) if ps else ""
    ctx = f", while the room lights are {req['lights']}" if "lights" in kinds else ""
    return obj, ctx


# ---------------------------------------------------------------- construction
def support_of(sim, o):
    by = {x["objectId"]: x for x in sim.objs}
    pts = [by[p]["objectType"] for p in (o["parentReceptacles"] or []) if p in by]
    if "SinkBasin" in pts or "Sink" in pts:
        return "sink"
    if pts and set(pts) <= {"CounterTop"}:
        return "counter"
    return "other"


def build(sim, scene, level, combo):
    kinds, req = sample_spec(level, combo)
    ttype = rng.choice(TYPES)
    sim.step("ResetObjectFilter") if False else None
    sim.c.reset(scene=scene)
    obj_kinds = [k for k in kinds if k != "lights"]
    n_need = 1 + len(obj_kinds)
    ev = sim.step("InitialRandomSpawn", randomSeed=rng.randrange(10 ** 6), forceVisible=True, placeStationary=True,
                  numPlacementAttempts=10, numDuplicatesOfType=[{"objectType": ttype, "count": n_need + 1}])
    if not ev.metadata["lastActionSuccess"]:
        return None, "spawn_failed"
    inst = [o["objectId"] for o in sim.objs if o["objectType"] == ttype]
    if len(inst) < n_need:
        return None, f"only_{len(inst)}_{ttype}"
    roles = ["target"] + [f"d_{k}" for k in obj_kinds]
    use, extra = inst[:n_need], inst[n_need:]
    for oid in extra:
        sim.step("DisableObject", objectId=oid)
    # anchor / region
    anchor_obj = None
    anchor = None
    if "near" in kinds:
        cands = [o for o in sim.objs if o["objectType"] in ANCHORS and o["objectType"] != "Microwave"
                 or (o["objectType"] == "Microwave" and any("CounterTop" in p for p in (o["parentReceptacles"] or [])))]
        if not cands:
            return None, "no_anchor"
        anchor_obj = rng.choice(cands)
        anchor = anchor_obj["objectType"]
    counter_pts, sink_pts = [], []
    for o in sim.objs:
        if o["objectType"] == "CounterTop":
            counter_pts += sim.step("GetSpawnCoordinatesAboveReceptacle", objectId=o["objectId"],
                                    anywhere=True).metadata["actionReturn"] or []
        if o["objectType"] == "SinkBasin":
            sink_pts += sim.step("GetSpawnCoordinatesAboveReceptacle", objectId=o["objectId"],
                                 anywhere=True).metadata["actionReturn"] or []
    if not counter_pts:
        return None, "no_counter"
    sink = next((o for o in sim.objs if o["objectType"] == "SinkBasin"), None)
    if anchor_obj:
        center = anchor_obj["position"]
    elif "support" in kinds and sink:
        center = sink["position"]
    else:
        center = rng.choice(counter_pts)
    # role specs
    spec = {}
    for r in roles:
        s = {"filled": req.get("filled", rng.random() < 0.5), "dirty": req.get("dirty", rng.random() < 0.5),
             "support": req.get("support", "counter"), "near": True if "near" in kinds else None}
        k = r[2:] if r != "target" else None
        if k == "filled":
            s["filled"] = not s["filled"]
        elif k == "dirty":
            s["dirty"] = not s["dirty"]
        elif k == "support":
            s["support"] = "sink" if s["support"] == "counter" else "counter"
        elif k == "near":
            s["near"] = False
        spec[r] = s
    if any(s["support"] == "sink" for s in spec.values()) and not sink_pts:
        return None, "no_sink"
    # place
    placed = {}
    for r, oid in zip(roles, use):
        s = spec[r]
        pool = sink_pts if s["support"] == "sink" else counter_pts
        if s["near"] is True:
            pool = [p for p in pool if 0.12 <= hdist(p, center) <= 0.45]
        elif s["near"] is False:
            pool = [p for p in pool if 0.9 <= hdist(p, center) <= 1.6]
        else:
            pool = [p for p in pool if hdist(p, center) <= 0.9]
        pool = [p for p in pool if all(hdist(p, q) >= 0.25 for q in placed.values())]
        rng.shuffle(pool)
        ok = False
        for p in pool[:40]:
            if sim.step("PlaceObjectAtPoint", objectId=oid, position=p).metadata["lastActionSuccess"]:
                placed[r] = sim.get(oid)["position"]
                ok = True
                break
        if not ok:
            return None, f"place_failed_{r}"
    # states
    for r, oid in zip(roles, use):
        s = spec[r]
        sim.step("DirtyObject" if s["dirty"] else "CleanObject", objectId=oid, forceAction=True)
        if s["filled"]:
            sim.step("FillObjectWithLiquid", objectId=oid, fillLiquid=rng.choice(["water", "coffee"]), forceAction=True)
        else:
            sim.step("EmptyLiquidFromObject", objectId=oid, forceAction=True)
    switches = [o["objectId"] for o in sim.objs if o["objectType"] == "LightSwitch"]
    lights = req.get("lights", "on")
    if lights == "off" and not switches:
        return None, "no_switch"
    for sw in switches:
        sim.step("ToggleObjectOff" if lights == "off" else "ToggleObjectOn", objectId=sw, forceAction=True)
    sim.step("Pass")
    # verify metadata roles
    for r, oid in zip(roles, use):
        o, s = sim.get(oid), spec[r]
        if o["isDirty"] != s["dirty"] or o["isFilledWithLiquid"] != s["filled"]:
            return None, "state_mismatch"
        sup = support_of(sim, o)
        if sup != s["support"]:  # always verify where it actually landed
            return None, f"support_mismatch_{r}"
        if anchor_obj:
            g = min(gap(o, a) for a in sim.objs if a["objectType"] == anchor)
            if s["near"] and g > NEAR or (s["near"] is False and g < FAR):
                return None, f"near_mismatch_{r}"
    mats = sorted({m for oid in use for m in (sim.get(oid)["salientMaterials"] or [])})
    task = dict(scene=scene, level=level, type=ttype, kinds=kinds, req=req, anchor=anchor, materials=mats,
                roles={r: oid for r, oid in zip(roles, use)}, spec=spec, disabled=extra,
                switches=switches, lights=lights)
    return task, "ok"


# ---------------------------------------------------------------- viewpoint + observability
def flip_frac(sim, oid, kind, view, base, mask):
    o = sim.get(oid)
    if kind == "dirty":
        a, b = ("CleanObject", "DirtyObject") if o["isDirty"] else ("DirtyObject", "CleanObject")
        sim.step(a, objectId=oid, forceAction=True)
        img = sim.step("Teleport", **view).frame.copy()
        sim.step(b, objectId=oid, forceAction=True)
    else:
        liq = o["fillLiquid"] or "water"
        if o["isFilledWithLiquid"]:
            sim.step("EmptyLiquidFromObject", objectId=oid, forceAction=True)
            img = sim.step("Teleport", **view).frame.copy()
            sim.step("FillObjectWithLiquid", objectId=oid, fillLiquid=liq, forceAction=True)
        else:
            sim.step("FillObjectWithLiquid", objectId=oid, fillLiquid="water", forceAction=True)
            img = sim.step("Teleport", **view).frame.copy()
            sim.step("EmptyLiquidFromObject", objectId=oid, forceAction=True)
    sim.step("Teleport", **view)
    d = np.abs(base.astype(int) - img.astype(int)).max(axis=2) > 25
    return float(d[mask].mean())


def find_view(sim, task):
    roles = task["roles"]
    kinds = task["kinds"]
    pos = [sim.get(oid)["position"] for oid in roles.values()]
    if task["anchor"]:
        pos.append(next(o for o in sim.objs if o["objectType"] == task["anchor"])["position"])
    cen = {a: float(np.mean([p[a] for p in pos])) for a in "xyz"}
    reach = sim.step("GetReachablePositions").metadata["actionReturn"]
    cands = [p for p in reach if 0.6 <= hdist(p, cen) <= 1.8]
    cands.sort(key=lambda p: hdist(p, cen) + rng.random() * 0.4)  # prefer close views
    for p in cands[:25]:
        d = hdist(p, cen)
        yaw = math.degrees(math.atan2(cen["x"] - p["x"], cen["z"] - p["z"]))
        hor = max(0, min(60, math.degrees(math.atan2(1.576 - cen["y"], d))))
        view = dict(position=p, rotation=dict(x=0, y=yaw, z=0), horizon=hor, standing=True)
        ev = sim.step("Teleport", **view)
        if not ev.metadata["lastActionSuccess"]:
            continue
        masks = ev.instance_masks or {}
        boxes, ok = {}, True
        for r, oid in roles.items():
            m = masks.get(oid)
            if m is None or m.sum() < MIN_PX:
                ok = False
                break
            ys, xs = np.nonzero(m)
            b = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
            if not (b[0] > 2 and b[1] > 2 and b[2] < W - 3 and b[3] < H - 3):
                ok = False
                break
            boxes[r] = b
        if not ok:
            continue
        bl = list(boxes.values())
        if any(iou(a, b) > 0.05 for a, b in itertools.combinations(bl, 2)):
            continue  # instances overlap / occlude each other
        typ = {o["objectId"]: o["objectType"] for o in sim.objs}
        vis = {}
        for oid, m in masks.items():
            if oid in typ:
                vis[typ[oid]] = vis.get(typ[oid], 0) + int(m.sum())
        if task["anchor"] and vis.get(task["anchor"], 0) < 400:
            continue
        if "support" in kinds and vis.get("SinkBasin", 0) < 400:
            continue
        base = ev.frame.copy()
        checks = {}
        for k, thr in (("filled", FILL_MIN), ("dirty", DIRTY_MIN)):
            if k in kinds:
                fr = [flip_frac(sim, oid, k, view, base, masks[oid]) for oid in roles.values()]
                checks[k] = fr
                if min(fr) < thr:
                    ok = False
        if ok and "support" in kinds:
            below = []
            for r, oid in roles.items():
                o = sim.get(oid)
                parent = next((x for x in (o["parentReceptacles"] or [])
                               if typ.get(x) in ("SinkBasin", "Sink", "CounterTop")), None)
                pm = masks.get(parent)
                m = masks[oid]
                hits = tot = 0
                for x in range(boxes[r][0], boxes[r][2] + 1, 2):
                    col = np.nonzero(m[:, x])[0]
                    if len(col) == 0 or col.max() + 6 >= H:
                        continue
                    tot += 1
                    hits += bool(pm is not None and pm[col.max() + 6, x])
                below.append(hits / tot if tot else 0)
            checks["support_below"] = below
            if min(below) < 0.5:
                ok = False
        if ok and "lights" in kinds:
            sw = task["switches"]
            act = "ToggleObjectOn" if task["lights"] == "off" else "ToggleObjectOff"
            back = "ToggleObjectOff" if task["lights"] == "off" else "ToggleObjectOn"
            for s in sw:
                sim.step(act, objectId=s, forceAction=True)
            other = sim.step("Teleport", **view).frame.copy()
            for s in sw:
                sim.step(back, objectId=s, forceAction=True)
            ratio = abs(float(other.mean()) - float(base.mean())) / max(float(base.mean()), float(other.mean()))
            checks["light_change"] = ratio
            if ratio < LIGHT_MIN:
                ok = False
            task["_lights_violated_img"] = other
        if not ok:
            continue
        ev = sim.step("Teleport", **view)
        if np.abs(ev.frame.astype(int) - base.astype(int)).max(axis=2).__gt__(25).mean() > 0.002:
            continue  # state did not restore cleanly
        task["view"] = view
        task["boxes"] = boxes
        task["checks"] = checks
        return base
    return None


# ---------------------------------------------------------------- questions
def make_questions(sim, task, base, tid, qs):
    tw = words(task["type"])
    obj, ctx = cond_phrases(task["kinds"], task["req"], task["anchor"])
    roles = list(task["roles"].keys())
    meta = dict(level=task["level"], kinds=task["kinds"], req=task["req"], type=task["type"],
                materials=task.get("materials"),
                anchor=task["anchor"], n_cands=len(roles), task=tid)
    imgdir = OUT / "images"
    save_jpg(base, imgdir / f"{tid}.jpg")
    if task["level"] == 1:
        sim.step("DisableObject", objectId=task["roles"]["target"])
        none_img = sim.step("Teleport", **task["view"]).frame.copy()
        sim.step("EnableObject", objectId=task["roles"]["target"])
        save_jpg(none_img, imgdir / f"{tid}_none.jpg")
        for img, ans in ((f"images/{tid}.jpg", "yes"), (f"images/{tid}_none.jpg", "no")):
            qs.append(dict(id=f"F3_{tid}_{ans}", task="F3_exist", image=img, answer=ans, meta=meta,
                           question=f"Is there a {tw} in the image? Answer with yes or no."))
        return
    desc = f"{obj}{ctx}"
    order = roles[:]
    rng.shuffle(order)
    boxes = [task["boxes"][r] for r in order]
    draw_marks(base, boxes, imgdir / f"{tid}_marks.jpg")
    q1 = (f"Several {tw}s in the image are marked with red numbered boxes. Which marked {tw} {desc}? "
          f"Answer with the number only, or 'none' if no marked {tw} satisfies all the conditions.")
    q3 = f"Is there a {tw} in the image that {desc}? Answer with yes or no."
    qs.append(dict(id=f"F1_{tid}", task="F1_select", image=f"images/{tid}_marks.jpg", question=q1,
                   answer=str(order.index("target") + 1), meta={**meta, "order": order}))
    qs.append(dict(id=f"F3_{tid}", task="F3_exist", image=f"images/{tid}.jpg", question=q3, answer="yes", meta=meta))
    clist = [f"it {p}" for p in obj.replace(", and ", ", ").replace(" and ", ", ").split(", ")]
    if "lights" in task["kinds"]:
        clist.append(f"the room lights are {task['req']['lights']}")
    q2 = (f"Look at the {tw} in the red box. Does it satisfy ALL of these conditions: "
          + "; ".join(clist) + "? Answer with yes or no.")
    for r in roles:
        draw_box(base, task["boxes"][r], imgdir / f"{tid}_{r}.jpg")
        qs.append(dict(id=f"F2_{tid}_{r}", task="F2_verify", image=f"images/{tid}_{r}.jpg", question=q2,
                       answer="yes" if r == "target" else "no", meta={**meta, "role": r}))
    # none variant: target disabled, same view
    sim.step("DisableObject", objectId=task["roles"]["target"])
    none_img = sim.step("Teleport", **task["view"]).frame.copy()
    sim.step("EnableObject", objectId=task["roles"]["target"])
    sim.step("Teleport", **task["view"])
    save_jpg(none_img, imgdir / f"{tid}_none.jpg")
    order2 = [r for r in order if r != "target"]
    draw_marks(none_img, [task["boxes"][r] for r in order2], imgdir / f"{tid}_none_marks.jpg")
    qs.append(dict(id=f"F1_{tid}_none", task="F1_select", image=f"images/{tid}_none_marks.jpg", question=q1,
                   answer="none", meta={**meta, "order": order2, "variant": "target_removed"}))
    qs.append(dict(id=f"F3_{tid}_none", task="F3_exist", image=f"images/{tid}_none.jpg", question=q3,
                   answer="no", meta={**meta, "variant": "target_removed"}))
    if "lights" in task["kinds"]:
        li = task.pop("_lights_violated_img")
        save_jpg(li, imgdir / f"{tid}_lights.jpg")
        draw_marks(li, boxes, imgdir / f"{tid}_lights_marks.jpg")
        qs.append(dict(id=f"F1_{tid}_lights", task="F1_select", image=f"images/{tid}_lights_marks.jpg",
                       question=q1, answer="none", meta={**meta, "order": order, "variant": "lights_violated"}))
        qs.append(dict(id=f"F3_{tid}_lights", task="F3_exist", image=f"images/{tid}_lights.jpg", question=q3,
                       answer="no", meta={**meta, "variant": "lights_violated"}))


def main():
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    sim = Sim()
    qs, tasks, fails = [], [], Counter()
    for level in (1, 2, 3, 4):
        made, attempts = 0, 0
        combos = COMBOS[level]
        quota = {i: PER_LEVEL // len(combos) + (i < PER_LEVEL % len(combos)) for i in range(len(combos))}
        got = Counter()
        while made < PER_LEVEL and attempts < PER_LEVEL * (40 if level == 4 else 15):
            attempts += 1
            scene = rng.choice(KITCHENS)
            ci = min((i for i in quota if got[i] < quota[i]), key=lambda i: got[i] / quota[i])
            try:
                task, why = build(sim, scene, level, combos[ci])
                if task is None:
                    fails[(level, "+".join(combos[ci]), why.split("_")[0] + "_" + why.split("_")[1] if "_" in why else why)] += 1
                    continue
                base = find_view(sim, task)
                if base is None:
                    fails[(level, "+".join(combos[ci]), "no_view")] += 1
                    continue
                tid = f"L{level}_{made:03d}_{scene}"
                make_questions(sim, task, base, tid, qs)
                task.pop("_lights_violated_img", None)
                task["id"] = tid
                task["poses"] = [dict(objectName=o["name"], position=o["position"], rotation=o["rotation"])
                                 for o in sim.objs if o["pickupable"] or o["moveable"]]
                tasks.append(task)
                made += 1
                got[ci] += 1
                print(f"L{level} {made}/{PER_LEVEL} ({attempts} attempts) {scene} {task['type']} {task['kinds']}",
                      flush=True)
            except Exception as e:
                fails[(level, "exception")] += 1
                print("exception", scene, repr(e)[:150], flush=True)
                sim.restart(scene)
        with open(OUT / "questions.jsonl", "w") as f:
            for q in qs:
                f.write(json.dumps(q) + "\n")
        with open(OUT / "tasks.jsonl", "w") as f:
            for t in tasks:
                f.write(json.dumps(t, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")
    sim.c.stop()
    print("failures:", dict(fails))
    print("questions:", Counter((q["task"], q["meta"]["level"]) for q in qs))


if __name__ == "__main__":
    main()
