"""Task table and asset split of the unseen-library-asset study from the inventory of the method's delivered assets (CPU).

Task types: close_door (vertical hinge), close_drawer, push_region (rigid object pushed into a marked region). For each
inventoried asset: choose the operated part by a fixed geometric rule, fit it into the tabletop workcell (uniform scale <= 1,
never enlarged), turn its front to the robot, and write one task. Library entries used while the single-asset tasks and the
composed scenes were developed (task_rules.DEV) are excluded. The rest is split into training pool and held-out set by
sha256(split_seed:cid). With --cluster-tau, entries whose retrieval-index preview features are closer than tau (single linkage)
form one cluster and always land on the same side, so no held-out asset has a look-alike in the training pool. --bake writes the
rescaled USD of every task with AFFORDCRAFT_RESCALE_USDA.
usage (runtime python): make_tasks.py <pass_assets.json> <out_dir> [--bake] [--heldout 30] [--split-seed 2435] [--cluster-tau 0.9]
"""

import argparse, hashlib, json, math, os, re, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
import numpy as np

A = argparse.ArgumentParser()
A.add_argument("inventory")
A.add_argument("out")
A.add_argument("--bake", action="store_true")
A.add_argument("--heldout", type=int, default=30)
A.add_argument("--split-seed", default="2435")
A.add_argument("--cluster-tau", type=float, default=0.0)
a = A.parse_args()
out = Path(a.out).resolve()
out.mkdir(parents=True, exist_ok=True)
from study_paths import RUNTIME_PYTHON as PY, RESCALE_USDA as RESCALE
from task_rules import *

rows = json.load(open(a.inventory))
tasks = {}
reasons = {}
kept = dict(close_door=[], close_drawer=[], push_region=[])
scenes = {}
art = {}
rig = {}
meta = {}
for cid, r in sorted(rows.items()):
    if "error" in r:
        continue
    if cid in DEV:
        reasons["development_entry"] = reasons.get("development_entry", 0) + 1
        continue
    noun = (r["uses"][0].get("noun") if r.get("uses") else None) or r.get("catalog_category") or "object"
    mov = [j for j in r["joints"] if j["type"] in ("revolute", "prismatic")]
    if not mov:
        t, why = rigid_task(cid, r)
        if t is None:
            reasons[why] = reasons.get(why, 0) + 1
            continue
        tid = "push_" + cid[:24]
        dst = str(out / "baked" / (tid + ".usda"))
        e = t["ext"]
        half = [float(max(e[:2]) / 2 * 1.05 + 0.05)] * 2
        x0, y0 = -0.27, 0.0
        gx, gy = x0 + 0.17, y0  # 5 cm slack around the object (teacher overshoots of 3-5 mm)
        region = [[gx - half[0], gy - half[1]], [gx + half[0], gy + half[1]]]
        scenes[tid] = dict(
            instruction=f"Push the {words(noun)} fully into the marked goal region and leave it stable.",
            articulated=[],
            rigid=[
                dict(
                    key="obj",
                    asset=tid,
                    region=dict(x=[x0 - 0.02, x0 + 0.02], y=[y0 - 0.03, y0 + 0.03]),
                    yaw_range=[-10, 10],
                )
            ],
            distractors=0,
            plan=[["push_region", "obj", [gx, gy]]],
            goals=[dict(kind="in_region", obj="obj", region=region, min_move=0.05)],
            goal_region=region,
            track_joints=[],
        )
        rig[tid] = dict(cid=cid, usd=dst, label=noun.lower(), mu=0.6)
        kept["push_region"].append(cid)
        meta[tid] = dict(
            type="push_region",
            cid=cid,
            category=r.get("catalog_category"),
            noun=noun,
            src=r["usd"],
            scale=t["scale"],
            ext=[float(x) for x in e],
            mass=t["mass"],
            campaign=r["uses"][0].get("campaign"),
        )
        continue
    done = False
    for kind in ("close_door", "close_drawer"):
        t, why = articulated_task(cid, r, kind)
        if t is None:
            if why != "no_operable_part":
                reasons[why] = reasons.get(why, 0) + 1
            continue
        p = t["part"]
        s = t["scale"]
        yaw = t["yaw"]
        tid = ("door_" if kind == "close_door" else "drawer_") + cid
        dst = str(out / "baked" / (tid + ".usda"))
        scenes[tid], art[tid] = articulated_scene(tid, kind, cid, r, p, s, yaw, noun, dst)
        kept[kind].append(cid)
        meta[tid] = dict(
            type=kind,
            cid=cid,
            category=r.get("catalog_category"),
            noun=noun,
            src=r["usd"],
            scale=s,
            joint=p["joint"],
            width=p["width"] * s,
            height=p["height"] * s,
            yaw=yaw,
            ext=[float(x) for x in t["ext"]],
            n_parts=len(analyze_articulated(r, kind)),
            campaign=r["uses"][0].get("campaign"),
        )
        done = True
    if not done:
        reasons["articulated_no_task"] = reasons.get("articulated_no_task", 0) + 1


# split by hash per task type; an entry that has both a door and a drawer task stays on one side for both
def key(cid):
    return hashlib.sha256(f"{a.split_seed}:{cid}".encode()).hexdigest()


split = {}
heldout = set()
group = {}
if a.cluster_tau > 0:
    from near_duplicates import index

    _ids, X, pos = index()
    allc = sorted({c for k in kept for c in kept[k]})
    P = {c: c for c in allc}

    def find(c):
        while P[c] != c:
            P[c] = P[P[c]]
            c = P[c]
        return c

    V = [c for c in allc if c in pos]
    S = X[[pos[c] for c in V]] @ X[[pos[c] for c in V]].T
    for i in range(len(V)):
        for j in range(i + 1, len(V)):
            if S[i, j] > a.cluster_tau:
                P[find(V[i])] = find(V[j])
    for c in allc:
        group.setdefault(find(c), []).append(c)
    group = {c: group[find(c)] for c in allc}
    print(
        json.dumps(
            dict(
                cluster_tau=a.cluster_tau,
                clusters_with_several=len({find(c) for c in allc if len(group[c]) > 1}),
                entries_in_them=sum(len(group[c]) > 1 for c in allc),
            )
        )
    )
for kind in ("close_door", "close_drawer", "push_region"):
    ids = sorted(kept[kind], key=key)
    n = sum(c in heldout for c in ids)
    for c in ids:
        if n >= a.heldout:
            break
        if c not in heldout:
            heldout.update(group.get(c, [c]))
            n = sum(x in heldout for x in ids)
for tid, m in meta.items():
    m["split"] = "heldout" if m["cid"] in heldout else "train"
summary = {
    k: dict(
        total=len(kept[k]), heldout=sum(c in heldout for c in kept[k]), train=sum(c not in heldout for c in kept[k])
    )
    for k in kept
}
print(json.dumps(dict(summary=summary, excluded=reasons), indent=0))
(out / "tasks.json").write_text(json.dumps(dict(scenes=scenes, articulated=art, rigid=rig), indent=0))
(out / "task_meta.json").write_text(json.dumps(meta, indent=0))
if a.bake:
    (out / "baked").mkdir(exist_ok=True)
    for tid, m in meta.items():
        dst = out / "baked" / (tid + ".usda")
        if not dst.exists():
            p = subprocess.run([PY, RESCALE, m["src"], str(m["scale"]), str(dst)], capture_output=True, text=True)
            if p.returncode:
                print("bake failed", tid, p.stderr[-300:], flush=True)
    print("baked", len(list((out / "baked").glob("*.usda"))), flush=True)
print("DONE", flush=True)
