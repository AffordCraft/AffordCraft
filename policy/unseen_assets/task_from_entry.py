"""One single-asset task of the unseen-library-asset study from an inventoried asset, by exactly the rules of make_tasks.py:
push_region for an asset without movable joints (rigid_task), close_door / close_drawer by articulated_task and articulated_scene.
Used for the matched control (control_entries.py); check_task_from_entry.py checks that it reproduces every task of the table.
task(cid,r,kind,noun,baked_dir,prefix='') -> (tid, scene, articulated-or-rigid entry, meta) or (None, reason)"""

from pathlib import Path
from task_rules import *


def task(cid, r, kind, noun, baked_dir, prefix=""):
    baked_dir = Path(baked_dir)
    mov = [j for j in r["joints"] if j["type"] in ("revolute", "prismatic")]
    if kind == "push_region":
        if mov:
            return None, "has_movable_joints"
        t, why = rigid_task(cid, r)
        if t is None:
            return None, why
        tid = prefix + "push_" + cid[:24]
        dst = str(baked_dir / (tid + ".usda"))
        e = t["ext"]
        half = [float(max(e[:2]) / 2 * 1.05 + 0.05)] * 2
        x0, y0 = -0.27, 0.0
        gx, gy = x0 + 0.17, y0
        region = [[gx - half[0], gy - half[1]], [gx + half[0], gy + half[1]]]
        scene = dict(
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
        return (
            tid,
            scene,
            dict(cid=cid, usd=dst, label=noun.lower(), mu=0.6),
            dict(
                type="push_region",
                cid=cid,
                category=r.get("catalog_category"),
                noun=noun,
                src=r["usd"],
                scale=t["scale"],
                ext=[float(x) for x in e],
                mass=t["mass"],
            ),
        )
    if not mov:
        return None, "no_movable_joints"
    t, why = articulated_task(cid, r, kind)
    if t is None:
        return None, why
    p = t["part"]
    s = t["scale"]
    yaw = t["yaw"]
    tid = prefix + ("door_" if kind == "close_door" else "drawer_") + cid
    dst = str(baked_dir / (tid + ".usda"))
    scene, art = articulated_scene(tid, kind, cid, r, p, s, yaw, noun, dst)
    return (
        tid,
        scene,
        art,
        dict(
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
        ),
    )
