#!/usr/bin/env python3
"""Asset-to-motion conversion of the real-robot runs: task files from the asset data of the objects, and one table that
puts each object's asset numbers next to the numbers from the tape measurements (gt).

Input: the asset data (<params>/<id>__ours.json + .npz, schema affordcraft-asset-params/1) and objects.json.
Door / drawer: the joint carrying the instructed part (part_position when there are several), expressed in the object
frame of the robot program (origin at the handle; x out of the front face, y to the right of a viewer facing it, z up).
Pick: width along the finger closing direction, height, open top, wall thickness at the rim, side handle, measured on
the asset's surface points; pick_plan turns these numbers into the grasp (body, rim or handle; opening width, descent
depth, lift) with the pick section of grasp_rule.json. With --scaled, the objects listed in the scale file also get
ours_scaled: the asset scaled by k = measured largest dimension / the asset's largest dimension (asset_only_scale times
k), all else as for ours. With --cross, the objects listed in the cross file also get cross: the asset of the next
object of their part group (the cross file names its asset data file, looked up in the --partner-dir folders), scaled
by k = this object's measured largest dimension / that asset's largest dimension, all else as for ours with this
object's own entry; an object whose own asset data is not in --params gets only its cross file here.

  python asset_to_motion.py --params DIR --objects objects.json --out DIR [--rule grasp_rule.json]
                            [--scaled SCALE_FILE] [--cross CROSS_FILE [--partner-dir DIR ...]]"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np


HANDLE_MAX_DEPTH = 0.05  # deeper handle centres are out of the fingers' reach


def pick_plan(cfg, P):
    """Grasp from the size numbers; the same rule for the asset and for the tape measurements: body, else rim, else
    side handle. Offsets in the hand frame from the taught point (closed fingertips at the top centre): dy along the
    finger closing direction, dx along the hand's x axis towards the handle (the robot's right), dz down."""
    k = cfg["pick"]
    W, H = float(P["width"]), float(P["height"])
    if W <= k["body_max_width"]:
        return dict(
            kind="body",
            dx=0.0,
            dy=0.0,
            dz=min(H / 2, k["body_max_depth"]),
            open=min(k["max_open"], W + k["body_margin"]),
            lift=k["lift"],
        )
    if P.get("container") and P.get("wall"):
        t = float(P["wall"])
        return dict(
            kind="rim",
            dx=0.0,
            dy=W / 2 - t / 2,
            dz=max(0.005, min(k["rim_depth"], H / 3)),
            open=min(k["max_open"], t + k["rim_margin"]),
            lift=k["lift"],
        )
    why = f"{1000 * W:.0f} mm wide and not a container with a known wall"
    h = P.get("handle") or {}
    if not h.get("found"):
        return dict(kind=None, reason=f"{why}; no handle ({h.get('reason') or 'not measured'})")
    op, dz = float(h["thickness"]) + k["rim_margin"], float(h["depth"])
    if op > k["max_open"]:
        return dict(
            kind=None, reason=f"{why}; handle {1000 * float(h['thickness']):.0f} mm thick, wider than the gripper opens"
        )
    if dz > HANDLE_MAX_DEPTH:
        return dict(
            kind=None, reason=f"{why}; handle centre {100 * dz:.1f} cm below the top, deeper than the fingers reach"
        )
    return dict(kind="handle", dx=float(h["r_center"]), dy=0.0, dz=max(0.005, dz), open=op, lift=k["lift"])


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def object_points(model, j):
    """The asset's surface points in the object frame of the robot program for joint j (origin at the handle), with the mask
    of the points on the moving part."""
    T, W, H, D = model.anchor(j)
    R, t = T[:3, :3], T[:3, 3]
    s = model.asset_only_scale
    h = j.handle if j.handle is not None else model.points[np.argmax(model.points @ T[:3, 0])]
    P = s * (model.points - t) @ R - s * (R.T @ (h - t))
    moving = np.isin(model.link, [model.link_names.index(x) for x in j.moving_links if x in model.link_names])
    return P, moving


def joint_task(model, obj, register):
    motion = "revolute" if obj["task"] == "door" else "prismatic"
    j, info = register.choose_by_instruction(model, motion, obj.get("part_position"))
    if j is None:
        return dict(declined=True, reason=f"asset has no {motion} joint carrying the instructed part", match=info)
    T, W, H, D = model.anchor(j)
    R, t = T[:3, :3], T[:3, 3]
    s = model.asset_only_scale

    def pt(p):
        return s * (R.T @ (np.asarray(p, float) - t))

    def dr(v):
        return unit(R.T @ np.asarray(v, float))

    h = j.handle if j.handle is not None else model.points[np.argmax(model.points @ T[:3, 0])]
    rng = j.open_range
    out = dict(
        task=obj["task"],
        joint=j.name,
        part_label=j.part_label,
        handle_source=j.handle_source,
        front_face=dict(width=s * W, height=s * H, depth=s * D),
    )
    if obj["task"] == "door":
        a = dr(j.axis)
        v = pt(j.origin) - pt(h)
        v = v - (v @ a) * a
        out.update(
            axis_from_handle=v.tolist(),
            open_axis=dr(j.open_axis).tolist(),
            max_open_deg=90.0 if rng is None else math.degrees(rng),
            hinge="right" if v[1] > 0 else "left",
            handle_to_hinge=abs(float(v[1])),
            axis_depth=-float(v[0]),
            axis_tilt_deg=math.degrees(math.acos(min(1.0, abs(float(a[2]))))),
        )
    else:
        d = dr(j.open_axis)
        out.update(
            open_dir=d.tolist(),
            max_travel=0.30 if rng is None else float(s * rng),
            tilt_deg=math.degrees(math.acos(max(-1.0, min(1.0, float(d[0]))))),
        )
    return out


def circle_fit(xy):
    """Centre of the least-squares circle through 2-D points (algebraic fit)."""
    A = np.c_[xy, np.ones(len(xy))]
    b = -(xy**2).sum(1)
    a = np.linalg.lstsq(A, b, rcond=None)[0]
    return np.array([-a[0] / 2, -a[1] / 2])


def handle_numbers(P, top):
    """Side handle from surface points (z up), for the handle grasp. top: height of the taught
    point (rim of an open container, else the highest point) above the lowest point."""
    P = np.asarray(P, float)
    z = P[:, 2] - P[:, 2].min()
    H = float(np.percentile(z, 99.8))
    band = (z >= 0.10 * H) & (z <= 0.95 * H)
    if H <= 0 or band.sum() < 50:
        return dict(found=False, reason="too few points")
    xy = P[:, :2]
    sl = min(0.005, max(0.003, H / 30))
    layer = np.floor(z / sl).astype(int)
    idx = np.where(band)[0]

    def outline(c):
        """Outer outline: per layer and 10-degree direction, the point farthest from c (inner surfaces such as a
        liquid level or the bottom do not count)."""
        rel = xy - c
        r = np.linalg.norm(rel, axis=1)
        bins = ((np.arctan2(rel[:, 1], rel[:, 0]) + np.pi) / (2 * np.pi) * 36).astype(int) % 36
        key = layer[idx] * 36 + bins[idx]
        o = np.lexsort((r[idx], key))
        last = np.r_[key[o][1:] != key[o][:-1], True]
        return rel, r, bins, idx[o][last]

    c = np.median(xy[band], axis=0)
    for _ in range(3):
        rel, r, bins, ob = outline(c)
        c = circle_fit(xy[ob][r[ob] <= 1.15 * np.median(r[ob])])
    rel, r, bins, ob = outline(c)
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    cand = np.zeros(len(P), bool)
    rb_of = {}
    for L in np.unique(layer[ob]):
        mo = ob[layer[ob] == L]
        if len(mo) < 12:
            continue
        rb_of[L] = float(np.median(r[mo]))
        cand |= band & (layer == L) & (r > 1.08 * rb_of[L] + 0.003)
    if cand.sum() < 30:
        return dict(found=False, reason="nothing sticks out of the body")
    cnt = np.bincount(bins[cand], minlength=36)
    if (cnt > 0).all():
        return dict(found=False, reason="sticks out all around")
    start = int(np.argmin(cnt > 0))  # an empty bin: runs never wrap past it
    runs, cur = [], []
    for i in range(1, 37):
        k = (start + i) % 36
        if cnt[k] > 0:
            cur.append(k)
        elif cur:
            runs.append(cur)
            cur = []
    best = max(runs, key=lambda run: int(cnt[run].sum()))
    n_best = int(cnt[best].sum())
    if len(best) * 10 > 100 or n_best < 30:
        return dict(found=False, reason=f"largest one-sided part spans {len(best) * 10} deg with {n_best} points")
    sector = np.isin(bins, best)
    holes = 0
    for L, rb in rb_of.items():
        m = band & (layer == L) & sector & (r >= 0.9 * rb)
        if not (m & cand).any() or m.sum() < 2:
            continue
        if float(np.max(np.diff(np.sort(r[m])))) >= max(0.006, 0.1 * rb):
            holes += 1
    if holes < 3:
        return dict(found=False, reason=f"no gap between it and the body ({holes} layers with a gap)")
    inb = cand & sector
    phi = math.atan2(float(np.sin(ang[inb]).mean()), float(np.cos(ang[inb]).mean()))
    e_r, e_t = np.array([math.cos(phi), math.sin(phi)]), np.array([-math.sin(phi), math.cos(phi)])
    tang, rad, zz = rel[inb] @ e_t, rel[inb] @ e_r, z[inb]
    z_lo, z_hi = float(np.percentile(zz, 2)), float(np.percentile(zz, 98))
    zc, hh = (z_lo + z_hi) / 2, z_hi - z_lo
    near = np.abs(zz - zc) <= 0.15 * hh
    r_c = float(np.median(rad[near] if near.sum() >= 5 else rad))
    return dict(
        found=True,
        reason=None,
        angle_deg=math.degrees(phi),
        thickness=float(np.percentile(tang, 98) - np.percentile(tang, 2)),
        r_center=r_c,
        z_center=zc,
        height=hh,
        depth=float(top) - zc,
        layers_with_gap=holes,
        points=int(inb.sum()),
    )


def pick_numbers(P, close_along="narrow"):
    """pick_size_numbers plus the side handle (handle_numbers), measured from the same points."""
    out = pick_size_numbers(P, close_along)
    out["handle"] = handle_numbers(P, out["height"])
    return out


def pick_size_numbers(P, close_along="narrow"):
    """Width along the finger closing direction, height, open top and wall thickness at the rim, from surface points
    (z up).
    - Rim height: median over 36 sectors of the top of the outer boundary, so handles rising above the rim are left out.
    - Open top: no broad surface over the middle (a disc of 30 % of the smaller half-width) above 0.6 of the rim
      height. A thin handle crossing the middle is not broad: the spread of its points across the strip is small.
    - Open top: width = outer width of the rim along the closing direction, wall = thickness of the rim wall there,
      height = rim height. Otherwise width = footprint along the closing direction, height = highest point."""
    P = np.asarray(P, float)
    z = P[:, 2] - P[:, 2].min()
    xy = P[:, :2]
    w, U = np.linalg.eigh(np.cov((xy - xy.mean(0)).T))
    e_minor, e_major = U[:, 0], U[:, 1]
    lo = np.percentile(xy @ U, 0.5, axis=0)
    hi = np.percentile(xy @ U, 99.5, axis=0)
    c = U @ ((lo + hi) / 2)
    L_minor, L_major = float(hi[0] - lo[0]), float(hi[1] - lo[1])
    e, e_perp = (e_major, e_minor) if close_along == "long" else (e_minor, e_major)
    W = L_major if close_along == "long" else L_minor
    rel = xy - c
    r = np.linalg.norm(rel, axis=1)
    sec = ((np.arctan2(rel[:, 1], rel[:, 0]) + np.pi) / (2 * np.pi) * 36).astype(int) % 36
    tops = []
    for k in range(36):
        m = sec == k
        if m.sum() >= 10:
            R = np.percentile(r[m], 98)
            tops.append(np.percentile(z[m & (r > R - max(0.01, 0.15 * R))], 98))
    H_top = float(np.percentile(z, 99.8))
    H_rim = float(np.median(tops)) if tops else H_top
    a = 0.3 * min(L_minor, L_major) / 2
    mid = (r < a) & (z > 0.6 * H_rim)
    spread = float(np.sqrt(max(0.0, np.linalg.eigvalsh(np.cov(rel[mid].T))[0]))) if mid.sum() >= 20 else 0.0
    container = spread < 0.3 * a
    out = dict(
        width=W,
        height=H_top,
        container=container,
        wall=None,
        footprint=[L_minor, L_major],
        top=H_top,
        rim=H_rim,
        middle_spread=spread / a,
    )
    if not container:
        return out
    band = (z > H_rim - min(0.01, 0.1 * H_rim)) & (z < H_rim + 0.003)
    B = xy[band]
    if len(B) < 10:
        return dict(out, height=H_rim)
    blo, bhi = np.percentile(B @ U, 1, axis=0), np.percentile(B @ U, 99, axis=0)
    rb = B - U @ ((blo + bhi) / 2)
    sa, sp = rb @ e, np.abs(rb @ e_perp)
    near = sp < max(0.005, 0.05 * W)
    outer, ts = [], []
    for side in (1.0, -1.0):
        q = side * sa[near]
        q = q[q > 0]
        if len(q) >= 5:
            q_out = float(np.percentile(q, 99))
            inner = q[q > 0.5 * q_out]
            outer.append(q_out)
            ts.append(q_out - float(np.percentile(inner, 1)))
    out.update(height=H_rim, wall=float(np.mean(ts)) if ts else None, width=float(sum(outer)) if len(outer) == 2 else W)
    return out


def make_task(model, obj, register):
    """Task numbers of one asset model: the same code for ours and ours_scaled (the latter only has a larger or smaller
    asset_only_scale)."""
    if obj["task"] == "pick":
        return dict(
            task="pick", **pick_numbers(model.points * model.asset_only_scale, obj.get("close_along", "narrow"))
        )
    return joint_task(model, obj, register)


def scale_factor(entry, model):
    """k of the ours_scaled condition: the measured largest dimension over the estimated one, where the
    delivered asset's largest extent must equal the estimate; recomputed here and checked against the rule file."""
    ext = max(model.doc["vertex_extent"]) * model.asset_only_scale
    if abs(ext - entry["estimated_max_m"]) > 0.001:
        raise SystemExit(
            f"{entry['id']}: delivered largest extent {ext:.4f} m is not the size estimate {entry['estimated_max_m']} m"
        )
    k = entry["measured_max_m"] / ext
    if abs(k - entry["k"]) > 5e-4:
        raise SystemExit(f"{entry['id']}: k {k:.6f} differs from the rule file's {entry['k']}")
    return k


def partner_file(entry, dirs):
    """The partner's export file named in the rule entry, from the first folder of dirs that has it."""
    name = entry["partner_params_file"]
    for d in dirs:
        if (Path(d) / name).is_file():
            return Path(d) / name
    raise SystemExit(f"{entry['id']}: partner file {name} is in none of {[str(d) for d in dirs]} (--partner-dir)")


def cross_task(entry, obj, register, AssetModel, rule_sha, dirs):
    """cross: the partner's delivered asset scaled to this object's measured largest dimension; the same code as for
    ours with this object's entry. None when the group has no other object."""
    if not entry.get("partner"):
        return None
    pm = AssetModel.load(partner_file(entry, dirs))
    ext = max(pm.doc["vertex_extent"]) * pm.asset_only_scale
    if abs(ext - entry["partner_extent_m"]) > 0.001:
        raise SystemExit(
            f"{entry['id']}: partner {entry['partner']}'s largest extent {ext:.4f} m is not the rule file's "
            f"{entry['partner_extent_m']} m"
        )
    k = entry["measured_max_m"] / ext
    if abs(k - entry["k"]) > 5e-4:
        raise SystemExit(f"{entry['id']}: cross k {k:.6f} differs from the rule file's {entry['k']}")
    pm.asset_only_scale *= k
    task = make_task(pm, obj, register)
    src = pm.doc.get("source") or {}
    task["source"] = dict(
        kind="AffordCraft asset of another object of the part group",
        partner=entry["partner"],
        candidate_id=src.get("candidate_id"),
        category=(src.get("grounding") or {}).get("category"),
        scaled_to_measured=dict(measured_max_m=entry["measured_max_m"], estimated_max_m=ext, k=k, rule_sha256=rule_sha),
    )
    return task


def pick_text(task, g):
    h = task.get("handle") or {}
    if g["kind"] == "handle":
        how = (
            f"handle grasp: {100 * g['dx']:.1f} cm along the handle direction, down {100 * g['dz']:.1f} cm, open {1000 * g['open']:.0f} mm"
            f" (handle {1000 * h['thickness']:.0f} mm thick)"
        )
    elif g["kind"]:
        how = f"{'body' if g['kind'] == 'body' else 'rim'} grasp: offset {100 * g['dy']:.1f} cm, down {100 * g['dz']:.1f} cm, open {1000 * g['open']:.0f} mm"
    else:
        how = "no grasp" + ("" if h.get("found") or not h else f" (no handle found: {h.get('reason')})")
    return (
        f"width {1000 * task['width']:.0f} mm, height {1000 * task['height']:.0f} mm, "
        f"{'open' if task['container'] else 'closed'}, wall {'-' if task.get('wall') is None else '%.0f mm' % (1000 * task['wall'])} -> "
        + how
    )


def task_line(oid, cond, task, kind, cfg):
    if task.get("declined"):
        return f"| {oid} | {cond} | no asset: {task['reason']} |"
    if kind == "door":
        return (
            f"| {oid} | {cond} | hinge {'right' if task['hinge'] == 'right' else 'left'}, radius {100 * task['handle_to_hinge']:.1f} cm, "
            f"axis depth {100 * task['axis_depth']:.1f} cm, max {task['max_open_deg']:.0f} deg, axis off vertical {task['axis_tilt_deg']:.1f} deg |"
        )
    if kind == "drawer":
        return f"| {oid} | {cond} | pull direction off the face normal {task['tilt_deg']:.1f} deg, max travel {100 * task['max_travel']:.1f} cm |"
    return f"| {oid} | {cond} | {pick_text(task, pick_plan(cfg, task))} |"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--params", required=True, help="folder with the asset data (<id>__ours.json + .npz)")
    a.add_argument(
        "--objects", required=True, help='objects.json: {"objects": [{id, task, part_position, close_along, gt}, ...]}'
    )
    a.add_argument(
        "--rule",
        default=str(Path(__file__).resolve().parent / "grasp_rule.json"),
        help="grasp rule (pick section used by pick_plan; default: grasp_rule.json next to this file)",
    )
    a.add_argument("--out", required=True, help="output folder of the task files and tasks_table.md")
    a.add_argument(
        "--scaled",
        default=None,
        help="scale file of the ours_scaled condition (scaling.py): also write "
        "<id>__ours_scaled.json for the objects it lists (the asset scaled by k, everything else as for ours)",
    )
    a.add_argument(
        "--cross",
        default=None,
        help="cross file of the cross condition (cross_rule.py): also write "
        "<id>__cross.json for the objects it lists that have another object in their part group",
    )
    a.add_argument(
        "--partner-dir",
        nargs="+",
        default=None,
        help="folders holding the partner asset data files the cross file names (default: --params)",
    )
    a = a.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from nfrlib.params import AssetModel
    from nfrlib import register

    cfg = json.loads(Path(a.rule).read_text(encoding="utf-8"))
    objs = json.loads(Path(a.objects).read_text(encoding="utf-8"))["objects"]
    params = Path(a.params)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rule, rule_sha = {}, None
    if a.scaled:
        raw = Path(a.scaled).read_bytes()
        rule, rule_sha = {e["id"]: e for e in json.loads(raw.decode("utf-8"))["objects"]}, hashlib.sha256(
            raw
        ).hexdigest()
        print(f"ours_scaled rule {a.scaled} sha256 {rule_sha}")
    crule, cross_sha = {}, None
    if a.cross:
        raw = Path(a.cross).read_bytes()
        crule, cross_sha = {e["id"]: e for e in json.loads(raw.decode("utf-8"))["objects"]}, hashlib.sha256(
            raw
        ).hexdigest()
        print(f"cross rule {a.cross} sha256 {cross_sha}")
    man = {}
    if (params / "export_manifest.json").is_file():
        man = {o["id"]: o for o in json.loads((params / "export_manifest.json").read_text())["objects"]}
    rows = []
    for obj in objs:
        oid = obj["id"]
        f = params / f"{oid}__ours.json"
        crossed = None
        if oid in crule:
            crossed = cross_task(crule[oid], obj, register, AssetModel, cross_sha, a.partner_dir or [a.params])
            if crossed is not None:
                (out / f"{oid}__cross.json").write_text(json.dumps(crossed, indent=1), encoding="utf-8")
        if not f.is_file() and oid not in man:
            if crossed is None:
                print(f"{oid}: not in this export, no task file written")
                continue
            print(f"{oid}: not in this export, cross task file only")
            rows.append((obj, None, obj.get("gt") or {}, None, crossed))
            continue
        if not f.is_file():
            st = (man.get(oid, {}).get("conditions") or {}).get("ours") or {"status": "not exported"}
            task = dict(
                declined=True,
                reason=f"AffordCraft gave no asset ({st.get('status')}{', ' + str(st['failure']) if st.get('failure') else ''})",
            )
        else:
            model = AssetModel.load(f)
            src = model.doc.get("source") or {}
            task = make_task(model, obj, register)
            task["source"] = dict(
                kind="AffordCraft asset",
                candidate_id=src.get("candidate_id"),
                category=(src.get("grounding") or {}).get("category"),
            )
        (out / f"{oid}__ours.json").write_text(json.dumps(task, indent=1), encoding="utf-8")
        gt = obj.get("gt") or {}
        scaled = None
        e = rule.get(oid)
        if e is not None:
            if not e.get("delivered"):
                scaled = dict(declined=True, reason=task.get("reason") or "AffordCraft gave no asset")
            elif not f.is_file():
                raise SystemExit(f"{oid}: the rule file says delivered, but {f} is missing")
            else:
                m2 = AssetModel.load(f)
                k = scale_factor(e, m2)
                m2.asset_only_scale *= k
                scaled = make_task(m2, obj, register)
                scaled["source"] = dict(
                    task["source"],
                    scaled_to_measured=dict(
                        measured_max_m=e["measured_max_m"],
                        estimated_max_m=e["estimated_max_m"],
                        k=k,
                        rule_sha256=rule_sha,
                    ),
                )
            (out / f"{oid}__ours_scaled.json").write_text(json.dumps(scaled, indent=1), encoding="utf-8")
        rows.append((obj, task, gt, scaled, crossed))
    lines = ["| Object | Condition | Numbers |", "|---|---|---|"]
    for obj, task, gt, scaled, crossed in rows:
        oid = obj["id"]
        if task is None:  # own asset in another folder: only its cross file is made here
            lines.append(
                task_line(oid, "cross", crossed, obj["task"], cfg)[:-2]
                + f" (asset of {crossed['source']['partner']}) |"
            )
            continue
        lines.append(task_line(oid, "ours", task, obj["task"], cfg))
        if scaled is not None:
            lines.append(task_line(oid, "ours_scaled", scaled, obj["task"], cfg))
        if crossed is not None:
            lines.append(
                task_line(oid, "cross", crossed, obj["task"], cfg)[:-2]
                + f" (asset of {crossed['source']['partner']}) |"
            )
        elif oid in crule:
            lines.append(f"| {oid} | cross | no other object in its group: none |")
        if not gt or any(v is None for k, v in gt.items() if k != "wall" or gt.get("container")):
            lines.append(f"| {oid} | gt | not fully measured |")
        elif obj["task"] == "door":
            lines.append(
                f"| {oid} | gt | hinge {'right' if gt['hinge'] == 'right' else 'left'}, radius {100 * gt['handle_to_hinge']:.1f} cm, "
                f"axis depth {100 * gt['axis_depth']:.1f} cm, max {gt['max_open_deg']:.0f} deg |"
            )
        elif obj["task"] == "drawer":
            lines.append(f"| {oid} | gt | max travel {100 * gt['max_travel']:.1f} cm |")
        else:
            lines.append(f"| {oid} | gt | {pick_text(gt, pick_plan(cfg, gt))} |")
    lines = [s.replace("axis depth -0.0 cm", "axis depth 0.0 cm") for s in lines]
    (out / "tasks_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("->", out)


if __name__ == "__main__":
    main()
