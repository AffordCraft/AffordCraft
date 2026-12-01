"""Held-out-object tables (CPU): the source assets of every held-out object, their asset error against the object, and the
policy task table.

Sources of one object: gt (the object itself), ours / ours_part (the method on the render, object removed from the library;
category-only / part-specified instruction; object and its near-duplicates removed), ours_t080 / ours_part_t080 (stricter
removal at similarity 0.8; same as the main run where that set does not change), rand1/rand2 (random same-category entries with
the object's mechanism, outside its near-duplicates, category median size), rand1def (rand1's entry at library units), rand1est /
rand1estp (rand1's entry at the size the method estimated from the photo in the category / part run: the main control,
control_entries.py) and, with --external, external methods: the adapted USD of the method's gate run when it passed the gate
(analysed by the unlabelled door/drawer rule of task_rules.py, whatever part names the method gives).
metrics: asset error, at each asset's own metric size, in the canonical frame where the asset's own operated part (part rule,
the object's task kind) faces the robot: per-axis extent |log ratio|, max-dimension relative error, operated-part width/height
|log ratio|, hinge side (doors), opening range error, operated-part offset from the body centre, number of movable joints.
tasks: one close task per source that has an operated part of the object's kind; every task of one object uses the object's
workcell scale f, so relative size errors of a source reach the robot; the instruction names the object's category. A source
identical to an earlier source of the same object (same entry, same extent) gets no task of its own (same_as).
usage (runtime python): source_tables.py metrics|tasks <set_dir> [--affordcraft ours=RUN_DIR,ours_part=RUN_DIR] [--external pact=GATE_DIR,...] [--out DIR]
"""

import argparse, json, math, os, statistics, subprocess, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "unseen_assets")]
from task_rules import (
    analyze_articulated,
    choose_part,
    articulated_scene,
    yaw_for,
    rotated_extent,
    yaw_vec,
    C,
    E,
    body_bounds,
)
from near_duplicates import sim
from study_paths import ROOT, CATALOG, PARTNET as D, RUNTIME_PYTHON as PYV, RESCALE_USDA as RESCALE

NOUN = {
    "StorageFurniture": "Cabinet",
    "Table": "Table",
    "Refrigerator": "Refrigerator",
    "Microwave": "Microwave",
    "Safe": "Safe",
    "WashingMachine": "Washing machine",
}
A = argparse.ArgumentParser()
A.add_argument("cmd")
A.add_argument("set_dir")
A.add_argument("--affordcraft", default="")
A.add_argument("--external", default="")
A.add_argument("--out", default="")
A.add_argument(
    "--policy-sources",
    default="gt,ours,ours_part,ours_t080,ours_part_t080,rand1,rand1def,rand1est,rand1estp,pact,physx_anything",
)
a = A.parse_args()
S = Path(a.set_dir).resolve()
G = json.load(open(S / "gt.json"))["gts"]


def semantics(cid):
    p = D / str(cid) / "semantics.txt"
    return [l.split() for l in p.read_text().strip().splitlines()] if p.exists() else None


def sources(g):
    """[(name, cid, usd, inventory row or None, note)]"""
    out = [("gt", g["cid"], g["usd"], json.load(open(S / "inventory" / f"gt_{g['cid']}.json")), None)]
    # --affordcraft name=run_dir[,name=run_dir]: one source per AffordCraft run (e.g. ours = category instruction, ours_part =
    # instruction naming the part); a bare run_dir means ours
    specs = [(n or "ours", rd) for n, _, rd in (x.rpartition("=") for x in a.affordcraft.split(",") if x)]
    rec = {}
    for name, rd in specs:
        rec[name] = None
        if (Path(rd) / "per_input.jsonl").exists():
            for l in open(Path(rd) / "per_input.jsonl"):
                r = json.loads(l)
                if r["input_id"] == "L_" + g["cid"]:
                    rec[name] = r
    for name, rd in specs:
        run = rec[name]
        note = None
        if run is None and name.endswith("_t080") and rec.get(name[:-5]) is not None:
            run = rec[name[:-5]]
            note = "same_exclusion_set"
        if run is None:
            out.append((name, None, None, None, "not_run"))
        elif run.get("physical_pass") is not True or not run.get("selected_asset"):
            out.append(
                (name, None, None, None, "no_physical_pass:" + str(run.get("failure_reason") or run.get("status")))
            )
        else:
            from usd_describe import describe

            sa = run["selected_asset"]
            r = describe(sa["usd"])
            r["semantics"] = semantics(sa["candidate_id"])
            out.append((name, str(sa["candidate_id"]), sa["usd"], r, note))
    k = 0
    for rb in g.get("random_builds", []):
        name = rb.get("name") or f"rand_{g['cid']}_{rb['cid']}"
        f = S / "inventory" / f"{name}.json"
        if name.startswith("randdef_"):
            src = "rand1def"
        else:
            k += 1
            src = f"rand{k}"
        out.append(
            (
                src,
                rb["cid"],
                rb.get("usd"),
                json.load(open(f)) if rb["exported"] and f.exists() else None,
                None if rb["exported"] else "build_failed",
            )
        )
    cf = S / "controls.json"
    if cf.exists():
        for p in json.load(open(cf)).get(g["cid"], []):
            f = S / "inventory" / f"{p['name']}.json"
            out.append(
                (
                    p["source"],
                    p["cid"],
                    p.get("usd"),
                    json.load(open(f)) if p.get("exported") and f.exists() else None,
                    None if p.get("exported") else "build_failed",
                )
            )
    # --external name=gate_dir[,name=gate_dir]: <gate_dir>/cases/L_<cid>/case_result.json of external_gate.py
    for name, _, gd in (x.partition("=") for x in a.external.split(",") if x):
        f = Path(gd) / "cases" / ("L_" + g["cid"]) / "case_result.json"
        ad = (json.load(open(f)).get("adapted") or {}) if f.exists() else None
        if ad is None:
            out.append((name, None, None, None, "not_run"))
        elif ad.get("physical_pass") is not True or not ad.get("usd"):
            out.append(
                (
                    name,
                    None,
                    None,
                    None,
                    "no_physical_pass:" + str(ad.get("reason") or ad.get("failure_reasons") or ad.get("status"))[:120],
                )
            )
        else:
            from usd_describe import describe

            r = describe(ad["usd"])
            r["semantics"] = None
            out.append((name, f"{name}:{g['cid']}", ad["usd"], r, None))
    return out


def canon(r, kind):
    p = choose_part(analyze_articulated(r, kind), kind)
    if p is None:
        return None
    yaw = yaw_for(p["front"])
    ext = rotated_extent(E(r["bounds_collision"]), yaw)
    mov = [j for j in r["joints"] if j["type"] in ("revolute", "prismatic")]
    children = {j["body1"][0] for j in mov if j["body1"]}
    bb = body_bounds(r, children) or r["bounds_collision"]
    bc = C(bb)
    off = yaw_vec(p["center"] - bc, yaw)
    side = float(np.sign(yaw_vec(p["pivot"] - p["center"], yaw)[1])) if kind == "close_door" else 0.0
    rng = abs(p["qo"] - p["qc"])
    ax = next((np.asarray(j["frame"]["axis"], float) for j in mov if j["name"] == p["joint"]), np.array([0, 0, 1.0]))
    ax = yaw_vec(ax / np.linalg.norm(ax), yaw)
    return dict(
        ext=ext,
        width=p["width"],
        height=p["height"],
        off=off,
        side=side,
        range=rng,
        n_mov=len(mov),
        joint=p["joint"],
        axis=ax,
    )


def lg(x, y):
    return abs(math.log(max(x, 1e-6) / max(y, 1e-6)))


if a.cmd == "metrics":
    rows = []
    for g in G:
        cg = canon(json.load(open(S / "inventory" / f"gt_{g['cid']}.json")), g["kind"])
        for name, cid, usd, r, note in sources(g):
            row = dict(
                gt=g["cid"],
                category=g["category"],
                kind=g["kind"],
                source=name,
                cid=cid,
                note=note,
                sim_to_gt=round(sim(g["cid"], cid), 4) if cid and sim(g["cid"], cid) is not None else None,
            )
            c = canon(r, g["kind"]) if r is not None else None
            row["has_part"] = c is not None
            if r is not None:
                e = E(r["bounds_collision"])
                eg = E(json.load(open(S / "inventory" / f"gt_{g['cid']}.json"))["bounds_collision"])
                row["maxdim_rel_err"] = round(abs(float(max(e)) / float(max(eg)) - 1), 4)
            if c is not None:
                row.update(
                    size_log_err=round(float(np.mean([lg(x, y) for x, y in zip(c["ext"], cg["ext"])])), 4),
                    part_width_log_err=round(lg(c["width"], cg["width"]), 4),
                    part_height_log_err=round(lg(c["height"], cg["height"]), 4),
                    part_offset_err_m=round(float(np.linalg.norm((c["off"] - cg["off"])[1:])), 4),
                    n_movable_diff=abs(c["n_mov"] - cg["n_mov"]),
                    axis_err_deg=round(math.degrees(math.acos(min(1.0, abs(float(c["axis"] @ cg["axis"]))))), 2),
                    range_err=round(abs(c["range"] - cg["range"]), 4),
                    range_unit="deg" if g["kind"] == "close_door" else "m",
                )
                if g["kind"] == "close_door":
                    row["hinge_side_match"] = bool(c["side"] == cg["side"])
            rows.append(row)
    out = Path(a.out or S / "asset_metrics")
    out.mkdir(parents=True, exist_ok=True)
    (out / "per_source.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    agg = {}
    for src in sorted({r["source"] for r in rows}):
        rs = [r for r in rows if r["source"] == src]
        hp = [r for r in rs if r["has_part"]]
        med = lambda k: round(statistics.median([r[k] for r in hp if k in r]), 4) if any(k in r for r in hp) else None
        doors = [r for r in hp if "hinge_side_match" in r]
        agg[src] = dict(
            n=len(rs),
            has_part=len(hp),
            maxdim_rel_err=(
                round(statistics.median([r["maxdim_rel_err"] for r in rs if "maxdim_rel_err" in r]), 4)
                if any("maxdim_rel_err" in r for r in rs)
                else None
            ),
            size_log_err=med("size_log_err"),
            part_width_log_err=med("part_width_log_err"),
            part_height_log_err=med("part_height_log_err"),
            part_offset_err_m=med("part_offset_err_m"),
            door_range_err_deg=round(statistics.median([r["range_err"] for r in doors]), 2) if doors else None,
            axis_err_deg=med("axis_err_deg"),
            drawer_range_err_m=(
                round(statistics.median([r["range_err"] for r in hp if r["kind"] == "close_drawer"]), 4)
                if any(r["kind"] == "close_drawer" for r in hp)
                else None
            ),
            hinge_side_match=f"{sum(r['hinge_side_match'] for r in doors)}/{len(doors)}",
            sim_to_gt_median=(
                round(statistics.median([r["sim_to_gt"] for r in rs if r.get("sim_to_gt") is not None]), 4)
                if any(r.get("sim_to_gt") is not None for r in rs)
                else None
            ),
        )
    # share of same-category library entries that carry the GT's mechanism: the random draws are restricted to those entries, so
    # the success of "any same-category entry" = this share x the success of the restricted draw
    cat = json.load(open(CATALOG))["entries"]
    gtc = json.load(open(ROOT / "pools/gt_candidates.json"))
    share = {}
    for c in sorted({g["category"] for g in G}):
        ids = [str(e["candidate_id"]) for e in cat if e.get("category") == c]
        share[c] = dict(
            entries=len(ids),
            with_door=sum(bool(gtc.get(i, {}).get("door_links")) for i in ids),
            with_drawer=sum(bool(gtc.get(i, {}).get("drawer_links")) for i in ids),
        )
    agg["_mechanism_share"] = share
    (out / "summary.json").write_text(json.dumps(agg, indent=1))
    print(json.dumps(agg, indent=1))
elif a.cmd == "tasks":
    out = Path(a.out or S / "tasks")
    (out / "baked").mkdir(parents=True, exist_ok=True)
    scenes = {}
    art = {}
    meta = {}
    for g in G:
        f = g["f_workcell"]
        noun = NOUN.get(g["category"], g["category"])
        seen = {}
        for name, cid, usd, r, note in sources(g):
            if name not in a.policy_sources.split(","):
                continue
            tid = f"L{g['cid']}_{name}"
            p = choose_part(analyze_articulated(r, g["kind"]), g["kind"]) if r is not None else None
            meta[tid] = dict(gt=g["cid"], source=name, cid=cid, kind=g["kind"], f=f, note=note, has_task=p is not None)
            if p is None:
                continue
            sig = (cid, tuple(np.round(E(r["bounds_collision"]), 3).tolist()))
            if sig in seen:
                meta[tid].update(has_task=False, same_as=seen[sig])
                continue
            seen[sig] = tid
            dst = out / "baked" / (tid + ".usda")
            scenes[tid], art[tid] = articulated_scene(tid, g["kind"], cid, r, p, f, yaw_for(p["front"]), noun, str(dst))
            meta[tid].update(joint=p["joint"], src=usd)
            if not dst.exists():
                q = subprocess.run([PYV, RESCALE, usd, str(f), str(dst)], capture_output=True, text=True)
                if q.returncode:
                    print("bake failed", tid, q.stderr[-300:], flush=True)
    (out / "tasks.json").write_text(json.dumps(dict(scenes=scenes, articulated=art, rigid={}), indent=0))
    (out / "task_meta.json").write_text(json.dumps(meta, indent=1))
    print(
        json.dumps(
            dict(
                tasks=len(scenes),
                same_as={t: m["same_as"] for t, m in meta.items() if m.get("same_as")},
                without_task=[t for t, m in meta.items() if not m["has_task"] and not m.get("same_as")],
            )
        )
    )
