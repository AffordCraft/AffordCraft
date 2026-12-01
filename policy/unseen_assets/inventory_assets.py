"""CPU inventory for the two policy studies (read-only on assets; writes JSON under <out_dir>).

pass_assets.json (unseen library assets): every physically passing asset of the full method in the per-case records given by
--source, in priority order (main campaign first; one row per library entry, the first use of an entry is the asset used).
gt_candidates.json (held-out objects): every PartNet-Mobility catalog entry with a door or drawer, a candidate held-out object.
Records joints (type, limits, axis and pivot in the asset frame), PartNet semantics, per-link and whole bounds.
usage (runtime python with pxr): inventory_assets.py <out_dir> --inputs <campaign inputs.json> --source LABEL=GLOB [--source ...]
"""

import argparse, json, os, sys, collections
from pathlib import Path
from pxr import Usd, UsdGeom, UsdPhysics, Gf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from study_paths import CATALOG, PARTNET

C = str(CATALOG)
D = str(PARTNET)
A = argparse.ArgumentParser()
A.add_argument("out")
A.add_argument("--inputs", required=True, help="input set of the main campaign (target_noun per input)")
A.add_argument(
    "--source",
    action="append",
    required=True,
    metavar="LABEL=GLOB",
    help="per-case records of full-method runs, in priority order",
)
a = A.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
noun = {r["input_id"]: r["target_noun"] for r in json.load(open(a.inputs))["inputs"]}
seen = {}
import glob

# full-method physical passes only, main campaign first: the first use of an entry is the asset used
SOURCES = [(lab, sorted(glob.glob(pat))) for lab, _, pat in (s.partition("=") for s in a.source)]
for campaign, paths in SOURCES:
    for path in paths:
        for l in open(path):
            r = json.loads(l)
            if r.get("physical_pass") is not True or not r.get("selected_asset"):
                continue
            a = r["selected_asset"]
            cid = str(a["candidate_id"])
            g = r.get("grounding") or {}
            if not os.path.exists(a["usd"]):
                continue
            u = dict(
                campaign=campaign,
                input_id=r["input_id"],
                noun=noun.get(r["input_id"]) or g.get("category_for_retrieval") or g.get("category"),
                usd=a["usd"],
                sha256=a["sha256"],
                support_role=a.get("support_role"),
                size_m=g.get("size_m"),
                size_confidence=g.get("size_confidence"),
                motion=g.get("motion_family"),
                part=g.get("operated_part"),
            )
            seen.setdefault(cid, []).append(u)
print("pass candidates", len(seen), flush=True)


def bounds(cache, prims):
    lo = [1e9] * 3
    hi = [-1e9] * 3
    for q in prims:
        rg = cache.ComputeWorldBound(q).ComputeAlignedRange()
        mn, mx = rg.GetMin(), rg.GetMax()
        lo = [min(x, y) for x, y in zip(lo, mn)]
        hi = [max(x, y) for x, y in zip(hi, mx)]
    return [lo, hi] if lo[0] < 1e8 else None


def describe(usd):
    stage = Usd.Stage.Open(usd)
    links = {}
    joints = []
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render], False, True)
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            vis = [q for q in Usd.PrimRange(p) if q.IsA(UsdGeom.Mesh) and q.GetName().startswith("visual")]
            col = [q for q in Usd.PrimRange(p) if q.IsA(UsdGeom.Mesh) and q.GetName().startswith("collision")]
            mm = UsdPhysics.MassAPI(p).GetMassAttr().Get()
            links[p.GetName()] = dict(
                path=str(p.GetPath()),
                visual=bounds(cache, vis),
                collision=bounds(cache, col),
                hulls=len(col),
                mass=None if mm is None else float(mm),
            )
        if p.IsA(UsdPhysics.Joint):
            j = UsdPhysics.Joint(p)
            t0 = j.GetBody0Rel().GetTargets()
            t1 = j.GetBody1Rel().GetTargets()
            kind = (
                "revolute"
                if p.IsA(UsdPhysics.RevoluteJoint)
                else (
                    "prismatic"
                    if p.IsA(UsdPhysics.PrismaticJoint)
                    else "fixed" if p.IsA(UsdPhysics.FixedJoint) else "other"
                )
            )
            lo = p.GetAttribute("physics:lowerLimit").Get()
            hi = p.GetAttribute("physics:upperLimit").Get()
            frame = None
            if kind in ("revolute", "prismatic") and t0:
                M0 = UsdGeom.Xformable(stage.GetPrimAtPath(t0[0])).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                T = Gf.Matrix4d(1.0)
                q = j.GetLocalRot0Attr().Get()
                T.SetRotate(Gf.Quatd(float(q.GetReal()), Gf.Vec3d(q.GetImaginary())))
                T.SetTranslateOnly(Gf.Vec3d(j.GetLocalPos0Attr().Get()))
                F = T * M0
                tok = str(p.GetAttribute("physics:axis").Get() or "X")
                v = Gf.Vec3d(1 if tok == "X" else 0, 1 if tok == "Y" else 0, 1 if tok == "Z" else 0)
                ax = F.TransformDir(v)
                pv = F.ExtractTranslation()
                frame = dict(axis=[float(x) for x in ax], pivot=[float(x) for x in pv])
            joints.append(
                dict(
                    name=p.GetName(),
                    type=kind,
                    body0=[str(x).split("/")[-1] for x in t0],
                    body1=[str(x).split("/")[-1] for x in t1],
                    lower=None if lo is None else float(lo),
                    upper=None if hi is None else float(hi),
                    frame=frame,
                )
            )
    allv = [l["visual"] for l in links.values() if l["visual"]]
    allc = [l["collision"] for l in links.values() if l["collision"]]

    def union(bs):
        return (
            [[min(b[0][k] for b in bs) for k in range(3)], [max(b[1][k] for b in bs) for k in range(3)]] if bs else None
        )

    return dict(links=links, joints=joints, bounds_visual=union(allv), bounds_collision=union(allc))


cat = {str(e["candidate_id"]): e for e in json.load(open(C))["entries"]}
rows = {}
for i, (cid, uses) in enumerate(sorted(seen.items())):
    u = uses[0]
    try:
        d = describe(u["usd"])
    except Exception as ex:
        rows[cid] = dict(error=repr(ex), uses=uses)
        continue
    m = json.load(open(os.path.dirname(u["usd"]) + "/asset_manifest.json"))
    e = cat.get(cid, {})
    sem = None
    p = f"{D}/{cid}/semantics.txt"
    if cid.isdigit() and os.path.exists(p):
        sem = [l.split() for l in open(p).read().strip().splitlines()]
    rows[cid] = dict(
        catalog_category=e.get("category"),
        motion_types=e.get("motion_types"),
        usd=u["usd"],
        sha256=u["sha256"],
        uniform_scale=m.get("uniform_scale"),
        initial_joint_positions=m.get("initial_joint_positions"),
        support_role=u["support_role"],
        semantics=sem,
        n_uses=len(uses),
        uses=[
            dict(
                campaign=x["campaign"],
                input_id=x["input_id"],
                noun=x["noun"],
                usd=x["usd"],
                size_m=x["size_m"],
                size_confidence=x["size_confidence"],
            )
            for x in uses[:12]
        ],
        **d,
    )
    if i % 25 == 0:
        print("pass", i, len(seen), cid, flush=True)
(out / "pass_assets.json").write_text(json.dumps(rows))
print("wrote pass assets", len(rows), flush=True)
# L: PartNet entries with door/drawer semantics; the URDF source is read later, no build here
gt = {}
for cid, e in cat.items():
    if not cid.isdigit():
        continue
    p = f"{D}/{cid}/semantics.txt"
    if not os.path.exists(p):
        continue
    sem = [l.split() for l in open(p).read().strip().splitlines()]
    door = [s[0] for s in sem if len(s) >= 3 and s[1] == "hinge" and s[2] in ("rotation_door", "door")]
    drawer = [s[0] for s in sem if len(s) >= 3 and s[1] == "slider" and s[2] == "drawer"]
    if not door and not drawer:
        continue
    bb = None
    try:
        bb = json.load(open(f"{D}/{cid}/bounding_box.json"))
    except Exception:
        pass
    gt[cid] = dict(
        category=e.get("category"),
        semantics=sem,
        door_links=door,
        drawer_links=drawer,
        body_count=e.get("body_count"),
        joint_count=e.get("joint_count"),
        preview=e["preview"]["path"],
        bounding_box=bb,
    )
(out / "gt_candidates.json").write_text(json.dumps(gt))
print(
    "wrote gt candidates", len(gt), collections.Counter(v["category"] for v in gt.values()).most_common(30), flush=True
)
print("DONE", flush=True)
