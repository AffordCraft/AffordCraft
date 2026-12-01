"""Inventory of one AffordCraft-format USD asset: rigid links (visual/collision bounds, hull count, mass), joints (type, limits,
axis and pivot in the asset frame) and whole-asset bounds. Read-only."""

from pxr import Usd, UsdGeom, UsdPhysics, Gf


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
