"""Actuation test, stage 1: joint actuation of accepted assets in the gate's simulator.

Each job is a USD that passed the physical gate. The stage is opened as scripts/physics_worker.py opens it (Isaac Sim
5.1, edits only in the session layer, the asset's own floor, physics scene and support role, dt = 1/120 s). After a 1 s
settle, every enabled revolute or prismatic joint with finite limits (continuous revolute: +/-90 deg around the delivered
angle) is driven, one joint at a time, to its upper limit, then to its lower limit, then back, while every other movable
joint holds its position. Drives are PhysX acceleration-type position drives (inertia-invariant, so the same gains serve
a 20 g key and a 20 kg door) plus gravity-compensating joint forces; targets ramp at 120 deg/s or 0.3 m/s with a 0.5 s
hold at each end. At most --max-joints joints per asset are driven (largest moving part first); the joints a job lists
in ref_joints (the joints of the reference part) are always driven, and the poses of up to three of them are
recorded for rendering, besides those of the first --render-joints driven joints.

Recorded per joint: reached positions and the swept fraction of the limit range, base drift, motion of the other joints,
finite state and speeds, contacts of the moving subtree with the rest of the asset and with the floor, and the deepest new
interpenetration between the moving subtree and the rest of the asset along the stroke. PhysX never collides an
articulation link with its parent, so a part that sweeps through its own body moves freely in simulation; the geometric
check (point-in-convex-hull on the collision hulls, against the rest-state baseline) is what catches it.

Writes only under --output and --scratch. Never modifies the input USD (sha256 checked before and after).
--gpu is Kit's active GPU, --physics-gpu the CUDA device of PhysX (default: --gpu), --kit-arg an extra Kit setting.
--worker k --workers n: this process takes every n-th job starting at k (results_w<k>.jsonl)."""

import argparse, hashlib, json, math, subprocess, sys, time, traceback
from pathlib import Path

DT = 1.0 / 120.0
SETTLE_S = 1.0
PRE_S = 0.25
HOLD_S = 0.5
RAMP_MIN_S = 0.25
RAMP_MAX_S = 6.0  # longer strokes (prismatic ranges beyond 1.8 m) ramp faster instead of longer
V_REV = math.radians(120.0)
V_PRI = 0.30
OMEGA = 60.0  # rad/s natural frequency, critically damped (holds a 5 cm lever against gravity within 3 deg)
K_ACC, D_ACC = OMEGA**2, 2 * OMEGA
CONT_HALF = math.pi / 2
MIN_RANGE = {"revolute": math.radians(0.5), "prismatic": 0.0005}
ASSET_WALL_LIMIT_S = 900.0
MAX_PTS = 3000
RAMP_FRACS = (0.25, 0.5, 0.75)

a = argparse.ArgumentParser()
a.add_argument("--jobs", required=True)
a.add_argument("--output", required=True)
a.add_argument("--scratch", required=True)
a.add_argument("--gpu", type=int, required=True, help="Kit's active GPU")
a.add_argument("--worker", type=int, default=0)
a.add_argument("--workers", type=int, default=1)
a.add_argument("--max-joints", type=int, default=32)
a.add_argument("--render-joints", type=int, default=4)
a.add_argument("--limit", type=int, default=0)
a.add_argument("--physics-gpu", type=int, default=None, help="CUDA device of PhysX (default: --gpu)")
a.add_argument("--kit-arg", action="append", default=[], help="extra Kit setting, written as --kit-arg=--/path=value")
args = a.parse_args()
OUT = Path(args.output)
(OUT / "assets").mkdir(parents=True, exist_ok=True)
(OUT / "inflight").mkdir(exist_ok=True)
SCR = Path(args.scratch) / f"w{args.worker}"
SCR.mkdir(parents=True, exist_ok=True)
RES = OUT / f"results_w{args.worker}.jsonl"


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def key(j):
    return f"{j['method']}__{j['source_id']}"


def append(rec):
    with open(RES, "a") as f:
        f.write(json.dumps(rec) + "\n")


done = set()
for f in OUT.glob("results_w*.jsonl"):
    for line in open(f):
        if line.strip():
            r = json.loads(line)
            done.add(f"{r['method']}__{r['source_id']}")
jobs = [json.loads(l) for l in open(args.jobs) if l.strip()]
mine = [j for i, j in enumerate(jobs) if i % args.workers == args.worker and key(j) not in done]
if args.limit:
    mine = mine[: args.limit]
todo = []
for j in mine:
    mk = OUT / "inflight" / (key(j) + ".json")
    att = json.loads(mk.read_text())["attempts"] if mk.exists() else 0
    if att >= 2:
        append(
            dict(
                method=j["method"],
                source_id=j["source_id"],
                condition=j.get("condition"),
                status="process_crash",
                attempts=att,
            )
        )
        mk.unlink()
        continue
    todo.append(j)
print(json.dumps(dict(worker=args.worker, jobs=len(jobs), mine=len(mine), todo=len(todo), done=len(done))), flush=True)
if not todo:
    sys.exit(0)

from isaacsim import SimulationApp

app = SimulationApp(
    {
        "headless": True,
        "hide_ui": True,
        "width": 640,
        "height": 480,
        "multi_gpu": False,
        "max_gpu_count": 1,
        "active_gpu": args.gpu,
        "physics_gpu": args.gpu if args.physics_gpu is None else args.physics_gpu,
        "fast_shutdown": True,
        **({"extra_args": args.kit_arg} if args.kit_arg else {}),
    }
)
import numpy as np
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.prims import Articulation
from isaacsim.core.utils.stage import open_stage, is_stage_loading
from omni.physx import get_physx_simulation_interface
from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, PhysicsSchemaTools
from scipy.spatial import ConvexHull


def wmat(prim):
    return np.array(omni.usd.get_world_transform_matrix(prim), dtype=float).T


def rot_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def under(path, roots):
    return any(path == r or path.startswith(r + "/") for r in roots)


def corners(lo, hi):
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


class Geometry:
    """Collision hulls of every body in its own frame (PhysX approximates each collision mesh by its convex hull)."""

    def __init__(self, bodies):
        self.eqs, self.pts, self.box, self.vis = {}, {}, {}, {}
        for bp, prim in bodies.items():
            Mb = np.linalg.inv(wmat(prim))
            hulls = []
            pts = []
            vis = []
            for q in Usd.PrimRange(prim):
                if q != prim and q.HasAPI(UsdPhysics.RigidBodyAPI):
                    continue
                if not q.IsA(UsdGeom.Mesh):
                    continue
                P = np.asarray(UsdGeom.Mesh(q).GetPointsAttr().Get() or [], dtype=float)
                if len(P) == 0:
                    continue
                T = Mb @ wmat(q)
                L = P @ T[:3, :3].T + T[:3, 3]
                if (
                    q.HasAPI(UsdPhysics.CollisionAPI)
                    and UsdPhysics.CollisionAPI(q).GetCollisionEnabledAttr().Get() is not False
                ):
                    if len(L) < 4:
                        continue
                    try:
                        h = ConvexHull(L)
                    except Exception:
                        try:
                            h = ConvexHull(L, qhull_options="QJ")
                        except Exception:
                            continue
                    V = L[h.vertices]
                    hulls.append((h.equations.copy(), V.min(0), V.max(0)))
                    pts.append(V)
                    pts.append(L[h.simplices].mean(1))
                elif q.GetName().startswith("visual") or str(UsdGeom.Imageable(q).GetPurposeAttr().Get()) == "render":
                    vis.append(L)
            self.eqs[bp] = hulls
            P = np.concatenate(pts) if pts else np.zeros((0, 3))
            if len(P) > MAX_PTS:
                P = P[np.linspace(0, len(P) - 1, MAX_PTS).astype(int)]
            self.pts[bp] = P
            self.box[bp] = (
                (np.min([lo for _, lo, _ in hulls], 0), np.max([hi for _, _, hi in hulls], 0)) if hulls else None
            )
            V = np.concatenate(vis) if vis else None
            self.vis[bp] = (V.min(0), V.max(0)) if V is not None and len(V) else self.box[bp]

    def aabb(self, bp, T):
        b = self.box[bp]
        if b is None:
            return None
        w = corners(*b) @ T[:3, :3].T + T[:3, 3]
        return w.min(0), w.max(0)

    def vis_world(self, bps, poses):
        lo = np.full(3, np.inf)
        hi = np.full(3, -np.inf)
        for bp in bps:
            b = self.vis.get(bp)
            if b is None:
                continue
            T = poses[bp]
            w = corners(*b) @ T[:3, :3].T + T[:3, 3]
            lo = np.minimum(lo, w.min(0))
            hi = np.maximum(hi, w.max(0))
        return lo, hi

    def depth_in(self, a_, b_, poses):
        P = self.pts[a_]
        if not len(P) or not self.eqs[b_]:
            return 0.0
        rel = np.linalg.inv(poses[b_]) @ poses[a_]
        Q = P @ rel[:3, :3].T + rel[:3, 3]
        best = 0.0
        for eq, lo, hi in self.eqs[b_]:
            m = np.all((Q >= lo - 1e-9) & (Q <= hi + 1e-9), axis=1)
            if not m.any():
                continue
            s = Q[m] @ eq[:, :3].T + eq[:, 3]
            mx = s.max(1)
            ins = mx < 0
            if ins.any():
                best = max(best, float((-mx[ins]).max()))
        return best

    def set_depth(self, S, T, poses):
        best, pair = 0.0, None
        boxes = {b: self.aabb(b, poses[b]) for b in list(S) + list(T)}
        for x in S:
            bx = boxes[x]
            if bx is None:
                continue
            for y in T:
                by = boxes[y]
                if by is None or np.any(bx[1] < by[0]) or np.any(by[1] < bx[0]):
                    continue
                d = max(self.depth_in(x, y, poses), self.depth_in(y, x, poses))
                if d > best:
                    best, pair = d, (x, y)
        return best, pair


contacts = {"on": False, "moving": set(), "self": 0, "floor": 0, "touched": set(), "bodies": set(), "floors": set()}


def on_contacts(headers, data):
    if not contacts["on"]:
        return
    mv_set, bd, fl = contacts["moving"], contacts["bodies"], contacts["floors"]
    for h in headers:
        a0 = str(PhysicsSchemaTools.intToSdfPath(h.actor0))
        a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor1))
        m0, m1 = a0 in mv_set, a1 in mv_set
        if m0 == m1:
            continue
        other = a1 if m0 else a0
        if other in fl:
            contacts["floor"] += 1
        elif other in bd:
            contacts["self"] += 1
            contacts["touched"].add(other.rsplit("/", 1)[-1])


def run_job(job, t0):
    rec = dict(
        method=job["method"],
        source_id=job["source_id"],
        condition=job.get("condition"),
        category=job.get("category"),
        support_role_job=job.get("support_role"),
        usd=job["usd"],
        sha256_expected=job.get("sha256"),
    )
    src = Path(job["usd"])
    usd = src
    tmp = None
    if src.suffix == ".zst":
        tmp = SCR / (job["source_id"] + ".usda")
        subprocess.run(["zstd", "-q", "-d", "-f", str(src), "-o", str(tmp)], check=True)
        usd = tmp
    before = sha_file(usd)
    rec["sha256_opened"] = before
    rec["sha_ok"] = before == job.get("sha256")
    try:
        return run_stage(job, t0, rec, usd)
    finally:
        if tmp is not None:
            try:
                tmp.unlink()
            except Exception:
                pass
        else:
            rec["sha_unchanged"] = sha_file(usd) == before


def discover(stage):
    floors = [str(p.GetPath()) for p in stage.Traverse() if p.GetAttribute("affordcraft:supportSurface").Get() is True]
    bodies = {
        str(p.GetPath()): p
        for p in stage.Traverse()
        if p.HasAPI(UsdPhysics.RigidBodyAPI) and not under(str(p.GetPath()), floors)
    }
    roots = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    joints = []
    for p in stage.Traverse():
        if not p.IsA(UsdPhysics.Joint):
            continue
        J = UsdPhysics.Joint(p)
        t0_ = J.GetBody0Rel().GetTargets()
        t1_ = J.GetBody1Rel().GetTargets()
        kind = (
            "revolute"
            if p.IsA(UsdPhysics.RevoluteJoint)
            else (
                "prismatic"
                if p.IsA(UsdPhysics.PrismaticJoint)
                else (
                    "fixed"
                    if p.IsA(UsdPhysics.FixedJoint)
                    else "spherical" if p.IsA(UsdPhysics.SphericalJoint) else p.GetTypeName()
                )
            )
        )
        lo = p.GetAttribute("physics:lowerLimit").Get() if p.HasAttribute("physics:lowerLimit") else None
        hi = p.GetAttribute("physics:upperLimit").Get() if p.HasAttribute("physics:upperLimit") else None
        joints.append(
            dict(
                prim=p,
                name=p.GetName(),
                path=str(p.GetPath()),
                kind=kind,
                b0=str(t0_[0]) if t0_ else None,
                b1=str(t1_[0]) if t1_ else None,
                enabled=J.GetJointEnabledAttr().Get() is not False,
                lo=lo,
                hi=hi,
                continuous=p.GetAttribute("affordcraft:continuous").Get() is True,
            )
        )
    children = {}
    for j in joints:
        if j["enabled"] and j["b0"] and j["b1"]:
            children.setdefault(j["b0"], []).append(j["b1"])

    def subtree(j):
        seen = {j["b1"]}
        todo_ = [j["b1"]]
        while todo_:
            x = todo_.pop()
            for c in children.get(x, []):
                if c not in seen and c != j["b0"]:
                    seen.add(c)
                    todo_.append(c)
        return sorted(s for s in seen if s in bodies)

    movable, untested = [], []
    for j in joints:
        if j["kind"] == "fixed":
            continue
        if j["kind"] not in ("revolute", "prismatic"):
            untested.append(dict(name=j["name"], kind=j["kind"], reason="not_revolute_or_prismatic"))
            continue
        if not j["enabled"] or not j["b1"] or j["b1"] not in bodies:
            untested.append(dict(name=j["name"], kind=j["kind"], reason="disabled_or_no_child_body"))
            continue
        fin = (
            j["lo"] is not None
            and j["hi"] is not None
            and math.isfinite(j["lo"])
            and math.isfinite(j["hi"])
            and j["lo"] < j["hi"]
        )
        if not fin and j["kind"] != "revolute":
            untested.append(dict(name=j["name"], kind=j["kind"], reason="no_finite_limits"))
            continue
        j["over_360"] = bool(fin and j["kind"] == "revolute" and j["hi"] - j["lo"] > 360.0)
        if fin and j["over_360"]:
            fin = (
                False  # a revolute range beyond one turn is tested like a continuous joint: +/-90 deg around the start
            )
        if fin:
            j["lo_s"] = math.radians(j["lo"]) if j["kind"] == "revolute" else float(j["lo"])
            j["hi_s"] = math.radians(j["hi"]) if j["kind"] == "revolute" else float(j["hi"])
        j.update(finite=fin, sub=subtree(j))
        movable.append(j)
    return floors, bodies, roots, joints, movable, untested


def run_stage(job, t0, rec, usd):
    if not open_stage(str(usd)):
        raise RuntimeError("stage_open_failed")
    for _ in range(800):
        app.update()
        if not is_stage_loading():
            break
    tm = rec.setdefault("timing", {})
    tm["load_s"] = round(time.time() - t0, 2)
    print(json.dumps(dict(phase="loaded", t=tm["load_s"])), flush=True)
    stage = omni.usd.get_context().get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    floors, bodies, roots, joints, movable, untested = discover(stage)
    rec.update(
        n_bodies=len(bodies),
        n_joints=len(joints),
        n_movable=len(movable),
        articulation_roots=[str(r.GetPath()) for r in roots],
        joint_kinds=sorted({j["kind"] for j in joints}),
        untested_joints=untested[:20],
        n_untested=len(untested),
    )
    if not movable:
        rec["status"] = "no_testable_joint"
        return rec, None
    if not roots:
        rec["status"] = "no_articulation_root"
        return rec, None
    tg = time.time()
    geo = Geometry(bodies)
    tm["hulls_s"] = round(time.time() - tg, 2)
    rest_mats = {bp: wmat(p) for bp, p in bodies.items()}
    for j in movable:
        lo, hi = geo.vis_world(j["sub"], rest_mats)
        ok = bool(np.all(np.isfinite(lo)))
        j["size"] = float(np.linalg.norm(hi - lo)) if ok else 0.0
        j["vol"] = float(np.prod(np.maximum(hi - lo, 1e-6))) if ok else 0.0
    order = sorted(movable, key=lambda j: (-j["vol"], j["path"]))
    ref = set(job.get("ref_joints") or [])  # joints of the reference part: always tested and rendered
    tested = order[: args.max_joints] + [j for j in order[args.max_joints :] if j["name"] in ref]
    rec["n_tested"] = len(tested)
    rec["n_capped"] = len(order) - len(tested)
    if ref:
        rec["ref_joints"] = sorted(ref)
        rec["ref_joints_missing"] = sorted(ref - {j["name"] for j in movable})
    moving_union = set(b for j in movable for b in j["sub"])
    base = [bp for bp in bodies if bp not in moving_union] or [
        bp for bp in bodies if not any(bp == j["b1"] for j in joints)
    ]
    rec["base_bodies"] = [b.split("/")[-1] for b in base][:10]
    # drives on every movable joint: the tested one follows a ramped target, the others hold their settled position
    for j in movable:
        kind = "angular" if j["kind"] == "revolute" else "linear"
        d = UsdPhysics.DriveAPI.Apply(j["prim"], kind)
        d.CreateTypeAttr().Set("acceleration")
        sc = math.pi / 180.0 if kind == "angular" else 1.0
        d.CreateStiffnessAttr().Set(float(K_ACC * sc))
        d.CreateDampingAttr().Set(float(D_ACC * sc))
        d.CreateTargetPositionAttr().Set(0.0)
    for bp, p in bodies.items():
        PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr().Set(0.0)
    contacts["floors_all"] = floors
    world = World(physics_dt=DT, rendering_dt=1 / 30, stage_units_in_meters=1.0)
    sub = get_physx_simulation_interface().subscribe_contact_report_events(on_contacts)
    try:
        view = world.scene.add(
            Articulation(prim_paths_expr=str(roots[0].GetPath()), name="stage1_asset", reset_xform_properties=False)
        )
        tr = time.time()
        world.reset()
        world.play()
        tm["reset_s"] = round(time.time() - tr, 2)
        names = list(view.dof_names)
        idx = {n: i for i, n in enumerate(names)}
        missing = [j["name"] for j in movable if j["name"] not in idx]
        if missing:
            rec["dof_names_missing"] = missing[:10]
        movable_v = [j for j in movable if j["name"] in idx]
        tested = [j for j in tested if j["name"] in idx]
        state = {"steps": 0, "vmax": 0.0, "finite": True, "gc": True}
        nd = len(names)

        def gcomp():
            # joint forces that cancel gravity at the current pose (PhysX generalized gravity forces), re-applied every step,
            # so that the drive error measures obstruction, not the weight of the part (a gravity-compensated position controller)
            if not state["gc"]:
                return
            try:
                g = np.asarray(view._physics_view.get_gravity_compensation_forces(), dtype=float).reshape(1, -1)
                if "gc_shape" not in rec:
                    rec["gc_shape"] = [int(x) for x in g.shape]
                    rec["gc_dofs"] = nd
                if g.shape[1] == nd + 6:
                    g = g[:, 6:]
                elif g.shape[1] != nd:
                    state["gc"] = False
                    rec["gc_error"] = f"shape {g.shape} vs {nd} dofs"
                    return
                view.set_joint_efforts(g)
            except Exception as ex:
                state["gc"] = False
                rec["gc_error"] = repr(ex)[:200]

        def qnow():
            return np.asarray(view.get_joint_positions(), dtype=float).reshape(-1)

        def poses():
            return {bp: wmat(p) for bp, p in bodies.items()}

        def step(n):
            for i in range(n):
                gcomp()
                world.step(render=False)
                state["steps"] += 1
                if i % 4 == 3 or i == n - 1:
                    v = np.asarray(view.get_joint_velocities(), dtype=float).reshape(-1)
                    if not np.all(np.isfinite(v)):
                        state["finite"] = False
                        return False
                    state["vmax"] = max(state["vmax"], float(np.abs(v).max()) if len(v) else 0.0)
                if time.time() - t0 > ASSET_WALL_LIMIT_S:
                    raise TimeoutError("asset_wall_limit")
            return True

        targets = qnow().copy()
        view.set_joint_position_targets(targets[None, :])
        ts = time.time()
        step(int(round(SETTLE_S / DT)))
        tm["settle_s"] = round(time.time() - ts, 2)
        rest = poses()
        targets = qnow().copy()
        view.set_joint_position_targets(targets[None, :])
        lo_, hi_ = geo.vis_world(list(bodies), rest)
        diag = float(np.linalg.norm(hi_ - lo_)) if np.all(np.isfinite(lo_)) else 1.0
        settle_drift = max((float(np.linalg.norm(rest[b][:3, 3] - rest_mats[b][:3, 3])) for b in base), default=0.0)
        rec.update(
            settle_steps=state["steps"],
            settle_base_drift_m=settle_drift,
            asset_diag_m=diag,
            settle_finite=state["finite"],
        )
        render_states = {"rest": {b.split("/")[-1]: np.round(rest[b][:3, :4], 5).reshape(-1).tolist() for b in bodies}}
        render_ref = [j for j in tested if j["name"] in ref][:3]
        render_set = {j["path"] for j in tested[: args.render_joints]} | {j["path"] for j in render_ref}
        out_joints = []
        timed_out = False
        for j in tested:
            try:
                jr = stroke_joint(
                    j,
                    idx,
                    bodies,
                    base,
                    geo,
                    rest,
                    diag,
                    targets,
                    view,
                    state,
                    step,
                    qnow,
                    poses,
                    render_set,
                    render_states,
                )
            except TimeoutError:
                contacts["on"] = False
                timed_out = True
                out_joints.append(dict(joint=j["name"], type=j["kind"], status="timeout"))
                break
            out_joints.append(jr)
            if not jr.get("finite", True):
                break
        rec["joints"] = out_joints
        rec["steps"] = state["steps"]
        rec["status"] = (
            "timeout"
            if timed_out
            else (
                "ok"
                if out_joints and all(x.get("status") in ("ok", "degenerate_range") for x in out_joints)
                else ("unstable" if out_joints else "no_joint_result")
            )
        )
        rec["main_joint"] = max(movable_v, key=lambda j: (j["vol"], j["path"]))["name"] if movable_v else None
        extra = dict(
            render_states=render_states,
            floors=floors,
            body_paths=list(bodies),
            render_ref=[j["name"] for j in render_ref],
            joint_meta={
                j["name"]: dict(
                    path=j["path"],
                    kind=j["kind"],
                    sub=[b.split("/")[-1] for b in j["sub"]],
                    lower=j["lo"],
                    upper=j["hi"],
                    size=j["size"],
                )
                for j in movable
            },
        )
        return rec, extra
    finally:
        contacts["on"] = False
        try:
            sub.unsubscribe()
        except Exception:
            pass
        try:
            world.stop()
            world.clear()
        except Exception:
            pass
        World.clear_instance()


def stroke_joint(
    j, idx, bodies, base, geo, rest, diag, targets, view, state, step, qnow, poses, render_set, render_states
):
    tj = time.time()
    ji = idx[j["name"]]
    sub_ = j["sub"]
    others = [b for b in bodies if b not in sub_]
    print(
        json.dumps(dict(phase="stroke", joint=j["name"], kind=j["kind"], lo=j["lo"], hi=j["hi"], finite=j["finite"])),
        flush=True,
    )
    qs = qnow()
    start = float(qs[ji])
    lo_s, hi_s = (j["lo_s"], j["hi_s"]) if j["finite"] else (start - CONT_HALF, start + CONT_HALF)
    rng = hi_s - lo_s
    jr = dict(
        joint=j["name"],
        type=j["kind"],
        continuous=not j["finite"],
        over_360=j.get("over_360", False),
        lower=j["lo"],
        upper=j["hi"],
        range=rng,
        start=start,
        moving_bodies=len(sub_),
        moving_size_m=j["size"],
    )
    if rng < MIN_RANGE[j["kind"]]:
        jr["status"] = "degenerate_range"
        return jr
    speed = V_REV if j["kind"] == "revolute" else V_PRI
    pre = poses()
    qref = qs.copy()
    contacts.update(
        on=True,
        moving=set(sub_),
        self=0,
        floor=0,
        touched=set(),
        bodies=set(bodies),
        floors=set(contacts["floors_all"]),
    )
    acc = dict(base_tr=0.0, base_rot=0.0, mov_tr=0.0, mov_rot=0.0, other=0.0, lo=start, hi=start)
    states = []
    mids = {}
    vkeep = state["vmax"]
    state["vmax"] = 0.0

    def observe(tag):
        P = poses()
        q = qnow()
        for b in base:
            acc["base_tr"] = max(acc["base_tr"], float(np.linalg.norm(P[b][:3, 3] - pre[b][:3, 3])))
            acc["base_rot"] = max(acc["base_rot"], rot_deg(pre[b][:3, :3], P[b][:3, :3]))
        for b in sub_:
            acc["mov_tr"] = max(acc["mov_tr"], float(np.linalg.norm(P[b][:3, 3] - pre[b][:3, 3])))
            acc["mov_rot"] = max(acc["mov_rot"], rot_deg(pre[b][:3, :3], P[b][:3, :3]))
        od = [abs(q[k] - qref[k]) for k in range(len(q)) if k != ji]
        acc["other"] = max([acc["other"]] + od)
        states.append((tag, P))
        return P, q

    def ramp(goal, tag):
        cur = float(targets[ji])
        n = max(1, int(round(min(RAMP_MAX_S, max(RAMP_MIN_S, abs(goal - cur) / speed)) / DT)))
        marks = {max(1, int(round(f * n))): f for f in RAMP_FRACS}
        for i in range(1, n + 1):
            targets[ji] = cur + (goal - cur) * i / n
            view.set_joint_position_targets(targets[None, :])
            if not step(1):
                return False
            q = float(qnow()[ji])
            acc["lo"] = min(acc["lo"], q)
            acc["hi"] = max(acc["hi"], q)
            if i in marks:
                P, _ = observe(f"{tag}_{int(marks[i] * 100)}")
                if marks[i] == 0.5:
                    mids[tag] = P
        return True

    def hold(tag):
        if not step(int(round(HOLD_S / DT))):
            return None
        P, q = observe(tag + "_end")
        return P, float(q[ji])

    up = dn = None
    if step(int(round(PRE_S / DT))) and ramp(hi_s, "up"):
        up = hold("up")
    if up is not None and ramp(lo_s, "down"):
        dn = hold("down")
    if dn is not None:
        ramp(start, "back")
        step(int(round(PRE_S / DT)))
    contacts["on"] = False
    finite = state["finite"] and up is not None and dn is not None
    q_up = up[1] if up else None
    q_dn = dn[1] if dn else None
    jr.update(
        finite=finite,
        q_up=q_up,
        q_down=q_dn,
        reached_min=acc["lo"],
        reached_max=acc["hi"],
        reach_up=(q_up - lo_s) / rng if q_up is not None else None,
        reach_down=(hi_s - q_dn) / rng if q_dn is not None else None,
        sweep_fraction=(q_up - q_dn) / rng if finite else None,
        swept=(q_up - q_dn) if finite else None,
        base_drift_m=acc["base_tr"],
        base_drift_deg=acc["base_rot"],
        moving_side_drift_m=acc["mov_tr"],
        moving_side_drift_deg=acc["mov_rot"],
        grounded_drift_m=min(acc["base_tr"], acc["mov_tr"]),
        grounded_drift_deg=min(acc["base_rot"], acc["mov_rot"]),
        gravity_compensated=state["gc"],
        other_joint_max_disp=acc["other"],
        max_joint_speed=state["vmax"],
        self_contacts=contacts["self"],
        floor_contacts=contacts["floor"],
        touched=sorted(contacts["touched"])[:8],
    )
    state["vmax"] = max(state["vmax"], vkeep)
    jr["exploded"] = bool(
        (not finite)
        or any(float(np.linalg.norm(P[b][:3, 3] - rest[b][:3, 3])) > 5 * diag + 1.0 for _, P in states for b in bodies)
    )
    jr["sim_s"] = round(time.time() - tj, 2)
    ti = time.time()
    try:
        d_rest, _ = geo.set_depth(sub_, others, rest)
        worst, wpair, wtag = 0.0, None, None
        for tag, P in states:
            d, pr = geo.set_depth(sub_, others, P)
            if d > worst:
                worst, wpair, wtag = d, pr, tag
        jr.update(
            interference_rest_m=d_rest,
            interference_max_m=worst,
            interference_new_m=max(0.0, worst - d_rest),
            interference_at=wtag,
            interference_pair=[x.split("/")[-1] for x in wpair] if wpair else None,
        )
    except Exception as ex:
        jr["interference_error"] = repr(ex)[:200]
    if j["path"] in render_set and up and dn:
        for tag, P in (
            ("up_mid", mids.get("up")),
            ("up_end", up[0]),
            ("down_mid", mids.get("down")),
            ("down_end", dn[0]),
        ):
            if P is not None:
                render_states[f"{j['name']}:{tag}"] = {
                    b.split("/")[-1]: np.round(P[b][:3, :4], 5).reshape(-1).tolist() for b in bodies
                }
    jr["interference_s"] = round(time.time() - ti, 2)
    jr["status"] = "ok" if finite and not jr["exploded"] else "unstable"
    return jr


for job in todo:
    mk = OUT / "inflight" / (key(job) + ".json")
    att = json.loads(mk.read_text())["attempts"] if mk.exists() else 0
    mk.write_text(json.dumps(dict(attempts=att + 1, started=time.time())))
    t0 = time.time()
    try:
        rec, extra = run_job(job, t0)
    except Exception as ex:
        rec = dict(
            method=job["method"],
            source_id=job["source_id"],
            condition=job.get("condition"),
            status="infrastructure_error",
            error=repr(ex)[:400],
            traceback=traceback.format_exc()[-1500:],
        )
        extra = None
    rec["seconds"] = round(time.time() - t0, 2)
    rec["worker"] = args.worker
    d = OUT / "assets" / job["method"]
    d.mkdir(parents=True, exist_ok=True)
    (d / (job["source_id"] + ".json")).write_text(json.dumps(dict(result=rec, **(extra or {}))))
    append(rec)
    try:
        mk.unlink()
    except Exception:
        pass
    print(
        json.dumps(
            dict(
                job=key(job),
                status=rec.get("status"),
                seconds=rec["seconds"],
                n_tested=rec.get("n_tested"),
                sweep=[
                    round(x["sweep_fraction"], 3) if x.get("sweep_fraction") is not None else None
                    for x in rec.get("joints", [])
                ][:8],
            )
        ),
        flush=True,
    )
app.close()
