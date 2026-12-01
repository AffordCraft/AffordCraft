"""Actuation test, stage 2: opening and closing with the gripper attached to the handle by a ball joint.

Each job is one joint of an asset (select_stage2_joints.py): a joint that moves in stage 1, has finite limits and an
opening stroke of at least 20 deg or 5 cm from its rest position in stage 1. The USD is opened as the gate opens it
(session-layer edits only, the asset's own floor, dt = 1/120 s). A mounted asset keeps its mount; a free-standing one is
held at its start pose by a fixed joint on the root of the joint's static side (as a hand steadies it). The other
movable joints hold their positions; the tested joint is passive (light damping). A Franka Panda (--franka: flattened
local copy of the Isaac Sim Franka USD; Lula IK of the Isaac Franka example) stands on a fixed pedestal outside the
asset's footprint and clear of the region the moving part sweeps.

Stroke: from this stage's settled start to the opening-side limit (the opening stroke left), then capped: prismatic
min(stroke, 0.40 m); revolute min(stroke, 90 deg, 0.40 m / r), r = distance of the handle from the axis, so the hand
travels at most 0.40 m. Eligibility is decided at job selection from the rest position of stage 1 and not checked again
here (rest_below_threshold records whether this stage's settled start leaves less than 20 deg / 5 cm).

Handle: the point of the joint's child link farthest from the hinge axis (middle of the free edge; revolute), the centre
of the leading face (drawer) or of the outward face (part sliding along its face). The gripper point is attached to that
link by a ball joint: position only, the hand keeps its orientation or turns with the part, whichever IK reaches
(attachment, not a friction grasp: hand and fingers do not collide with the asset, every arm link does); the stage is
parsed with the robot already in the grasp configuration so the attachment holds from the first step.

Stances: from the side the part opens towards, from the face normal and the hinge's radial direction, then eight
azimuths, at 0.45-0.75 m, four heights and three lateral offsets; at most one stance per approach direction. A stance is
used when IK reaches the handle at the start, middle and end of the opening path and, at these three arm configurations,
no arm link (panda_link0-7, Lula's collision spheres) intersects the asset's collision shapes (convex hulls of its
collision meshes, the moving part at that point of its path). The search stops after --ik-cap IK checks (default 2000);
the counters at the point where 2,000 checks are passed are recorded (search_at_2000). An attempt whose gripper point is
more than 2 cm from the handle after the 0.5 s settle is not counted (status start_off_handle) and the next stance is
searched; at most 3 counted attempts and 900 s per joint.

Motion: the robot follows the joint's own path in closed loop (IK every 0.1 s, joint step <= 0.06 rad, Franka's own drive
gains and effort limits): open by the stroke, then back to the start. The hand target advances one step (2 deg / 0.012 m)
when the gripper point is within min(2 cm, 0.2 r) of it (prismatic 2 cm) and the joint within two steps of the path
point, or after 4 control periods without both; a phase ends at the path end when both hold, or after 300 control
periods. A non-finite joint position ends the attempt as diverged. Success: the part reaches >= 80 % of the stroke and
returns to within 20 % of it. Status ok means that an attempt ran; its result is the success field.

Writes only under --output and --scratch. --gpu is Kit's active GPU, --physics-gpu the CUDA device of PhysX (default:
--gpu). --worker k --workers n: this process takes every n-th job starting at k (results_w<k>.jsonl)."""

import argparse, hashlib, json, math, os, subprocess, sys, time, traceback
from pathlib import Path

DT = 1.0 / 120.0
TICK = 12
MAX_REV, MAX_PRI = math.radians(90.0), 0.40
STEP_REV, STEP_PRI = math.radians(2.0), 0.012
OMEGA = 60.0
Q0 = [0.0, -0.4, 0.0, -2.2, 0.0, 1.9, math.pi / 4, 0.04, 0.04]
ROBOT = "/World/Stage2Franka"
MAX_COUNTED = 3  # counted attempts (starts off the handle are not counted)
MIN_REV, MIN_PRI = math.radians(20.0), 0.05  # opening stroke needed to be tested
TOL_REV, TOL_PRI = math.radians(0.5), 0.001  # settling noise of the rest position
EPS_CMP = 1e-6  # margin of the threshold comparison (the simulation returns single-precision limits)
HAND_TRAVEL = 0.40  # revolute stroke <= HAND_TRAVEL / r
OFF_HANDLE_M = 0.02  # gripper point off the handle after the settle -> attempt not counted
POS_TOL, POS_TOL_FRAC, LAG_STEPS = 0.02, 0.2, 2  # path following
ARM_LINKS = tuple(f"panda_link{i}" for i in range(8))
SAMPLE_M = 0.01  # spacing of the points sampled on the asset's collision hulls

a = argparse.ArgumentParser()
a.add_argument("--jobs", required=True)
a.add_argument("--output", required=True)
a.add_argument("--scratch", required=True)
a.add_argument("--gpu", type=int, required=True, help="Kit's active GPU")
a.add_argument("--physics-gpu", type=int, default=None, help="CUDA device of PhysX (default: --gpu)")
a.add_argument("--kit-arg", action="append", default=[], help="extra Kit setting, written as --kit-arg=--/path=value")
a.add_argument("--ik-cap", type=int, default=2000, help="IK checks of the stance search (default 2000)")
a.add_argument(
    "--franka",
    default=os.environ.get("AFFORDCRAFT_FRANKA_USD", "franka_flat.usd"),
    help="flattened local copy of the Isaac Sim Franka USD (default: $AFFORDCRAFT_FRANKA_USD)",
)
a.add_argument("--worker", type=int, default=0)
a.add_argument("--workers", type=int, default=1)
a.add_argument("--limit", type=int, default=0)
a.add_argument("--debug", action="store_true", help="keep full per-tick tracks of every attempt")
args = a.parse_args()
FR = args.franka
OUT = Path(args.output)
OUT.mkdir(parents=True, exist_ok=True)
SCR = Path(args.scratch) / f"f{args.worker}"
SCR.mkdir(parents=True, exist_ok=True)
RES = OUT / f"results_w{args.worker}.jsonl"


def key(j):
    return f"{j['method']}__{j['source_id']}__{j.get('joint')}"


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


done = set()
for f in OUT.glob("results_w*.jsonl"):
    for line in open(f):
        if line.strip():
            r = json.loads(line)
            done.add(f"{r['method']}__{r['source_id']}__{r.get('job_joint', r.get('joint'))}")
jobs = [json.loads(l) for l in open(args.jobs) if l.strip()]
todo = [j for i, j in enumerate(jobs) if i % args.workers == args.worker and key(j) not in done]
if args.limit:
    todo = todo[: args.limit]
print(json.dumps(dict(worker=args.worker, todo=len(todo))), flush=True)
if not todo:
    sys.exit(0)

CODE_SHA = sha_file(__file__)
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
import isaacsim as _isaacsim_pkg
import numpy as np
import yaml
from scipy.spatial import ConvexHull, cKDTree
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.prims import Articulation
from isaacsim.core.utils.stage import open_stage, is_stage_loading
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot.manipulators.examples.franka import Franka
from isaacsim.robot.manipulators.examples.franka.kinematics_solver import KinematicsSolver
import isaacsim.core.utils.numpy.rotations as rot_utils
from omni.physx import get_physx_simulation_interface
from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, PhysicsSchemaTools, Gf, Sdf


def wmat(prim):
    return np.array(omni.usd.get_world_transform_matrix(prim), dtype=float).T


def under(path, roots):
    return any(path == r or path.startswith(r + "/") for r in roots)


def rot_axis(ax, ang):
    ax = np.asarray(ax, float)
    ax = ax / np.linalg.norm(ax)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def frame(z, y_hint):
    z = np.asarray(z, float)
    z = z / np.linalg.norm(z)
    y = np.asarray(y_hint, float) - z * np.dot(y_hint, z)
    if np.linalg.norm(y) < 1e-3:
        y = np.cross(z, [1.0, 0, 0]) if abs(z[0]) < 0.9 else np.cross(z, [0, 1.0, 0])
    y = y / np.linalg.norm(y)
    x = np.cross(y, z)
    return np.stack([x, y, z], 1)


def yaw_quat(yaw):
    return np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])


def mesh_points(prim, collision_first=True):
    out = []
    for want_col in (True, False) if collision_first else (False,):
        for q in Usd.PrimRange(prim):
            if q != prim and q.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            if q.IsA(UsdGeom.Mesh) and (q.HasAPI(UsdPhysics.CollisionAPI) == want_col):
                P = np.asarray(UsdGeom.Mesh(q).GetPointsAttr().Get() or [], float)
                if len(P):
                    T = wmat(q)
                    out.append(P @ T[:3, :3].T + T[:3, 3])
        if out:
            break
    return np.concatenate(out) if out else np.zeros((0, 3))


SPH_YAML = (
    Path(_isaacsim_pkg.__file__).resolve().parent
    / "exts"
    / "isaacsim.robot_motion.motion_generation"
    / "motion_policy_configs"
    / "franka"
    / "rmpflow"
    / "robot_descriptor.yaml"
)


def load_spheres():
    """Lula's Franka collision spheres of the arm links (centre in the link frame, radius)"""
    d = yaml.safe_load(open(SPH_YAML))
    out = {}
    for item in d["collision_spheres"]:
        for ln, sph in item.items():
            if ln in ARM_LINKS:
                out.setdefault(ln, []).extend((np.asarray(s["center"], float), float(s["radius"])) for s in sph)
    assert set(out) == set(ARM_LINKS), sorted(out)
    return {ln: (np.stack([c for c, _ in v]), np.array([r for _, r in v])) for ln, v in out.items()}


SPHERES = load_spheres()
SPH_SHA = sha_file(SPH_YAML)


def sample_tris(T, step):
    """points on triangles T (n, 3, 3), barycentric grid with edge spacing <= step (vertices included)"""
    if not len(T):
        return np.zeros((0, 3))
    A, B, C = T[:, 0], T[:, 1], T[:, 2]
    L = np.max(
        np.stack([np.linalg.norm(B - A, axis=1), np.linalg.norm(C - B, axis=1), np.linalg.norm(A - C, axis=1)]), axis=0
    )
    K = np.clip(np.ceil(L / step).astype(int), 1, 400)
    out = []
    for k in np.unique(K):
        sel = K == k
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        m = (i + j) <= k
        u = (i[m] / k)[None, :, None]
        v = (j[m] / k)[None, :, None]
        a_ = A[sel][:, None, :]
        out.append((a_ + u * (B[sel] - A[sel])[:, None, :] + v * (C[sel] - A[sel])[:, None, :]).reshape(-1, 3))
    return np.concatenate(out)


def fib_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = math.pi * (1 + 5**0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def body_shapes(body):
    """collision shapes of one rigid body (nested rigid bodies excluded), world frame: [('hull', points) | ('tri', (n,3,3))].
    Mesh colliders of the (dynamic) asset bodies are convex hulls in PhysX unless the approximation is sdf / meshSimplification.
    """
    shapes = []
    it = iter(Usd.PrimRange(body))
    for q in it:
        if q != body and q.HasAPI(UsdPhysics.RigidBodyAPI):
            it.PruneChildren()
            continue
        if not q.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(q).GetCollisionEnabledAttr().Get() is False:
            continue
        T = wmat(q)
        W = lambda P: np.asarray(P, float) @ T[:3, :3].T + T[:3, 3]
        if q.IsA(UsdGeom.Mesh):
            m = UsdGeom.Mesh(q)
            P = np.asarray(m.GetPointsAttr().Get() or [], float)
            if not len(P):
                continue
            appr = (
                str(UsdPhysics.MeshCollisionAPI(q).GetApproximationAttr().Get() or "none")
                if q.HasAPI(UsdPhysics.MeshCollisionAPI)
                else "none"
            )
            if appr in ("sdf", "meshSimplification"):
                cnt = list(m.GetFaceVertexCountsAttr().Get() or [])
                idx = list(m.GetFaceVertexIndicesAttr().Get() or [])
                tri = []
                o = 0
                for n_ in cnt:
                    f_ = idx[o : o + n_]
                    o += n_
                    tri += [(f_[0], f_[t], f_[t + 1]) for t in range(1, n_ - 1)]
                if tri:
                    shapes.append(("tri", W(P)[np.asarray(tri)]))
            elif appr == "boundingCube":
                lo, hi = P.min(0), P.max(0)
                shapes.append(
                    ("hull", W([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]))
                )
            elif appr == "boundingSphere":
                c_ = P.mean(0)
                r_ = float(np.max(np.linalg.norm(P - c_, axis=1)))
                shapes.append(("hull", W(c_ + r_ * fib_sphere(200))))
            else:  # convexHull, convexDecomposition (hull: coarser), none on a dynamic body
                shapes.append(("hull", W(P)))
        elif q.IsA(UsdGeom.Cube):
            s_ = float(UsdGeom.Cube(q).GetSizeAttr().Get() or 2.0) / 2
            shapes.append(("hull", W([[x, y, z] for x in (-s_, s_) for y in (-s_, s_) for z in (-s_, s_)])))
        elif q.IsA(UsdGeom.Sphere):
            shapes.append(("hull", W(float(UsdGeom.Sphere(q).GetRadiusAttr().Get() or 1.0) * fib_sphere(200))))
        elif q.IsA(UsdGeom.Cylinder) or q.IsA(UsdGeom.Capsule):
            g_ = UsdGeom.Cylinder(q) if q.IsA(UsdGeom.Cylinder) else UsdGeom.Capsule(q)
            r_ = float(g_.GetRadiusAttr().Get() or 1.0)
            hh = float(g_.GetHeightAttr().Get() or 2.0) / 2
            ax_ = str(g_.GetAxisAttr().Get() or "Z")
            t_ = np.linspace(0, 2 * math.pi, 48, endpoint=False)
            ring = np.stack([r_ * np.cos(t_), r_ * np.sin(t_)], 1)
            P = np.concatenate([np.c_[ring, np.full(48, z_)] for z_ in (-hh, hh)])
            if q.IsA(UsdGeom.Capsule):
                S_ = r_ * fib_sphere(200)
                P = np.concatenate([P, S_ + [0, 0, hh], S_ - [0, 0, hh]])
            perm = {"X": [2, 0, 1], "Y": [1, 2, 0], "Z": [0, 1, 2]}[ax_]
            shapes.append(("hull", W(P[:, perm])))
    return shapes


class Geom:
    """collision shapes of a set of bodies: points sampled on the hull / triangle surfaces (KD-tree) and the hulls' half-spaces"""

    def __init__(self, shapes):
        self.eqs = []
        boxes = []
        tris = []
        self.flat = 0
        for kind, P in shapes:
            if kind == "tri":
                tris.append(P)
                continue
            h = None
            for opt in (None, "QJ"):
                try:
                    h = ConvexHull(P) if opt is None else ConvexHull(P, qhull_options=opt)
                    break
                except Exception:
                    h = None
            if h is None:
                self.flat += 1
                tris.append(np.stack([P, P, P], 1))
                continue  # too few points: the points themselves
            self.eqs.append(h.equations)
            boxes.append(np.r_[P.min(0), P.max(0)])
            tris.append(P[h.simplices])
        self.box = np.asarray(boxes).reshape(-1, 6)
        S = sample_tris(np.concatenate(tris), SAMPLE_M) if tris else np.zeros((0, 3))
        self.n = len(S)
        self.tree = cKDTree(S) if len(S) else None

    def hits(self, C, R):
        """which spheres (centres C, radii R) touch or lie inside the shapes"""
        hit = np.zeros(len(C), bool)
        if self.tree is not None:
            d, _ = self.tree.query(C, k=1, distance_upper_bound=float(R.max()) + 1e-6)
            hit |= d < R
        if self.eqs:
            inb = np.all((C[:, None, :] >= self.box[None, :, :3]) & (C[:, None, :] <= self.box[None, :, 3:]), axis=2)
            for ci, hj in zip(*np.nonzero(inb)):
                if not hit[ci] and np.all(self.eqs[hj][:, :3] @ C[ci] + self.eqs[hj][:, 3] <= 1e-9):
                    hit[ci] = True
        return hit


contacts = {"on": False, "asset": set(), "n": 0, "links": set()}


def on_contacts(headers, data):
    if not contacts["on"]:
        return
    for h in headers:
        a0 = str(PhysicsSchemaTools.intToSdfPath(h.actor0))
        a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor1))
        r0 = a0.startswith(ROBOT)
        r1 = a1.startswith(ROBOT)
        if r0 == r1:
            continue
        other = a1 if r0 else a0
        rob = a0 if r0 else a1
        if other in contacts["asset"]:
            contacts["n"] += 1
            contacts["links"].add(rob.rsplit("/", 1)[-1] + "-" + other.rsplit("/", 1)[-1])


def run(job, t0):
    rec = dict(
        method=job["method"],
        source_id=job["source_id"],
        job_joint=job.get("joint"),
        category=job.get("category"),
        usd=job["usd"],
    )
    src = Path(job["usd"])
    usd = src
    tmp = None
    if src.suffix == ".zst":
        tmp = SCR / (job["source_id"] + ".usda")
        subprocess.run(["zstd", "-q", "-d", "-f", str(src), "-o", str(tmp)], check=True)
        usd = tmp
    rec["sha_ok"] = sha_file(usd) == job.get("sha256")
    try:
        return run_stage(job, rec, usd, t0)
    finally:
        if tmp is not None:
            try:
                tmp.unlink()
            except Exception:
                pass


def run_stage(job, rec, usd, t0):
    if not open_stage(str(usd)):
        raise RuntimeError("stage_open_failed")
    for _ in range(800):
        app.update()
        if not is_stage_loading():
            break
    stage = omni.usd.get_context().get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    floors = [str(p.GetPath()) for p in stage.Traverse() if p.GetAttribute("affordcraft:supportSurface").Get() is True]
    bodies = {
        str(p.GetPath()): p
        for p in stage.Traverse()
        if p.HasAPI(UsdPhysics.RigidBodyAPI) and not under(str(p.GetPath()), floors)
    }
    roots = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    joints = {}
    for p in stage.Traverse():
        if (p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint)) and UsdPhysics.Joint(
            p
        ).GetJointEnabledAttr().Get() is not False:
            J = UsdPhysics.Joint(p)
            b0 = J.GetBody0Rel().GetTargets()
            b1 = J.GetBody1Rel().GetTargets()
            if b1 and str(b1[0]) in bodies:
                joints[p.GetName()] = dict(
                    prim=p,
                    kind="revolute" if p.IsA(UsdPhysics.RevoluteJoint) else "prismatic",
                    b0=str(b0[0]) if b0 else None,
                    b1=str(b1[0]),
                    lo=p.GetAttribute("physics:lowerLimit").Get(),
                    hi=p.GetAttribute("physics:upperLimit").Get(),
                )
    jn = job.get("joint") if job.get("joint") in joints else None
    if jn is None or not roots:
        rec["status"] = "no_target_joint"
        return rec
    J = joints[jn]
    rec.update(joint=jn, joint_type=J["kind"], lower=J["lo"], upper=J["hi"])
    if J["lo"] is None or J["hi"] is None or not (math.isfinite(J["lo"]) and math.isfinite(J["hi"])):
        rec["status"] = "not_open_close_joint"
        return rec
    ch = {}
    for j in joints.values():
        if j["b0"]:
            ch.setdefault(j["b0"], []).append(j["b1"])
    sub_links = {J["b1"]}
    stack = [J["b1"]]
    while stack:
        x = stack.pop()
        for c in ch.get(x, []):
            if c not in sub_links:
                sub_links.add(c)
                stack.append(c)
    link = bodies[J["b1"]]
    # drives are authored without stiffness (no pull towards an authored target when the stage is parsed); after every
    # reset hold() sets the targets to the current positions and the gains through the physics view
    for n, j in joints.items():
        kind = "angular" if j["kind"] == "revolute" else "linear"
        d = UsdPhysics.DriveAPI.Apply(j["prim"], kind)
        d.CreateTypeAttr().Set("acceleration")
        sc = math.pi / 180 if kind == "angular" else 1.0
        d.CreateStiffnessAttr().Set(0.0)
        d.CreateDampingAttr().Set(float(2 * OMEGA * sc))
        d.CreateTargetPositionAttr().Set(0.0)
    # a free-standing asset is held at its start pose by a fixed joint to the world on the root of the joint's static side
    # (as a hand steadies it); a mounted asset keeps its own mount
    alljs = []
    for p in stage.Traverse():
        if p.IsA(UsdPhysics.Joint) and UsdPhysics.Joint(p).GetJointEnabledAttr().Get() is not False:
            t0_ = UsdPhysics.Joint(p).GetBody0Rel().GetTargets()
            t1_ = UsdPhysics.Joint(p).GetBody1Rel().GetTargets()
            alljs.append((str(t0_[0]) if t0_ else None, str(t1_[0]) if t1_ else None))
    anchored = any((x in bodies) != (y in bodies) for x, y in alljs)
    par = {y: x for x, y in alljs if x in bodies and y in bodies}
    root_b = J["b0"] if J["b0"] in bodies else None
    seen = set()
    while root_b in par and root_b not in seen:
        seen.add(root_b)
        root_b = par[root_b]
    rec.update(mounted=anchored, base_held=None)
    if not anchored and root_b is not None:
        Mr = wmat(bodies[root_b])
        Rr = Mr[:3, :3] / np.linalg.norm(Mr[:3, :3], axis=0)
        qr = rot_utils.rot_matrices_to_quats(Rr)
        gj = UsdPhysics.FixedJoint.Define(stage, "/World/Stage2Hold")
        gj.CreateBody1Rel().SetTargets([Sdf.Path(root_b)])
        gj.CreateLocalPos0Attr().Set(Gf.Vec3f(*[float(x) for x in Mr[:3, 3]]))
        gj.CreateLocalRot0Attr().Set(Gf.Quatf(float(qr[0]), Gf.Vec3f(*[float(x) for x in qr[1:]])))
        gj.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
        gj.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
        rec["base_held"] = root_b
    jp = UsdPhysics.Joint(J["prim"])
    q_ = jp.GetLocalRot0Attr().Get()
    R0 = np.array(
        Gf.Matrix3d(Gf.Rotation(Gf.Quatd(float(q_.GetReal()), Gf.Vec3d(q_.GetImaginary())))).GetTranspose(), float
    )
    tok = str(J["prim"].GetAttribute("physics:axis").Get() or "X")
    e = np.array([tok == "X", tok == "Y", tok == "Z"], float)

    def joint_frame():
        M0 = wmat(bodies[J["b0"]]) if J["b0"] in bodies else np.eye(4)
        ax = M0[:3, :3] @ (R0 @ e)
        return (M0 @ np.r_[np.asarray(jp.GetLocalPos0Attr().Get(), float), 1.0])[:3], ax / np.linalg.norm(ax)

    fr = Franka(prim_path=ROBOT, name="stage2_franka", usd_path=FR)
    for _ in range(400):
        app.update()
        if (
            not is_stage_loading()
            and stage.GetPrimAtPath(ROBOT + "/root_joint").IsValid()
            and stage.GetPrimAtPath(ROBOT + "/panda_hand").IsValid()
        ):
            break
    for _ in range(10):
        app.update()
    PARK = np.array([30.0, 30.0, 0.0])  # the robot waits far from the asset while the stance is searched with IK only
    for op in UsdGeom.Xformable(stage.GetPrimAtPath(ROBOT)).GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            op.Set(Gf.Vec3d(*[float(x) for x in PARK]))
    fr.set_default_state(position=PARK, orientation=np.array([1.0, 0, 0, 0]))
    robot_links = {
        q.GetName(): q for q in Usd.PrimRange(stage.GetPrimAtPath(ROBOT)) if q.HasAPI(UsdPhysics.RigidBodyAPI)
    }
    robot_joints = {
        q.GetName(): q
        for q in Usd.PrimRange(stage.GetPrimAtPath(ROBOT))
        if q.IsA(UsdPhysics.RevoluteJoint) or q.IsA(UsdPhysics.PrismaticJoint)
    }
    hand = robot_links["panda_hand"]
    for nm, q in robot_links.items():
        fp = UsdPhysics.FilteredPairsAPI.Apply(q).CreateFilteredPairsRel()
        for fl in floors:
            fp.AddTarget(Sdf.Path(fl))
        if nm in ("panda_hand", "panda_leftfinger", "panda_rightfinger"):  # the attachment stands in for the grasp
            for s_ in sorted(bodies):
                fp.AddTarget(Sdf.Path(s_))
        PhysxSchema.PhysxContactReportAPI.Apply(q).CreateThresholdAttr().Set(0.0)
    # the attachment joint exists from the start; its frames are set once the stance is known (before the final reset)
    fj = UsdPhysics.SphericalJoint.Define(stage, "/World/Stage2Attach")
    fj.CreateBody0Rel().SetTargets([hand.GetPath()])
    fj.CreateBody1Rel().SetTargets([link.GetPath()])
    fj.CreateJointEnabledAttr().Set(False)
    fj.CreateExcludeFromArticulationAttr().Set(True)  # a loop constraint, not an articulation edge
    world = World(physics_dt=DT, rendering_dt=1 / 30, stage_units_in_meters=1.0)
    sub = get_physx_simulation_interface().subscribe_contact_report_events(on_contacts)
    try:
        world.scene.add(fr)
        view = world.scene.add(
            Articulation(prim_paths_expr=str(roots[0].GetPath()), name="stage2_asset", reset_xform_properties=False)
        )
        try:
            world.reset()
        except AttributeError:
            rec["reset_retry"] = True
            for _ in range(60):
                app.update()
            world.reset()
        names = list(view.dof_names)
        ji = names.index(jn)
        rdofs = list(fr.dof_names)

        def hold(passive):
            """every asset joint holds its current position; with passive=True the target joint only has light damping"""
            q = np.asarray(view.get_joint_positions(), float).reshape(-1)
            view.set_joint_position_targets(q[None, :])
            kp = np.full((1, len(q)), OMEGA**2)
            kd = np.full((1, len(q)), 2 * OMEGA)
            if passive:
                kp[0, ji] = 0.0
                kd[0, ji] = 4.0
            view.set_gains(kps=kp, kds=kd)
            return q

        hold(False)
        world.play()
        fr.set_world_pose(position=PARK, orientation=np.array([1.0, 0, 0, 0]))
        for _ in range(60):
            world.step(render=False)
        g_ = view.get_gains()
        rec["gains_native"] = [float(np.asarray(g_[0]).reshape(-1)[ji]), float(np.asarray(g_[1]).reshape(-1)[ji])]
        qhold = np.asarray(view.get_joint_positions(), float).reshape(-1)
        q_start = float(qhold[ji])
        try:  # limits as the simulation has them (rad / m)
            lo_s, hi_s = [float(x) for x in np.asarray(view.get_dof_limits(), float).reshape(-1, 2)[ji]]
        except Exception:
            lo_s = math.radians(J["lo"]) if J["kind"] == "revolute" else J["lo"]
            hi_s = math.radians(J["hi"]) if J["kind"] == "revolute" else J["hi"]
        rec["sim_limits"] = [lo_s, hi_s]
        sign = 1.0 if (hi_s - q_start) >= (q_start - lo_s) else -1.0
        rev = J["kind"] == "revolute"
        opening = abs((hi_s if sign > 0 else lo_s) - q_start)  # opening stroke: rest position to the opening-side limit
        tol_rest = TOL_REV if rev else TOL_PRI
        q_rest = q_start  # settling noise: a rest position this close to a limit is at it
        if abs(q_start - lo_s) <= tol_rest:
            q_rest = lo_s
        elif abs(hi_s - q_start) <= tol_rest:
            q_rest = hi_s
        opening_rest = abs((hi_s if sign > 0 else lo_s) - q_rest)
        stroke = min(opening, MAX_REV if rev else MAX_PRI)
        rec.update(
            q_start=q_start,
            open_sign=sign,
            opening_stroke=opening,
            opening_stroke_rest=opening_rest,
            stroke=stroke,
            stroke_cap="limit" if opening <= (MAX_REV if rev else MAX_PRI) else ("90deg" if rev else "0.40m"),
        )
        # eligibility was decided at job selection from the rest position of stage 1; it is recorded here, not used
        rec["rest_below_threshold"] = bool(opening_rest < (MIN_REV if rev else MIN_PRI) - EPS_CMP)
        pivot, axis = joint_frame()
        # probe: move the joint a little towards the open side and see which way its child link turns or slides in the
        # world; the opening path below is built in that sense
        d_probe = sign * (math.radians(4.0) if J["kind"] == "revolute" else 0.01)
        Ta = wmat(link)
        tgt = qhold.copy()
        tgt[ji] = q_start + d_probe
        view.set_joint_position_targets(tgt[None, :])
        for _ in range(40):
            world.step(render=False)
        Tb = wmat(link)
        dq = float(np.asarray(view.get_joint_positions(), float).reshape(-1)[ji]) - q_start
        view.set_joint_position_targets(qhold[None, :])
        for _ in range(40):
            world.step(render=False)
        if J["kind"] == "revolute":
            Ra = Ta[:3, :3] / np.linalg.norm(Ta[:3, :3], axis=0)
            Rb = Tb[:3, :3] / np.linalg.norm(Tb[:3, :3], axis=0)
            Rr = Rb @ Ra.T
            moved = float(np.dot(0.5 * np.array([Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1]]), axis))
        else:
            moved = float(np.dot(Tb[:3, 3] - Ta[:3, 3], axis))
        rec["probe"] = dict(dq=round(dq, 5), moved=round(moved, 5), flipped=False)
        if abs(dq) > 0.25 * abs(d_probe) and moved * dq < 0:
            axis = -axis
            rec["probe"]["flipped"] = True
        P = mesh_points(link)
        if not len(P):
            rec["status"] = "no_link_geometry"
            return rec
        if J["kind"] == "revolute":
            v = P - pivot
            radial = v - np.outer(v @ axis, axis)
            r = np.linalg.norm(radial, axis=1)
            cand = P[r >= 0.85 * r.max()]
            t_ax = (cand - pivot) @ axis
            h = cand[np.argsort(np.abs(t_ax - 0.5 * (t_ax.min() + t_ax.max())))[0]]  # middle of the free edge
            tdir = sign * np.cross(axis, h - pivot)
            tdir /= np.linalg.norm(tdir)
        else:
            dirv = sign * axis
            proj = P @ dirv
            cand = P[proj >= proj.max() - 0.01]
            h = cand.mean(0)
            tdir = dirv
        C = P.mean(0)
        U, S, Vt = np.linalg.svd(P - C, full_matrices=False)
        nrm = Vt[2]
        alo = np.full(3, np.inf)
        ahi = np.full(3, -np.inf)
        for bp, bpr in bodies.items():
            Q = mesh_points(bpr)
            if len(Q):
                alo = np.minimum(alo, Q.min(0))
                ahi = np.maximum(ahi, Q.max(0))
        slo = np.full(3, np.inf)
        shi = np.full(3, -np.inf)
        for bp, bpr in bodies.items():
            if bp in sub_links:
                continue
            Q = mesh_points(bpr)
            if len(Q):
                slo = np.minimum(slo, Q.min(0))
                shi = np.maximum(shi, Q.max(0))
        rec["asset_box"] = [alo.round(3).tolist(), ahi.round(3).tolist()]
        ref = (slo + shi) / 2 if np.all(np.isfinite(slo)) else C
        if np.dot(C - ref, nrm) < 0:
            nrm = -nrm  # the face normal points from the static body towards the moving part
        # sash, sliding door: moves along its own face, its leading edge sits inside the static body and only the face is
        # exposed; a drawer's leading face is exposed, whatever its proportions
        sliding = False
        if J["kind"] == "prismatic" and np.all(np.isfinite(slo)) and abs(float(np.dot(tdir, nrm))) < 0.7:
            inside = lambda x: bool(np.all(x > slo) and np.all(x < shi))
            pr = (P - C) @ nrm
            hf = P[pr >= pr.max() - 0.01].mean(0)
            if inside(h + 0.05 * tdir) and not inside(hf + 0.05 * nrm):
                sliding = True
                h = hf
        rec.update(
            sliding=bool(sliding),
            handle=h.round(4).tolist(),
            handle_dir=tdir.round(4).tolist(),
            axis=axis.round(4).tolist(),
            pivot=pivot.round(4).tolist(),
            face_normal=nrm.round(3).tolist(),
        )
        # a revolute path asks the hand to travel at most HAND_TRAVEL; the position tolerance scales with the radius
        r_h = float(np.linalg.norm((h - pivot) - axis * np.dot(h - pivot, axis))) if rev else None
        if rev and r_h > 1e-6 and HAND_TRAVEL / r_h < stroke:
            stroke = HAND_TRAVEL / r_h
            rec["stroke_cap"] = "hand_travel"
        tol = min(POS_TOL, POS_TOL_FRAC * r_h) if rev else POS_TOL
        rec.update(stroke=stroke, handle_radius_m=r_h, pos_tol_m=tol, hand_travel_m=(r_h * stroke) if rev else stroke)

        def ee_target(s, Rg0, w=0.0):
            if J["kind"] == "revolute":
                return pivot + rot_axis(axis, sign * s) @ (h - pivot), rot_axis(axis, sign * s * w) @ Rg0
            return h + tdir * s, Rg0

        # the moving part swept over the opening stroke; the robot's base column must stay clear of it
        Ps = P[np.random.default_rng(0).choice(len(P), min(len(P), 1500), replace=False)]
        swept = np.concatenate(
            [
                (pivot + (Ps - pivot) @ rot_axis(axis, sign * s).T) if J["kind"] == "revolute" else (Ps + tdir * s)
                for s in np.linspace(0.0, stroke, 5)
            ]
        )
        solver = KinematicsSolver(fr, end_effector_frame_name="right_gripper")
        ks = solver.get_kinematics_solver()
        try:
            Tf = {}
            for fn in ("panda_hand", "right_gripper"):
                p_, R_ = ks.compute_forward_kinematics(fn, np.array(Q0[:7]))
                M_ = np.eye(4)
                M_[:3, :3] = np.asarray(R_, float)
                M_[:3, 3] = np.asarray(p_, float).reshape(-1)
                Tf[fn] = M_
            T_rg_in_hand = np.linalg.inv(Tf["panda_hand"]) @ Tf["right_gripper"]
        except Exception as ex:
            rec["gripper_frame_fallback"] = repr(ex)[:200]
            T_rg_in_hand = np.eye(4)
            T_rg_in_hand[:3, :3] = rot_axis([0, 0, 1.0], math.pi)
            T_rg_in_hand[2, 3] = 0.1  # lula_franka_gen.urdf
        rec["gripper_in_hand"] = dict(
            t=T_rg_in_hand[:3, 3].round(4).tolist(),
            rot_z_deg=round(math.degrees(math.atan2(T_rg_in_hand[1, 0], T_rg_in_hand[0, 0])), 1),
        )

        def ik(t, Rm, tol=((0.004, 0.06), (0.008, 0.2), (0.015, 0.35))):
            for pt, ot in tol:
                act, ok = solver.compute_inverse_kinematics(
                    target_position=np.asarray(t, float),
                    target_orientation=rot_utils.rot_matrices_to_quats(Rm),
                    position_tolerance=pt,
                    orientation_tolerance=ot,
                )
                if ok and act is not None:
                    return np.asarray(act.joint_positions, float)[:7]
            return None

        dirs = []
        if J["kind"] == "revolute":
            rad = (h - pivot) - axis * np.dot(h - pivot, axis)
            rad = rad / (np.linalg.norm(rad) + 1e-9)
            cands = [("pull", tdir), ("pull_out", tdir + rad), ("face", nrm), ("radial", rad), ("face_neg", -nrm)]
        elif sliding:  # stand in front of it
            cands = [("face", nrm), ("face_neg", -nrm), ("pull", tdir)]
        else:
            cands = [("pull", tdir), ("face", nrm), ("face_neg", -nrm)]
        for name_, vv in cands:
            vh = np.array([vv[0], vv[1], 0.0])
            if np.linalg.norm(vh) > 0.2:
                vh /= np.linalg.norm(vh)
                if all(np.dot(vh, d_[1]) < 0.95 for d_ in dirs):
                    dirs.append((name_, vh))
        for k in range(8):
            ang = 2 * math.pi * k / 8
            vh = np.array([math.cos(ang), math.sin(ang), 0.0])
            if all(np.dot(vh, d_[1]) < 0.9 for d_ in dirs):
                dirs.append((f"az{k * 45}", vh))
        # the asset's collision shapes (static side and moving part at rest) for the arm check of each stance
        tg = time.time()
        static_g = Geom([s_ for bp, bpr in bodies.items() if bp not in sub_links for s_ in body_shapes(bpr)])
        moving_g = Geom([s_ for bp, bpr in bodies.items() if bp in sub_links for s_ in body_shapes(bpr)])
        rec["collision_geom"] = dict(
            static_hulls=len(static_g.eqs),
            moving_hulls=len(moving_g.eqs),
            static_points=static_g.n,
            moving_points=moving_g.n,
            degenerate=static_g.flat + moving_g.flat,
            seconds=round(time.time() - tg, 2),
            spheres_sha256=SPH_SHA[:16],
        )
        try:
            frames_ = set(ks.get_all_frame_names())
        except AttributeError:
            frames_ = set(ARM_LINKS)  # older API: compute_forward_kinematics raises below if a frame is missing
        if not set(ARM_LINKS) <= frames_:
            raise RuntimeError("lula frames missing: " + ",".join(sorted(set(ARM_LINKS) - frames_)))
        fkmode = {}

        def link_spheres(q7, b, yaw):
            Rb = rot_axis([0, 0, 1.0], yaw)
            C = []
            Rr = []
            L = []
            for ln in ARM_LINKS:
                p_, R_ = ks.compute_forward_kinematics(ln, np.asarray(q7, float))
                p_ = np.asarray(p_, float).reshape(3)
                R_ = np.asarray(R_, float).reshape(3, 3)
                if fkmode["m"] == "base":
                    p_ = Rb @ p_ + b
                    R_ = Rb @ R_
                c_, r_ = SPHERES[ln]
                C.append(c_ @ R_.T + p_)
                Rr.append(r_)
                L += [ln] * len(r_)
            return np.concatenate(C), np.concatenate(Rr), L

        def check_fk(q7, b, yaw, target):
            """Lula FK in the world frame (base pose applied) or in the base frame: decided once per job against the IK target"""
            if "m" in fkmode:
                return
            p_ = np.asarray(ks.compute_forward_kinematics("right_gripper", np.asarray(q7, float))[0], float).reshape(3)
            if np.linalg.norm(p_ - target) < 0.03:
                fkmode["m"] = "world"
            elif np.linalg.norm(rot_axis([0, 0, 1.0], yaw) @ p_ + b - target) < 0.03:
                fkmode["m"] = "base"
            else:
                raise RuntimeError(
                    f"lula fk frame unknown: {p_.round(3).tolist()} vs {np.asarray(target).round(3).tolist()}"
                )
            rec["fk_frame"] = fkmode["m"]

        def to_rest(C, s):
            """sphere centres in the moving part's rest frame when the part is at path parameter s"""
            if rev:
                return pivot + (C - pivot) @ rot_axis(axis, -sign * s).T
            return C - tdir * s

        def arm_hit(sols, svals, b, yaw):
            for q7, s in zip(sols, svals):
                C, Rr, L = link_spheres(q7, b, yaw)
                hs = static_g.hits(C, Rr)
                hm = moving_g.hits(to_rest(C, s), Rr)
                if hs.any() or hm.any():
                    return sorted({L[i] for i in np.nonzero(hs | hm)[0]}), (
                        "both" if hs.any() and hm.any() else ("static" if hs.any() else "moving")
                    )
            return None

        S = dict(
            tries=0,
            rejected_inside=0,
            rejected_sweep=0,
            ik_checks=0,
            rejected_collision=0,
            collision_links={},
            collision_part={},
        )
        dists = (0.65, 0.75, 0.55, 0.45) if J["kind"] == "prismatic" else (0.55, 0.65, 0.45, 0.75)

        def stance_gen():
            """feasible stances in the fixed search order, at most one per approach direction, found lazily"""
            for name_, u in dirs:
                lat = np.array([-u[1], u[0], 0.0])
                found = None
                for dz in (-0.55, -0.35, -0.75, -0.15):
                    for dist in dists:
                        for off in (0.0, 0.15, -0.15):
                            S["tries"] += 1
                            b = h + u * dist + lat * off
                            b[2] = max(0.0, h[2] + dz)
                            if np.all(b[:2] > alo[:2] - 0.15) and np.all(b[:2] < ahi[:2] + 0.15) and b[2] < ahi[2]:
                                S["rejected_inside"] += 1
                                continue
                            sh = b + np.array([0, 0, 0.33])
                            near = swept[(swept[:, 2] > b[2] - 0.05) & (swept[:, 2] < b[2] + 0.6)]
                            if len(near) and np.min(np.linalg.norm(near[:, :2] - b[:2], axis=1)) < 0.2:
                                S["rejected_sweep"] += 1
                                continue
                            yaw = math.atan2(h[1] - b[1], h[0] - b[0])
                            solver.get_kinematics_solver().set_robot_base_pose(b, yaw_quat(yaw))
                            zs = [("motion", -tdir), ("horizontal", -u), ("shoulder", h - sh), ("face", -nrm)]
                            rolls = [
                                axis if J["kind"] == "revolute" else np.array([0, 0, 1.0]),
                                np.array([-u[1], u[0], 0.0]),
                            ]
                            for zn, z in zs:
                                if np.linalg.norm(z) < 1e-6 or np.dot(z / np.linalg.norm(z), h - sh) < 0:
                                    continue  # the gripper must point away from the robot
                                for yh in rolls:
                                    for w_ in (0.0, 1.0) if J["kind"] == "revolute" else (0.0,):
                                        Rg0 = frame(z, yh)
                                        fr.set_joint_positions(np.array(Q0))
                                        sols = []
                                        S["ik_checks"] += 1
                                        for s in (0.0, 0.5 * stroke, stroke):
                                            p_, R_ = ee_target(s, Rg0, w_)
                                            qq = ik(p_, R_)
                                            if qq is None:
                                                break
                                            sols.append(qq)
                                            fr.set_joint_positions(np.r_[qq, 0.04, 0.04])
                                        if len(sols) == 3:
                                            check_fk(sols[0], b, yaw, ee_target(0.0, Rg0, w_)[0])
                                            hit = arm_hit(sols, (0.0, 0.5 * stroke, stroke), b, yaw)
                                            if hit is None:
                                                found = dict(
                                                    base=b,
                                                    yaw=yaw,
                                                    Rg0=Rg0,
                                                    sol0=sols[0],
                                                    dir=name_,
                                                    dist=dist,
                                                    off=off,
                                                    dz=dz,
                                                    orient=zn,
                                                    w=w_,
                                                )
                                                break
                                            S["rejected_collision"] += 1
                                            S["collision_part"][hit[1]] = S["collision_part"].get(hit[1], 0) + 1
                                            for ln in hit[0]:
                                                S["collision_links"][ln] = S["collision_links"].get(ln, 0) + 1
                                    if found:
                                        break
                                if found:
                                    break
                            if (
                                S["ik_checks"] > 2000 and "at2000" not in S
                            ):  # where a cap of 2,000 IK checks stops the search
                                S["at2000"] = dict(
                                    ik_checks=S["ik_checks"],
                                    placement_tries=S["tries"],
                                    placement_rejected_overlap=S["rejected_inside"],
                                    placement_rejected_sweep=S["rejected_sweep"],
                                    placement_rejected_collision=S["rejected_collision"],
                                    collision_links=dict(S["collision_links"]),
                                    collision_part=dict(S["collision_part"]),
                                    found=bool(found),
                                )
                            if found or S["ik_checks"] > args.ik_cap or time.time() - t0 > 900:
                                break
                        if found or S["ik_checks"] > args.ik_cap or time.time() - t0 > 900:
                            break
                    if found or S["ik_checks"] > args.ik_cap or time.time() - t0 > 900:
                        break
                if found:
                    yield found
                if S["ik_checks"] > args.ik_cap or time.time() - t0 > 900:
                    return

        def placement_stats():
            rec.update(
                ik_checks=S["ik_checks"],
                placement_tries=S["tries"],
                placement_rejected_overlap=S["rejected_inside"],
                placement_rejected_sweep=S["rejected_sweep"],
                placement_rejected_collision=S["rejected_collision"],
                collision_links=S["collision_links"],
                collision_part=S["collision_part"],
                ik_cap=args.ik_cap,
                search_at_2000=S.get("at2000"),
            )

        gen = stance_gen()
        first = next(gen, None)
        if first is None:
            placement_stats()
            rec["stances_found"] = 0
            rec["status"] = "no_reachable_placement"
            return rec
        try:
            bn = list(view.body_names)
            ms = np.asarray(view.get_body_masses(), float).reshape(-1)
            rec["moving_mass_kg"] = round(
                float(sum(ms[bn.index(x.rsplit("/", 1)[-1])] for x in sub_links if x.rsplit("/", 1)[-1] in bn)), 3
            )
        except Exception as ex:
            rec["moving_mass_kg"] = repr(ex)[:120]
        try:
            maxeff = np.asarray(fr._articulation_view.get_max_efforts(), float).reshape(-1)
            kps_, kds_ = fr._articulation_view.get_gains()
            rec["robot_max_efforts"] = maxeff.round(1).tolist()
            rec["robot_kp"] = np.asarray(kps_, float).reshape(-1).round(1).tolist()
            rec["robot_kd"] = np.asarray(kds_, float).reshape(-1).round(1).tolist()
        except Exception as ex:
            maxeff = None
            rec["robot_gains_error"] = repr(ex)[:120]
        contacts.update(on=False, asset=set(bodies), n=0, links=set())

        def qobj():
            return float(np.asarray(view.get_joint_positions(), float).reshape(-1)[ji])

        def attempt(st):
            """attach the hand at the handle from stance st, open along the joint's path, close again"""
            b, yaw, Rg0, sol0 = st["base"], st["yaw"], st["Rg0"], st["sol0"]
            w_ = st["w"]
            out = dict(
                robot_base=b.round(3).tolist(),
                robot_yaw_deg=round(math.degrees(yaw), 1),
                placement={k: st[k] for k in ("dir", "dist", "off", "dz", "orient", "w")},
            )
            # hand pose at the grasp from FK of the chosen solution, then fixed-joint frames on the asset's authored pose
            solver.get_kinematics_solver().set_robot_base_pose(b, yaw_quat(yaw))
            fr.set_joint_positions(np.r_[sol0, 0.04, 0.04])
            pe, Re = solver.compute_end_effector_pose()
            Te = np.eye(4)
            Te[:3, :3] = np.asarray(Re, float)
            Te[:3, 3] = np.asarray(pe, float)
            Th = Te @ np.linalg.inv(T_rg_in_hand)
            out["grasp_error_m"] = float(np.linalg.norm(Te[:3, 3] - h))
            # the stage is parsed again at the next reset with the asset in its authored pose and the robot in the grasp
            # configuration (joint state + drive targets), so the attachment holds from the first step
            contacts["on"] = False
            world.stop()
            app.update()
            Tl = wmat(link)
            Rl = Tl[:3, :3] / np.linalg.norm(Tl[:3, :3], axis=0)
            out["link_scale"] = np.linalg.norm(Tl[:3, :3], axis=0).round(4).tolist()
            p0 = np.linalg.inv(Th) @ np.r_[Te[:3, 3], 1.0]
            p1 = np.linalg.inv(Tl) @ np.r_[Te[:3, 3], 1.0]
            qrel = rot_utils.rot_matrices_to_quats(Rl.T @ Th[:3, :3])
            fj.CreateLocalPos0Attr().Set(Gf.Vec3f(*[float(x) for x in p0[:3]]))
            fj.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
            fj.CreateLocalPos1Attr().Set(Gf.Vec3f(*[float(x) for x in p1[:3]]))
            fj.CreateLocalRot1Attr().Set(Gf.Quatf(float(qrel[0]), Gf.Vec3f(*[float(x) for x in qrel[1:]])))
            fj.GetJointEnabledAttr().Set(True)
            qfull = np.r_[sol0, 0.04, 0.04]
            nset = 0
            for i_, nm in enumerate(rdofs):
                q_ = robot_joints.get(nm)
                if q_ is None or i_ >= len(qfull):
                    continue
                ang = q_.IsA(UsdPhysics.RevoluteJoint)
                kind = "angular" if ang else "linear"
                val = float(math.degrees(qfull[i_]) if ang else qfull[i_])
                js_ = PhysxSchema.JointStateAPI.Apply(q_, kind)
                js_.CreatePositionAttr().Set(val)
                js_.CreateVelocityAttr().Set(0.0)
                UsdPhysics.DriveAPI.Apply(q_, kind).CreateTargetPositionAttr().Set(val)
                nset += 1
            out["robot_joint_states_set"] = nset
            fr.set_default_state(position=b, orientation=yaw_quat(yaw))
            fr.set_joints_default_state(positions=qfull)
            for op in UsdGeom.Xformable(stage.GetPrimAtPath(ROBOT)).GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    op.Set(Gf.Vec3d(*[float(x) for x in b]))
                elif op.GetOpType() == UsdGeom.XformOp.TypeOrient:
                    qy = yaw_quat(yaw)
                    op.Set(type(op.Get())(float(qy[0]), *[float(x) for x in qy[1:]]))
            try:
                world.reset()
            except AttributeError:
                out["status"] = "attach_reset_failed"
                return out
            world.play()
            fr.set_world_pose(position=b, orientation=yaw_quat(yaw))
            fr.set_joint_positions(qfull)
            fr.apply_action(ArticulationAction(joint_positions=qfull))
            hold(True)
            solver.get_kinematics_solver().set_robot_base_pose(b, yaw_quat(yaw))

            def gap():
                return float(np.linalg.norm((wmat(hand) @ p0)[:3] - (wmat(link) @ p1)[:3]))

            out["attach_gap_at_reset_m"] = gap()
            for _ in range(60):
                world.step(render=False)
            ee_now = np.asarray(solver.compute_end_effector_pose()[0], float)
            out["hand_vs_handle_after_reset_m"] = float(np.linalg.norm(ee_now - h))
            out["attach_gap_after_settle_m"] = gap()
            out["robot_base_check_m"] = float(np.linalg.norm((wmat(hand) @ T_rg_in_hand)[:3, 3] - ee_now))
            if (
                math.isfinite(out["hand_vs_handle_after_reset_m"])
                and out["hand_vs_handle_after_reset_m"] > OFF_HANDLE_M
            ):
                out.update(status="start_off_handle", uncounted=True)
                return out  # not counted, the next stance is searched
            contacts.update(on=True, asset=set(bodies), n=0, links=set())
            q_att = qobj()
            out["q_after_attach"] = q_att
            base_bodies = [x for x in bodies if x not in sub_links]
            Bpre = {x: wmat(bodies[x]) for x in base_bodies}

            def follow(s_from, s_to, max_ticks):
                s = s_from
                stepv = STEP_REV if J["kind"] == "revolute" else STEP_PRI
                direction = 1.0 if s_to >= s_from else -1.0
                lag_tol = LAG_STEPS * stepv
                ik_fail = 0
                ticks = 0
                track = []
                stall = 0
                err = 0.0
                lag = 0.0
                gmax = 0.0
                sat = 0.0
                forced = 0
                diverged = False
                reached = False
                while ticks < max_ticks:
                    ticks += 1
                    p_, R_ = ee_target(s, Rg0, w_)
                    ee = np.asarray(solver.compute_end_effector_pose()[0], float)
                    err = float(np.linalg.norm(ee - p_))
                    disp = sign * (qobj() - q_start)
                    if not (math.isfinite(disp) and math.isfinite(err)):
                        diverged = True
                        break
                    lag = abs(disp - s)
                    ok = err < tol and lag <= lag_tol  # hand at the target and the joint caught up
                    if (ok or stall >= 4) and (s - s_to) * direction < 0:
                        forced += 0 if ok else 1
                        s = s + direction * stepv
                        if (s - s_to) * direction > 0:
                            s = s_to
                        stall = 0
                        p_, R_ = ee_target(s, Rg0, w_)
                    else:
                        stall += 1
                    qi = ik(p_, R_)
                    qc = np.asarray(fr.get_joint_positions(), float)
                    if qi is None:
                        ik_fail += 1
                        arm = qc[:7]
                    else:
                        arm = qc[:7] + np.clip(qi - qc[:7], -0.06, 0.06)
                    fr.apply_action(ArticulationAction(joint_positions=np.r_[arm, 0.04, 0.04]))
                    for _ in range(TICK):
                        world.step(render=False)
                    if maxeff is not None:
                        try:
                            eff = np.abs(np.asarray(fr.get_measured_joint_efforts(), float).reshape(-1)[:7])
                            sat = max(sat, float(np.max(eff / np.maximum(maxeff[:7], 1e-6))))
                        except Exception:
                            pass
                    if ticks % 5 == 0:
                        g = gap()
                        gmax = max(gmax, g)
                        track.append(
                            (
                                ticks,
                                round(s, 4),
                                round(sign * (qobj() - q_start), 4),
                                round(err, 4),
                                round(g, 4),
                                round(lag, 4),
                            )
                            + (
                                (
                                    np.round(wmat(hand)[:3, 3], 3).tolist(),
                                    np.round(p_, 3).tolist(),
                                    np.round((wmat(link) @ p1)[:3], 3).tolist(),
                                    int(ik_fail),
                                )
                                if args.debug
                                else ()
                            )
                        )
                    if (
                        s - s_to
                    ) * direction >= 0:  # at the path end: stop once the hand and the joint are there (measured now)
                        e2 = float(
                            np.linalg.norm(
                                np.asarray(solver.compute_end_effector_pose()[0], float) - ee_target(s_to, Rg0, w_)[0]
                            )
                        )
                        if e2 < tol and abs(sign * (qobj() - q_start) - s_to) <= lag_tol:
                            reached = True
                            break
                    if time.time() - t0 > 900:
                        break
                return dict(
                    ticks=ticks,
                    ik_fail=ik_fail,
                    s_end=s,
                    last_err=err,
                    last_lag=lag,
                    forced_steps=forced,
                    reached=reached,
                    diverged=diverged,
                    attach_gap_max_m=gmax,
                    effort_ratio_max=round(sat, 3),
                    track=track if args.debug else track[-10:],
                )

            o = follow(0.0, stroke, 300)
            q_open = qobj()
            c = follow(stroke, 0.0, 300) if not o["diverged"] else dict(skipped="open_diverged", diverged=True)
            q_close = qobj()
            contacts["on"] = False
            drift = max(
                (float(np.linalg.norm(wmat(bodies[x])[:3, 3] - Bpre[x][:3, 3])) for x in base_bodies), default=0.0
            )
            frac_open = sign * (q_open - q_start) / stroke
            back = sign * (q_close - q_start) / stroke
            diverged = bool(
                o.get("diverged") or c.get("diverged") or not (math.isfinite(q_open) and math.isfinite(q_close))
            )
            out.update(
                q_open=q_open,
                q_close=q_close,
                open_fraction=frac_open,
                remaining_after_close=back,
                open=o,
                close=c,
                base_drift_m=drift,
                robot_asset_contacts=contacts["n"],
                contact_pairs=sorted(contacts["links"])[:10],
                diverged=diverged,
                success=bool(not diverged and frac_open >= 0.8 and back <= 0.2),
                status="ok",
            )
            return out

        seq = []
        counted = []
        st = first
        n_found = 0
        while st is not None:
            n_found += 1
            out = attempt(st)
            seq.append(out)
            if out.get("status") != "start_off_handle":
                counted.append(out)
                if out.get("success") or out.get("status") != "ok":
                    break
            if len(counted) >= MAX_COUNTED or time.time() - t0 > 900:
                break
            st = next(gen, None)
        placement_stats()
        rec.update(
            stances_found=n_found,
            uncounted_attempts=len(seq) - len(counted),
            diverged_attempts=sum(1 for x in counted if x.get("diverged")),
        )
        keys = (
            "placement",
            "open_fraction",
            "remaining_after_close",
            "success",
            "diverged",
            "uncounted",
            "robot_asset_contacts",
            "contact_pairs",
            "status",
            "hand_vs_handle_after_reset_m",
            "attach_gap_after_settle_m",
        ) + (("open", "close") if args.debug else ())
        attempts = [{k: x.get(k) for k in keys} for x in seq]
        if not counted:
            rec["attempts"] = attempts
            rec["status"] = "no_valid_start"
            return rec
        best = next((x for x in counted if x.get("success")), None)
        if best is None:  # prefer an attempt that did not diverge
            fin = [x for x in counted if x.get("status") == "ok" and not x.get("diverged")]
            best = (
                max(fin, key=lambda x: x.get("open_fraction") if x.get("open_fraction") is not None else -9)
                if fin
                else counted[0]
            )
        rec.update(best)
        rec["attempts"] = attempts
        rec["status"] = best.get("status", "ok")
        return rec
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


INF = OUT / "inflight"
INF.mkdir(exist_ok=True)
for job in todo:
    t0 = time.time()
    mk = INF / (key(job) + ".json")
    prev = json.load(open(mk)).get("attempts", 0) if mk.exists() else 0
    if prev >= 2:  # this job took the process down twice: record it and move on
        rec = dict(
            method=job["method"],
            source_id=job["source_id"],
            job_joint=job.get("joint"),
            joint=job.get("joint"),
            status="process_crash",
            attempts=prev,
        )
    else:
        json.dump(dict(attempts=prev + 1, worker=args.worker), open(mk, "w"))
        try:
            rec = run(job, t0)
        except Exception as ex:
            rec = dict(
                method=job["method"],
                source_id=job["source_id"],
                job_joint=job.get("joint"),
                joint=job.get("joint"),
                status="infrastructure_error",
                error=repr(ex)[:400],
                traceback=traceback.format_exc()[-1500:],
            )
    rec["seconds"] = round(time.time() - t0, 1)
    rec["worker"] = args.worker
    rec.update(code="stage2_open_close.py", code_sha256=CODE_SHA[:16], criteria="criteria.json")
    with open(RES, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    try:
        mk.unlink()
    except FileNotFoundError:
        pass
    print(
        json.dumps(
            {
                k: rec.get(k)
                for k in (
                    "method",
                    "source_id",
                    "joint",
                    "status",
                    "open_fraction",
                    "remaining_after_close",
                    "success",
                    "seconds",
                    "error",
                )
            }
        ),
        flush=True,
    )
app.close()
