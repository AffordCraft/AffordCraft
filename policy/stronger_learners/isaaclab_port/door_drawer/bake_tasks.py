"""Bake the ten single-asset tasks (registered run v0.167) into Isaac Lab inputs.

Read-only on the registered run.  For every task this writes
  baked/<asset_id>/object.usda  clean copy of the asset root (defaultPrim /Object,
                                no physicsScene, no utility floor, root ops cleared)
  baked/<asset_id>/task.json    placement, held-out states and success parameters
and baked/franka.json with the robot links/joints/drives.

Placement comes from the registered episode_000 records of the v0.167 evaluation
(case_result.json, authored_root_frame_composition.json), so the asset sits exactly
where the paper's runner put it.  Run with a python that has pxr (usd-core).
Inputs: $AFFORDCRAFT_RUNS (run root holding the registered run and its delivery table) and
$AFFORDCRAFT_FRANKA_USD (the Franka USD of the registered runs).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

R = Path(os.environ["AFFORDCRAFT_RUNS"])
RUN = R / "exp3-complete-robot-tasks-v0-167/feedback-denoising-training-001"
EVAL = RUN / "execution-001/evaluation/trained_vla"
FRANKA = Path(os.environ["AFFORDCRAFT_FRANKA_USD"])
DEFAULT_ROBOT_Q = [0.0, -0.161037389, 0.0, -2.44459747, 0.0, 2.2267522, math.pi / 4.0, 0.04, 0.04]


def mat_to_pose(m: Gf.Matrix4d):
    m = Gf.Matrix4d(m)
    t = m.ExtractTranslation()
    r = m.RemoveScaleShear().ExtractRotationQuat()
    im = r.GetImaginary()
    return [float(t[0]), float(t[1]), float(t[2])], [float(r.GetReal()), float(im[0]), float(im[1]), float(im[2])]


def pose_to_mat(pos, quat_wxyz):
    q = Gf.Quatd(float(quat_wxyz[0]), Gf.Vec3d(*[float(x) for x in quat_wxyz[1:]]))
    m = Gf.Matrix4d(1.0)
    m.SetRotateOnly(q)
    m.SetTranslateOnly(Gf.Vec3d(*[float(x) for x in pos]))
    return m


def remap_targets(layer: Sdf.Layer, mapping: list[tuple[str, str]]):
    def fix(path: Sdf.Path) -> Sdf.Path:
        s = str(path)
        for old, new in mapping:
            if s == old or s.startswith(old + "/") or s.startswith(old + "."):
                return Sdf.Path(new + s[len(old) :])
        return path

    def fix_list(lp):
        for attr in ("explicitItems", "prependedItems", "appendedItems", "addedItems"):
            try:
                items = list(getattr(lp, attr))
            except Exception:
                continue
            if not items:
                continue
            new = [fix(p) for p in items]
            if new != items:
                setattr(lp, attr, new)

    def visit(path):
        spec = layer.GetObjectAtPath(path)
        if isinstance(spec, Sdf.RelationshipSpec):
            fix_list(spec.targetPathList)
        elif isinstance(spec, Sdf.AttributeSpec):
            fix_list(spec.connectionPathList)

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)


def check_targets(stage: Usd.Stage) -> list[str]:
    bad = []
    for p in stage.Traverse():
        for r in p.GetRelationships():
            for t in r.GetTargets():
                if not stage.GetObjectAtPath(t):
                    bad.append(f"{r.GetPath()} -> {t}")
    return bad


def hull_points(points: np.ndarray, limit: int = 1500) -> np.ndarray:
    if len(points) <= limit:
        return points
    try:
        from scipy.spatial import ConvexHull

        hull = points[ConvexHull(points).vertices]
        if len(hull) <= limit:
            return hull
        points = hull
    except Exception:
        pass
    rng = np.random.default_rng(0)
    idx = rng.choice(len(points), size=limit, replace=False)
    lo, hi = points.min(0), points.max(0)
    keep = points[idx]
    # keep the extreme points so the AABB is exact
    ext = [points[np.argmin(points[:, k])] for k in range(3)] + [points[np.argmax(points[:, k])] for k in range(3)]
    return np.vstack([keep, np.asarray(ext)])


def inspect_franka(out: Path):
    st = Usd.Stage.Open(str(FRANKA))
    dp = st.GetDefaultPrim()
    info = {"usd": str(FRANKA), "default_prim": str(dp.GetPath()), "joints": [], "links": [], "articulation_roots": []}
    for p in st.Traverse():
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            info["articulation_roots"].append(
                {
                    "path": str(p.GetPath()),
                    "self_collisions": p.GetAttribute("physxArticulation:enabledSelfCollisions").Get(),
                    "pos_iters": p.GetAttribute("physxArticulation:solverPositionIterationCount").Get(),
                    "vel_iters": p.GetAttribute("physxArticulation:solverVelocityIterationCount").Get(),
                }
            )
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            info["links"].append(str(p.GetPath()))
        if p.IsA(UsdPhysics.Joint):
            kind = (
                "angular" if p.IsA(UsdPhysics.RevoluteJoint) else "linear" if p.IsA(UsdPhysics.PrismaticJoint) else None
            )
            rec = {"path": str(p.GetPath()), "type": p.GetTypeName()}
            if kind:
                d = UsdPhysics.DriveAPI(p, kind)
                rec.update(
                    stiffness=d.GetStiffnessAttr().Get() if d else None,
                    damping=d.GetDampingAttr().Get() if d else None,
                    max_force=d.GetMaxForceAttr().Get() if d else None,
                    drive_type=d.GetTypeAttr().Get() if d else None,
                    lower=p.GetAttribute("physics:lowerLimit").Get(),
                    upper=p.GetAttribute("physics:upperLimit").Get(),
                    max_vel=p.GetAttribute("physxJoint:maxJointVelocity").Get(),
                )
            info["joints"].append(rec)
    dp_path = info["default_prim"]
    info["link_rel_paths_all"] = [p[len(dp_path) + 1 :] for p in info["links"] if p.startswith(dp_path + "/")]
    coll = []
    for lp in info["links"]:
        prim = st.GetPrimAtPath(lp)
        n = sum(1 for q in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()) if q.HasAPI(UsdPhysics.CollisionAPI))
        if n > 0:
            coll.append(lp)
    info["collision_links"] = coll
    # links that can touch anything; contact filters on shapeless bodies are not used
    info["link_rel_paths"] = [p[len(dp_path) + 1 :] for p in coll if p.startswith(dp_path + "/")]
    (out / "franka.json").write_text(json.dumps(info, indent=1, default=str))
    return info


def episode_dirs():
    """first registered held-out episode of every asset that has a case_result (blocked ones have none)"""
    found = {}
    for d in sorted(glob.glob(str(EVAL / "gpu_*/assets/*"))):
        a = os.path.basename(d)
        for k in range(20):
            ep = Path(d) / "worker/episodes" / a / f"episode_{k:03d}"
            if (ep / "task_spec.json").exists() and (ep / "episode/case_result.json").exists():
                found[a] = ep
                break
    return found


def bake_task(asset_id: str, ep: Path, heldout: list[dict], out: Path):
    spec = json.loads((ep / "task_spec.json").read_text())
    case = json.loads((ep / "episode/case_result.json").read_text())
    comp_file = ep / "episode/authored_root_frame_composition.json"
    comp = json.loads(comp_file.read_text()) if comp_file.exists() else None
    cmd = json.loads((ep / "exact_command.json").read_text())["argv"]

    def arg(name, cast=float, default=None):
        return cast(cmd[cmd.index(name) + 1]) if name in cmd else default

    asset_path = spec["asset_path"]

    def find_key(d, key):
        if isinstance(d, dict):
            if key in d:
                return d[key]
            for v in d.values():
                r = find_key(v, key)
                if r is not None:
                    return r
        return None

    root_path = find_key(case, "root_prim")
    articulated = spec["asset_role"] == "articulated"
    src = Sdf.Layer.FindOrOpen(asset_path)
    stage = Usd.Stage.Open(asset_path)
    root = stage.GetPrimAtPath(root_path)
    assert root.IsValid(), root_path

    # ---- clean USD -------------------------------------------------------
    task_dir = out / asset_id
    task_dir.mkdir(parents=True, exist_ok=True)
    usd_out = task_dir / "object.usda"
    if usd_out.exists():
        usd_out.unlink()
    dst = Sdf.Layer.CreateNew(str(usd_out))
    Sdf.CopySpec(src, Sdf.Path(root_path), dst, Sdf.Path("/Object"))
    mapping = [(root_path, "/Object")]
    world = stage.GetPrimAtPath("/World")
    for child in world.GetChildren():
        if child.GetTypeName() == "Material" and not str(child.GetPath()).startswith(root_path + "/"):
            Sdf.CopySpec(src, child.GetPath(), dst, Sdf.Path("/Object/" + child.GetName()))
            mapping.append((str(child.GetPath()), "/Object/" + child.GetName()))
    removed = []
    for util in spec.get("duplicate_validation_support_paths", []):
        if util.startswith(root_path + "/"):
            rel = util[len(root_path) + 1 :]
            parent = dst.GetPrimAtPath(Sdf.Path("/Object/" + rel).GetParentPath())
            name = rel.rsplit("/", 1)[-1]
            if parent and name in parent.nameChildren:
                del parent.nameChildren[name]
                removed.append(util)
    remap_targets(dst, mapping)
    root_spec = dst.GetPrimAtPath("/Object")
    for prop in list(root_spec.properties):
        if prop.name.startswith("xformOp") or prop.name == "xformOpOrder":
            root_spec.RemoveProperty(prop)
    dst.defaultPrim = "Object"
    dst.Save()
    # set stage metadata (z-up, meters)
    st2 = Usd.Stage.Open(str(usd_out))
    UsdGeom.SetStageUpAxis(st2, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st2, 1.0)
    st2.GetRootLayer().Save()

    # ---- geometry in the clean frame (root at identity) -----------------
    st2 = Usd.Stage.Open(str(usd_out))
    bad_targets = check_targets(st2)
    cache = UsdGeom.XformCache()
    bodies = [p for p in st2.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    body_recs = {}
    for b in bodies:
        bm = cache.GetLocalToWorldTransform(b)
        pts = []
        cpts = []
        for p in Usd.PrimRange(b):
            if not p.IsA(UsdGeom.Mesh):
                continue
            raw = UsdGeom.Mesh(p).GetPointsAttr().Get() or []
            if not raw:
                continue
            m = cache.GetLocalToWorldTransform(p) * bm.GetInverse()
            arr = np.asarray([list(m.Transform(Gf.Vec3d(*map(float, q)))) for q in raw], dtype=np.float64)
            if p.GetName().startswith("visual_"):
                pts.append(arr)
            elif p.GetName().startswith("collision_"):
                cpts.append(arr)
        vis = np.vstack(pts) if pts else np.zeros((0, 3))
        col = np.vstack(cpts) if cpts else np.zeros((0, 3))
        pos, quat = mat_to_pose(bm)
        rel_name = str(b.GetPath())[len("/Object/") :]
        body_recs[rel_name] = {
            "name": b.GetName(),
            "pose_in_root": {"pos": pos, "quat_wxyz": quat},
            "visual_points_body": hull_points(vis).round(6).tolist() if len(vis) else [],
            "visual_aabb_body": [vis.min(0).tolist(), vis.max(0).tolist()] if len(vis) else None,
            "collision_aabb_body": [col.min(0).tolist(), col.max(0).tolist()] if len(col) else None,
            "motion_type": b.GetAttribute("i2ia:motionType").Get(),
            "mass": b.GetAttribute("physics:mass").Get(),
        }

    joints = []
    for j in st2.Traverse():
        if not j.IsA(UsdPhysics.Joint):
            continue
        kind = (
            "revolute"
            if j.IsA(UsdPhysics.RevoluteJoint)
            else (
                "prismatic"
                if j.IsA(UsdPhysics.PrismaticJoint)
                else "fixed" if j.IsA(UsdPhysics.FixedJoint) else j.GetTypeName()
            )
        )
        b0 = [str(x) for x in UsdPhysics.Joint(j).GetBody0Rel().GetTargets()]
        b1 = [str(x) for x in UsdPhysics.Joint(j).GetBody1Rel().GetTargets()]
        rec = {
            "name": j.GetName(),
            "path": str(j.GetPath()),
            "type": kind,
            "body0": b0,
            "body1": b1,
            "lower": j.GetAttribute("physics:lowerLimit").Get(),
            "upper": j.GetAttribute("physics:upperLimit").Get(),
            "axis": j.GetAttribute("physics:axis").Get(),
        }
        if kind in ("revolute", "prismatic"):
            k = "angular" if kind == "revolute" else "linear"
            sp = j.GetAttribute(f"state:position:{k}").Get()
            rec["authored_state_si"] = (
                (math.radians(sp) if kind == "revolute" else float(sp)) if sp is not None else 0.0
            )
            d = UsdPhysics.DriveAPI(j, k)
            rec["drive"] = {"stiffness": d.GetStiffnessAttr().Get(), "damping": d.GetDampingAttr().Get()} if d else None
            rec["joint_friction"] = j.GetAttribute("physxJoint:jointFriction").Get()
        joints.append(rec)

    # ---- placement from the registered run -------------------------------
    target_link_rel = spec["target_link"][len(root_path) + 1 :]
    target_body = body_recs[target_link_rel]
    if articulated:
        root_pos = find_key(case, "articulated_target_root_world_m")
        root_quat = comp["composed_root_orientation_wxyz"][0]
        root_m = pose_to_mat(root_pos, root_quat)
        # Isaac Lab writes the root *link* pose; the root link is the body of the world-fixed joint
        anchor = [j for j in joints if j["type"] == "fixed" and not j["body0"] and j["body1"]]
        assert len(anchor) == 1, anchor
        root_link_rel = anchor[0]["body1"][0][len("/Object/") :]
        rl = body_recs[root_link_rel]["pose_in_root"]
        link_m = pose_to_mat(rl["pos"], rl["quat_wxyz"]) * root_m
        init_pos, init_quat = mat_to_pose(link_m)
        movable = [j for j in joints if j["type"] in ("revolute", "prismatic")]
        target_joint_name = spec["target_joint"].rsplit("/", 1)[-1]
        placement = {
            "kind": "articulation",
            "root_prim_world": {"pos": root_pos, "quat_wxyz": root_quat},
            "root_link": root_link_rel,
            "root_link_world": {"pos": init_pos, "quat_wxyz": init_quat},
            "target_joint_name": target_joint_name,
            "movable_joints": [
                {"name": j["name"], "type": j["type"], "authored_state_si": j["authored_state_si"]} for j in movable
            ],
            "joint_index_registered": arg("--articulated-joint-index", int),
        }
        heldout_states = [float(e["initial_joint_position_si"]) for e in heldout]
        train_range = spec["initial_joint_range"]
    else:
        delta0 = find_key(case, "preplay_placement_delta_m")
        rot = spec.get("rigid_reset_rotation_xyz_deg")
        root_m = Gf.Matrix4d(1.0)
        if rot:
            # XformCommonAPI SetRotate with default RotationOrderXYZ
            rx = Gf.Matrix4d(1.0).SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), rot[0]))
            ry = Gf.Matrix4d(1.0).SetRotate(Gf.Rotation(Gf.Vec3d(0, 1, 0), rot[1]))
            rz = Gf.Matrix4d(1.0).SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), rot[2]))
            root_m = rx * ry * rz
        root_m.SetTranslateOnly(Gf.Vec3d(*delta0))
        bp = target_body["pose_in_root"]
        body_m = pose_to_mat(bp["pos"], bp["quat_wxyz"]) * root_m
        init_pos, init_quat = mat_to_pose(body_m)
        k_ep = int(ep.name.split("_")[-1])
        c0 = heldout[k_ep]["initial_center_world_m"]
        placement = {
            "kind": "rigid",
            "root_translate_ep0": delta0,
            "root_rotate_xyz_deg": rot,
            "body_world_ep0": {"pos": init_pos, "quat_wxyz": init_quat},
            "center_xy_ep0": c0,
            "reference_episode": ep.name,
            "note": "per-episode body xy = body_world_ep0.xy + (initial_center - center_xy_ep0)",
        }
        heldout_states = [list(map(float, e["initial_center_world_m"])) for e in heldout]
        train_range = spec["initial_center_range_world_m"]

    robot_q = spec.get("robot_initial_joint_positions") or DEFAULT_ROBOT_Q
    mount = spec.get("robot_mount", {})
    instruction = spec["instruction"]
    task = {
        "asset_id": asset_id,
        "task_id": spec["task_id"],
        "task_type": spec["task_type"],
        "role": spec["asset_role"],
        "instruction": instruction,
        "asset_path_original": asset_path,
        "asset_sha256": spec["asset_sha256"],
        "object_usd": str(usd_out),
        "root_prim_original": root_path,
        "removed_utility_prims": removed,
        "unresolved_relationship_targets": bad_targets,
        "bodies": body_recs,
        "joints": joints,
        "target_link": target_link_rel,
        "target_link_name": target_body["name"],
        "placement": placement,
        "heldout_initial_states": heldout_states,
        "heldout_seeds": [e["seed"] for e in heldout],
        "train_initial_range": train_range,
        "robot": {
            "usd": str(FRANKA),
            "base_pos": [arg("--franka-base-x"), arg("--franka-base-y"), arg("--franka-base-z")],
            "initial_q": list(map(float, robot_q)),
            "pedestal": {"min": mount["minimum"], "max": mount["maximum"]} if mount.get("required") else None,
            "action_limits": spec["action_limits"],
            "allowed_contact_links": [p.rsplit("/", 1)[-1] for p in spec["allowed_robot_contact_links"]],
        },
        "table": {"top_z": arg("--support-top-z"), "size": [3.0, 3.0, 0.05]},
        "control": {
            "physics_hz": spec["physics_hz"],
            "control_hz": spec["control_hz"],
            "control_steps": arg("--control-steps", int),
            "max_arm_step_rad": 0.06,
        },
        "success": {
            "target_region_world_m": spec.get("target_region_world_m"),
            "region_tolerance_m": spec["region_tolerance_m"],
            "target_joint_range": spec.get("target_joint_range"),
            "initial_joint_range": spec.get("initial_joint_range"),
            "initial_center_range_world_m": spec.get("initial_center_range_world_m"),
            "joint_limits": {k.rsplit("/", 1)[-1]: v for k, v in spec["joint_limits"].items()},
            "joint_limit_tolerance": spec["joint_limit_tolerance"],
            "hold_duration_s": spec["hold_duration_s"],
            "max_hold_linear_speed_m_s": spec["max_hold_linear_speed_m_s"],
            "max_hold_angular_speed_rad_s": spec["max_hold_angular_speed_rad_s"],
            "support_top_z_m": spec["support_top_z_m"],
            "drop_tolerance_m": spec["drop_tolerance_m"],
            "max_penetration_m": spec["max_penetration_m"],
            "operation_region_link_local": spec.get("operation_region"),
            "contact_roi_tolerance_m": spec["contact_roi_tolerance_m"],
            "release_required": "release" in instruction.lower(),
            "time_budget_s": spec["time_budget_s"],
            "forbidden_object_fixture": bool(spec.get("forbidden_object_fixture_paths")),
        },
        "paper_result_v0167": None,
    }
    (task_dir / "task.json").write_text(json.dumps(task, indent=1))
    return task


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    franka = inspect_franka(a.out)
    evalcfg = json.loads((RUN / "evaluation_configuration.json").read_text())
    heldout = {x["asset_id"]: x["heldout_episodes"] for x in evalcfg["assets"]}
    results = {}
    import csv

    with open(R / "exp3-complete-robot-tasks-v0-167/complete-delivery-001/per_asset_results.csv") as f:
        for row in csv.DictReader(f):
            results[row["asset_id"]] = {
                "untrained": int(row["untrained_success"]),
                "trained": int(row["trained_success"]),
                "denominator": int(row["denominator"]),
                "trained_blocked": int(row["trained_blocked"]),
            }
    summary = []
    for asset_id, ep in episode_dirs().items():
        t = bake_task(asset_id, ep, heldout[asset_id], a.out)
        t["paper_result_v0167"] = results.get(asset_id)
        (a.out / asset_id / "task.json").write_text(json.dumps(t, indent=1))
        summary.append(
            {
                "asset_id": asset_id,
                "type": t["task_type"],
                "bodies": list(t["bodies"].keys()),
                "joints": [(j["name"], j["type"]) for j in t["joints"]],
                "placement": t["placement"]["kind"],
                "paper": t["paper_result_v0167"],
            }
        )
    (a.out / "bake_summary.json").write_text(json.dumps({"franka": franka, "tasks": summary}, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
