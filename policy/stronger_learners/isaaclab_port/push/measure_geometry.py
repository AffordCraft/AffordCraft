"""Per push task, written to geometry/<asset_id>.json:
- robot at the initial pose (env 0 after reset): the TCP height above the lowest hand/finger collision point (tool_depth)
  and the lowest collision point of the wrist links panda_link5-7 above the TCP (wrist_offset), from the robot USD's
  collision geometry relative to each link and the link poses from PhysX; inputs of the paper teacher's contact height
  rule (tool_envelope_contact.support_clear_contact_height, wrist_clear_push_height_v0_1);
- the convex-hull vertices of the object's visual points (scipy) and a check that the bounds from them equal the bounds
  from all points over 20,000 random orientations (max abs difference, m).
usage: run_isaaclab.sh measure_geometry.py --task_dir <baked task> --out geometry"""

import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task_dir", required=True)
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
AppLauncher._SIM_APP_CFG_TYPES["max_gpu_count"] = [int]
args.multi_gpu = False
args.max_gpu_count = 1
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from port_env import PortEnv, build_cfg, qrot  # noqa: E402

WRIST = ("panda_link5", "panda_link6", "panda_link7")


def link_points(stage, link_path):
    """collision geometry points of one link in the link's frame (mesh points; other shapes: their box corners)"""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    root = stage.GetPrimAtPath(link_path)
    xc = UsdGeom.XformCache()
    bc = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide],
        useExtentsHint=False,
    )
    pts = []

    def in_collision(prim):
        p = prim
        while p and p != root:
            if p.HasAPI(UsdPhysics.CollisionAPI) or p.GetName() == "collisions":
                return True
            p = p.GetParent()
        return False

    it = iter(Usd.PrimRange(root, Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)))
    for prim in it:
        if prim != root and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            it.PruneChildren()
            continue
        if not in_collision(prim):
            continue
        if prim.IsA(UsdGeom.Mesh):
            m, _ = xc.ComputeRelativeTransform(prim, root)
            pts += [list(m.Transform(Gf.Vec3d(*p))) for p in (UsdGeom.Mesh(prim).GetPointsAttr().Get() or [])]
        elif prim.IsA(UsdGeom.Gprim):
            r = bc.ComputeRelativeBound(prim, root).ComputeAlignedRange()
            lo, hi = r.GetMin(), r.GetMax()
            pts += [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    return pts


def main():
    import omni.usd

    task = json.load(open(os.path.join(args.task_dir, "task.json")))
    franka = json.load(open(os.path.join(os.path.dirname(os.path.abspath(args.task_dir)), "franka.json")))
    cfg = build_cfg(
        task,
        franka,
        1,
        "eval",
        task["control"]["control_steps"] / task["control"]["control_hz"],
        "paper",
        0.2,
        True,
        "efei",
    )
    cfg.rigid_rule = "paper"
    cfg.settled = json.load(
        open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "settled", task["asset_id"] + ".json"))
    )
    cfg.sim.device = "cpu"
    env = PortEnv(cfg)
    env.reset()
    env.step(torch.zeros(1, 8))  # hold the initial pose for one step: link poses from PhysX
    stage = omni.usd.get_context().get_stage()
    robot = env._robot
    tcp, _, _ = env._tcp()
    tcp_z = float(tcp[0, 2])
    allowed = set(task["robot"]["allowed_contact_links"])
    per_link = {}
    for rel in franka["link_rel_paths"]:
        name = rel.rsplit("/", 1)[-1]
        pts = link_points(stage, "/World/envs/env_0/Robot/" + rel)
        if not pts:
            per_link[name] = None
            continue
        bi = robot.find_bodies(name)[0][0]
        p = robot.data.body_pos_w[0, bi]
        q = robot.data.body_quat_w[0, bi]
        P = torch.tensor(pts, dtype=torch.float32)
        w = p.unsqueeze(0) + qrot(q.unsqueeze(0).expand(len(pts), -1), P)
        per_link[name] = {"points": len(pts), "min_z_minus_tcp_m": float(w[:, 2].min()) - tcp_z}
    tool = [v["min_z_minus_tcp_m"] for k, v in per_link.items() if k in allowed and v]
    wrist = {k: v["min_z_minus_tcp_m"] for k, v in per_link.items() if k in WRIST and v}
    # hull of the visual points
    body = list(task["bodies"].values())[0]
    V = np.asarray(body["visual_points_body"], dtype=np.float64)
    hv = sorted(ConvexHull(V).vertices.tolist())
    H = torch.tensor(V[hv], dtype=torch.float32)
    A = torch.tensor(V, dtype=torch.float32)
    g = torch.Generator().manual_seed(0)
    qs = torch.randn(20000, 4, generator=g)
    qs = qs / qs.norm(dim=-1, keepdim=True)
    worst = 0.0
    for i in range(0, len(qs), 500):
        qq = qs[i : i + 500]
        wa = qrot(qq.unsqueeze(1).expand(-1, len(A), -1), A.unsqueeze(0).expand(len(qq), -1, -1))
        wh = qrot(qq.unsqueeze(1).expand(-1, len(H), -1), H.unsqueeze(0).expand(len(qq), -1, -1))
        worst = max(worst, float((wa.amin(1) - wh.amin(1)).abs().max()), float((wa.amax(1) - wh.amax(1)).abs().max()))
    out = {
        "asset_id": task["asset_id"],
        "tcp_z_initial_m": tcp_z,
        "tool_depth_m": -min(tool),
        "wrist_offset_m": min(wrist.values()),
        "wrist_link": min(wrist, key=wrist.get),
        "per_link": per_link,
        "visual_points": len(V),
        "hull_vertices": len(hv),
        "hull_bounds_max_abs_diff_m": worst,
        "hull_points_body": V[hv].tolist(),
    }
    os.makedirs(args.out, exist_ok=True)
    json.dump(out, open(os.path.join(args.out, task["asset_id"] + ".json"), "w"), indent=1)
    print("GEOM", json.dumps({k: v for k, v in out.items() if k not in ("hull_points_body", "per_link")}))
    print("LINKS", json.dumps(per_link))
    env.close()


if __name__ == "__main__":
    import traceback

    try:
        main()
    except BaseException:
        print("FATAL_PY", traceback.format_exc(), flush=True)
