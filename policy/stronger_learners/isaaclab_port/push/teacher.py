"""Scripted push teacher in the port, training-range starts only (the env's own training resets,
seeded), the task's own 5 mm penetration limit. Waypoints as the paper's teacher: above and 14 cm behind the contact
point, lowered, 2.5 cm before the surface, push along the goal direction (reference 4 mm per step, at most 2 cm ahead of
the TCP, bounded lateral correction towards the object's centre line), then 8 cm back and 8 cm up and hold (the push stops once the bounds are 1.5 cm inside the region or the centre is within 5 mm of the goal centre along the push). Contact height
= the reward's push height (port_env._teacher_push_z). Damped least-squares IK on the TCP, hand orientation held.
Keeps successful episodes only:
  <out>/demos.pt  obs (as the policy sees them), actions, discounted returns (gamma 0.99), episode index
  <out>/bank.pt   per step of those episodes: robot q, qd, arm/finger targets, object pose (env frame) and velocity
  <out>/teacher_summary.json
usage: run_isaaclab.sh teacher.py --task_dir <baked task> --out <dir> --seed 555 [--num_envs 100 --want 100 --max_rounds 12]
       --table paper --bounce 0.2 --ccd 1 --obj_tweak efei"""

import argparse
import json
import os
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task_dir", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--seed", type=int, default=555)
parser.add_argument("--num_envs", type=int, default=100)
parser.add_argument("--want", type=int, default=100)
parser.add_argument("--max_rounds", type=int, default=12, help="at most this many x num_envs episodes")
parser.add_argument("--push_margin", type=float, default=0.015)
parser.add_argument("--table", default="paper")
parser.add_argument("--bounce", type=float, default=0.2)
parser.add_argument("--ccd", type=int, default=1)
parser.add_argument("--obj_tweak", default="efei")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
AppLauncher._SIM_APP_CFG_TYPES["max_gpu_count"] = [int]
args.multi_gpu = False
args.max_gpu_count = 1
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from port_env import PortEnv, build_cfg  # noqa: E402
from push_common import apply_push_settings  # noqa: E402
from isaaclab.utils.math import compute_pose_error  # noqa: E402

NAMES = {
    0: "success",
    1: "forbidden_collision",
    2: "object_dropped",
    3: "joint_out_of_limits",
    4: "robot_action_out_of_range",
    5: "excessive_penetration",
    9: "budget_exhausted",
}


def skew(r):
    z = torch.zeros_like(r[:, 0])
    return torch.stack(
        [
            torch.stack([z, -r[:, 2], r[:, 1]], -1),
            torch.stack([r[:, 2], z, -r[:, 0]], -1),
            torch.stack([-r[:, 1], r[:, 0], z], -1),
        ],
        1,
    )


def main():
    task = json.load(open(os.path.join(args.task_dir, "task.json")))
    franka = json.load(open(os.path.join(os.path.dirname(os.path.abspath(args.task_dir)), "franka.json")))
    n = args.num_envs
    cfg = build_cfg(
        task,
        franka,
        n,
        "train",
        task["control"]["control_steps"] / task["control"]["control_hz"],
        args.table,
        args.bounce,
        bool(args.ccd),
        args.obj_tweak,
    )
    cfg.rigid_rule = "paper"
    here = os.path.dirname(os.path.abspath(__file__))
    cfg.settled = json.load(open(os.path.join(here, "settled", task["asset_id"] + ".json")))
    apply_push_settings(cfg, task, here, push_rule="teacher", hull=False)
    cfg.train_max_pen = 0.0  # the task's own limit: kept episodes also pass evaluation's rule
    cfg.sim.device = "cpu"
    cfg.seed = args.seed
    torch.manual_seed(args.seed)
    env = PortEnv(cfg)
    dev = env.device
    snap = {}
    orig_dones = env._get_dones

    def dones_snap():
        res = orig_dones()
        snap["success"] = env.success.clone()
        snap["code"] = torch.where(
            env.failed,
            env.fail_code,
            torch.where(env.success, torch.zeros_like(env.fail_code), torch.full_like(env.fail_code, 9)),
        )
        return res

    env._get_dones = dones_snap
    obs = env.reset()[0]["policy"]
    robot = env._robot
    jac_idx = env.hand_idx - 1 if robot.is_fixed_base else env.hand_idx
    phase = torch.zeros(n, dtype=torch.long, device=dev)
    env.step(torch.zeros(n, 8, device=dev))  # hold the initial pose for one step: link poses from PhysX
    obs = env.reset()[0]["policy"]
    des_q = robot.data.body_quat_w[:, env.hand_idx].clone()  # every episode starts from the same initial joints
    push_ref = torch.zeros(n, 3, device=dev)
    retreat = torch.zeros(n, 3, device=dev)
    nv_ep = torch.zeros(n, 2, device=dev)  # push direction, fixed per episode (start centre -> goal centre)
    up = torch.tensor([0.0, 0.0, 1.0], device=dev)
    traj = [[] for _ in range(n)]
    kept, outcomes, episodes = [], {}, 0
    t0 = time.time()
    steps_max = args.max_rounds * int(env.max_episode_length)
    for _ in range(steps_max):
        o = env.scene.env_origins
        tcp, hp, hq = env._tcp()
        lo, hi = env._aabb_xy()
        c = (lo + hi) / 2.0
        to_goal = env.goal_c - c[:, :2]
        fresh = env.episode_length_buf == 0
        phase[fresh] = 0
        nv_ep = torch.where(fresh.unsqueeze(-1), to_goal / to_goal.norm(dim=-1, keepdim=True).clamp_min(1e-6), nv_ep)
        nv = nv_ep
        half_n = 0.5 * (nv[:, 0].abs() * (hi[:, 0] - lo[:, 0]) + nv[:, 1].abs() * (hi[:, 1] - lo[:, 1]))
        ch = env._teacher_push_z(lo, hi)
        nv3 = torch.cat([nv, torch.zeros_like(nv[:, :1])], -1)
        surf = torch.cat([c[:, :2] - nv * half_n.unsqueeze(-1), ch.unsqueeze(-1)], -1)
        contact = surf - 0.025 * nv3
        above = contact - 0.14 * nv3 + 0.12 * up
        behind = contact - 0.14 * nv3
        tcp_e = tcp - o
        adv0 = (phase == 0) & ((above - tcp_e).norm(dim=-1) < 0.015)
        adv1 = (phase == 1) & ((behind - tcp_e).norm(dim=-1) < 0.01)
        adv2 = (phase == 2) & ((contact - tcp_e).norm(dim=-1) < 0.008)
        inside = ((lo[:, :2] >= env.reg_lo + args.push_margin) & (hi[:, :2] <= env.reg_hi - args.push_margin)).all(-1)
        beyond = ((c[:, :2] - env.goal_c) * nv).sum(
            -1
        ) >= -0.005  # centre within 5 mm of the goal centre along the push
        adv3 = (phase == 3) & (inside | beyond)
        retreat = torch.where(adv3.unsqueeze(-1), tcp_e - 0.08 * nv3 + 0.08 * up, retreat)
        start_ref = tcp_e.clone()
        start_ref[:, 2] = ch
        push_ref = torch.where(adv2.unsqueeze(-1), start_ref, push_ref)
        phase = phase + (adv0 | adv1 | adv2 | adv3).long()
        lat = torch.stack([-nv[:, 1], nv[:, 0]], -1)
        err_lat = ((c[:, :2] - push_ref[:, :2]) * lat).sum(-1)
        dl = (0.2 * err_lat).clamp(-0.002, 0.002)
        adv_ref = push_ref + 0.004 * nv3 + torch.cat([lat * dl.unsqueeze(-1), torch.zeros_like(nv[:, :1])], -1)
        lead = ((adv_ref - tcp_e) * nv3).sum(-1)
        adv_ref = adv_ref - (lead - 0.02).clamp(min=0.0).unsqueeze(-1) * nv3
        adv_ref[:, 2] = ch
        push_ref = torch.where((phase == 3).unsqueeze(-1), adv_ref, push_ref)
        tgt = torch.where((phase == 0).unsqueeze(-1), above, torch.where((phase == 1).unsqueeze(-1), behind, contact))
        tgt = torch.where((phase == 3).unsqueeze(-1), push_ref, tgt)
        tgt = torch.where((phase == 4).unsqueeze(-1), retreat, tgt)
        e = tgt - tcp_e
        dist = e.norm(dim=-1)
        vmax = torch.where(phase == 3, torch.full_like(dist, 0.006), torch.full_like(dist, 0.012))
        e = e * (vmax / dist.clamp_min(1e-9)).clamp(max=1.0).unsqueeze(-1)
        J = robot.root_physx_view.get_jacobians()[:, jac_idx, :, :][:, :, env.arm_ids]
        Jl = J[:, :3] - torch.bmm(skew(tcp - hp), J[:, 3:])
        Jt = torch.cat([Jl, J[:, 3:]], 1)
        _, rot_err = compute_pose_error(hp, hq, hp, des_q, rot_error_type="axis_angle")
        err = torch.cat([e, 0.5 * rot_err.clamp(-0.05, 0.05)], -1)
        A = torch.bmm(Jt, Jt.transpose(1, 2)) + (0.05**2) * torch.eye(6, device=dev)
        dq = torch.bmm(Jt.transpose(1, 2), torch.linalg.solve(A, err.unsqueeze(-1))).squeeze(-1)
        q = robot.data.joint_pos
        act = torch.zeros(n, 8, device=dev)
        act[:, :7] = ((q[:, env.arm_ids] + dq - env.arm_targets) / env.step_rad).clamp(-1.0, 1.0)
        pose = torch.cat([env._obj.data.root_pos_w - o, env._obj.data.root_quat_w], -1)
        vel = torch.cat([env._obj.data.root_lin_vel_w, env._obj.data.root_ang_vel_w], -1)
        state = torch.cat([q, robot.data.joint_vel, env.arm_targets, env.finger_targets, pose, vel], -1)
        obs_t = obs.clone()
        res = env.step(act)
        obs, rew, term, trunc = res[0]["policy"], res[1], res[2], res[3]
        for i in range(n):
            traj[i].append((obs_t[i], act[i], float(rew[i]), state[i]))
        done = term | trunc
        for i in torch.nonzero(done).flatten().tolist():
            code = int(snap["code"][i]) if not bool(trunc[i]) or bool(term[i]) else 9
            outcomes[NAMES.get(code, str(code))] = outcomes.get(NAMES.get(code, str(code)), 0) + 1
            episodes += 1
            if bool(snap["success"][i]) and len(kept) < args.want:
                kept.append(traj[i])
            traj[i] = []
        if len(kept) >= args.want:
            break
    if not kept:
        raise RuntimeError("no successful teacher episode")
    obs_l, act_l, ret_l, ep_l, st_l = [], [], [], [], []
    for k, tr in enumerate(kept):
        g, rets = 0.0, []
        for _, _, r, _ in reversed(tr):
            g = r + 0.99 * g
            rets.append(g)
        rets.reverse()
        for (ob, a, _, st), gr in zip(tr, rets):
            obs_l.append(ob)
            act_l.append(a)
            ret_l.append(gr)
            ep_l.append(k)
            st_l.append(st)
    S = torch.stack(st_l)
    nq = robot.data.joint_pos.shape[1]
    os.makedirs(args.out, exist_ok=True)
    torch.save(
        {"obs": torch.stack(obs_l), "act": torch.stack(act_l), "ret": torch.tensor(ret_l), "ep": torch.tensor(ep_l)},
        os.path.join(args.out, "demos.pt"),
    )
    j = 0
    bank = {}
    for name, w in (("q", nq), ("qd", nq), ("arm_t", 7), ("fing_t", 2), ("obj_pose", 7), ("obj_vel", 6)):
        bank[name] = S[:, j : j + w].clone()
        j += w
    torch.save(bank, os.path.join(args.out, "bank.pt"))
    summ = {
        "asset_id": task["asset_id"],
        "seed": args.seed,
        "episodes": episodes,
        "kept": len(kept),
        "outcomes": outcomes,
        "kept_steps": len(obs_l),
        "mean_kept_len": len(obs_l) / len(kept),
        "wall_s": round(time.time() - t0, 1),
        "push_rule": "teacher",
        "push_wrist": cfg.push_wrist,
        "tool_depth": cfg.tool_depth,
        "wrist_offset": cfg.wrist_offset,
    }
    json.dump(summ, open(os.path.join(args.out, "teacher_summary.json"), "w"), indent=1)
    print("TEACHER", json.dumps(summ))
    env.close()


if __name__ == "__main__":
    import traceback

    try:
        main()
    except BaseException:
        print("FATAL_PY", traceback.format_exc(), flush=True)
