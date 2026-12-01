"""Train the state-based PPO policy on one single-asset task, then evaluate the final checkpoint
on the task's 20 frozen held-out initial states (no checkpoint selection).

    run_isaaclab.sh train_ppo.py --task_dir baked/<asset_id> --out runs/<asset_id>/seed0 \
        --num_envs 256 --max_iterations 600 --device cuda:2 --headless
"""

import argparse
import json
import os
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task_dir", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--max_iterations", type=int, default=600)
parser.add_argument("--steps_per_env", type=int, default=32)
parser.add_argument(
    "--episode_s", type=float, default=0.0, help="0 = the task budget (control_steps / control_hz), as in evaluation"
)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument(
    "--train_max_pen",
    type=float,
    default=0.0,
    help="fatal penetration limit in training only (m); evaluation keeps the task's",
)
parser.add_argument("--eval_only", default="", help="checkpoint to evaluate instead of training")
parser.add_argument(
    "--replay", default="", help="json from export_replay.py: replay the paper's episodes in this environment"
)
parser.add_argument(
    "--table",
    default="port",
    choices=["port", "paper", "static"],
    help="support (table, pedestal) properties, see port_env.build_cfg",
)
parser.add_argument(
    "--bounce", type=float, default=None, help="physics-scene bounce threshold (m/s); default Isaac Lab's 0.5"
)
parser.add_argument("--ccd", type=int, default=0, help="physics-scene CCD flag")
parser.add_argument("--obj_tweak", default="", help="diagnostic object physics tweaks, see port_env.build_cfg")
parser.add_argument(
    "--rigid_rule", default="paper", choices=["paper", "legacy"], help="push tasks: see port_env module docstring"
)
parser.add_argument(
    "--settled",
    default="auto",
    help="push tasks: bake_settled.py json; auto = settled/<asset>.json next to this script, none = unsettled start",
)
parser.add_argument(
    "--push_h_frac", type=float, default=None, help="push tasks: approach point height fraction (default port_env's)"
)
parser.add_argument(
    "--dev_eval",
    type=int,
    default=0,
    help="push tasks, with --eval_only: evaluate on this many training-range starts instead of the held-out states",
)
parser.add_argument("--dev_seed", type=int, default=777, help="seed of the --dev_eval start centres")
parser.add_argument("--entropy_coef", type=float, default=0.002)
parser.add_argument("--init_noise_std", type=float, default=0.6)
# push tasks: teacher push height, hull bounds, teacher-state starts, warm start
parser.add_argument(
    "--push_rule", default="frac", choices=["frac", "teacher"], help="push tasks: reward push height rule (port_env)"
)
parser.add_argument(
    "--hull", type=int, default=0, help="push tasks: bounds from the convex-hull vertices (geometry/<asset>.json)"
)
parser.add_argument("--start_bank", default="", help="training: teacher.py bank.pt")
parser.add_argument("--start_bank_frac", type=float, default=0.0, help="training: share of resets from teacher states")
parser.add_argument(
    "--bc", default="", help="training: teacher.py demos.pt; warm start (actor: actions, critic: returns) before PPO"
)
parser.add_argument("--bc_epochs", type=int, default=60)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
# One GPU only (like the scenes runner's SimulationApp config): SimulationApp defaults to multi_gpu=True, which on
# hosts with an IOMMU runs a CUDA peer-to-peer validation that aborts the process.
AppLauncher._SIM_APP_CFG_TYPES["max_gpu_count"] = [int]
args.multi_gpu = False
args.max_gpu_count = 1
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import faulthandler  # noqa: E402
import torch  # noqa: E402

faulthandler.enable()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from port_env import PortEnv, build_cfg  # noqa: E402


def load(task_dir):
    task = json.load(open(os.path.join(task_dir, "task.json")))
    franka = json.load(open(os.path.join(os.path.dirname(os.path.abspath(task_dir)), "franka.json")))
    return task, franka


def make_cfg(task, franka, n, mode, episode_s):
    cfg = build_cfg(task, franka, n, mode, episode_s, args.table, args.bounce, bool(args.ccd), args.obj_tweak)
    cfg.rigid_rule = args.rigid_rule
    if task["placement"]["kind"] != "articulation" and args.settled != "none":
        f = (
            args.settled
            if args.settled != "auto"
            else os.path.join(os.path.dirname(os.path.abspath(__file__)), "settled", task["asset_id"] + ".json")
        )
        cfg.settled = json.load(open(f))
        assert cfg.settled["asset_id"] == task["asset_id"]
    if args.push_h_frac is not None:
        cfg.push_h_frac = args.push_h_frac
    if task["placement"]["kind"] != "articulation" and (args.push_rule != "frac" or args.hull):
        from push_common import apply_push_settings

        apply_push_settings(
            cfg, task, os.path.dirname(os.path.abspath(__file__)), push_rule=args.push_rule, hull=bool(args.hull)
        )
    return cfg


def bc_warm_start(policy, path, epochs, out):
    """actor: mean action of the teacher (MSE), critic: the teacher episodes' discounted returns (MSE); both through the
    observation normalisers, which first take the demo observations"""
    d = torch.load(path, map_location="cpu")
    obs, act, ret = d["obs"].float(), d["act"].float(), d["ret"].float()
    if policy.actor_obs_normalization:
        policy.actor_obs_normalizer.update(obs)
    if policy.critic_obs_normalization:
        policy.critic_obs_normalizer.update(obs)
    opt_a = torch.optim.Adam(policy.actor.parameters(), lr=1e-3)
    opt_c = torch.optim.Adam(policy.critic.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(0)
    n = obs.shape[0]
    log = []
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        la = lc = 0.0
        for i in range(0, n, 256):
            b = perm[i : i + 256]
            with torch.no_grad():
                xa = policy.actor_obs_normalizer(obs[b])
                xc = policy.critic_obs_normalizer(obs[b])
            loss_a = ((policy.actor(xa) - act[b]) ** 2).mean()
            loss_c = ((policy.critic(xc).squeeze(-1) - ret[b]) ** 2).mean()
            opt_a.zero_grad()
            loss_a.backward()
            opt_a.step()
            opt_c.zero_grad()
            loss_c.backward()
            opt_c.step()
            la += float(loss_a) * len(b)
            lc += float(loss_c) * len(b)
        log.append({"epoch": ep, "actor_mse": la / n, "critic_mse": lc / n})
    json.dump(
        {"demos": path, "samples": n, "episodes": int(d["ep"].max()) + 1, "epochs": epochs, "log": log},
        open(os.path.join(out, "bc_warm_start.json"), "w"),
        indent=1,
    )
    print("BC", json.dumps(log[-1]))


def evaluate(wrapped, env, policy, task, out, label):
    """env has 20 envs; env i starts from held-out state i; deterministic actions; paper budget 360 steps."""
    n = env.num_envs
    obs = wrapped.get_observations()
    t0 = time.time()
    for _ in range(int(env.max_episode_length) + 2):
        with torch.inference_mode():
            act = policy(obs)
        obs, _, _, _ = wrapped.step(act)
        if (env.outcome[:, 0] >= 0).all():
            break
    names = {
        0: "success",
        1: "forbidden_collision",
        2: "object_dropped",
        3: "joint_out_of_limits",
        4: "robot_action_out_of_range",
        5: "excessive_penetration",
        9: "budget_exhausted",
    }
    rows = []
    cats = ("robot_object", "robot_support", "object_support")
    dev = env.cfg.dev_centres
    for i in range(n):
        o = env.outcome[i].tolist()
        rows.append(
            {
                "heldout_index": i,
                "seed": None if dev else task["heldout_seeds"][i],
                "initial_state": dev[i] if dev else task["heldout_initial_states"][i],
                "dev_start": bool(dev),
                "success": bool(o[0] > 0.5),
                "outcome": names.get(int(o[1]), str(o[1])),
                "control_steps": int(o[2]),
                "contact_seen": bool(o[3] > 0.5),
                "final_metric": o[4],
                "goal_at_end": bool(o[5] > 0.5),
                "pen_mm": {c: round(float(env.pen_cat[i, k]) * 1000.0, 3) for k, c in enumerate(cats)},
                "first_fatal_pen": (
                    None
                    if int(env.pen_fatal_step[i]) < 0
                    else {"control_step": int(env.pen_fatal_step[i]), "category": cats[int(env.pen_fatal_cat[i])]}
                ),
            }
        )
    summ = {
        "asset_id": task["asset_id"],
        "task_id": task["task_id"],
        "label": label,
        "successes": sum(r["success"] for r in rows),
        "denominator": n,
        "paper_v0167": task.get("paper_result_v0167"),
        "wall_s": round(time.time() - t0, 1),
        "outcomes": {k: sum(1 for r in rows if r["outcome"] == k) for k in sorted(set(r["outcome"] for r in rows))},
    }
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"eval_{label}_episodes.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + chr(10))
    json.dump(summ, open(os.path.join(out, f"eval_{label}_summary.json"), "w"), indent=1)
    print("EVAL", json.dumps(summ))
    return summ


def main():
    task, franka = load(args.task_dir)
    if not args.episode_s:
        args.episode_s = task["control"]["control_steps"] / task["control"]["control_hz"]
    os.makedirs(args.out, exist_ok=True)
    device = args.device if args.device else "cuda:0"
    from isaaclab_rl.rsl_rl import (
        RslRlOnPolicyRunnerCfg,
        RslRlPpoActorCriticCfg,
        RslRlPpoAlgorithmCfg,
        RslRlVecEnvWrapper,
    )
    from rsl_rl.runners import OnPolicyRunner

    agent = RslRlOnPolicyRunnerCfg(
        seed=args.seed,
        device=device,
        num_steps_per_env=args.steps_per_env,
        max_iterations=args.max_iterations,
        save_interval=100,
        experiment_name="ppo_" + task["asset_id"],
        obs_groups={"policy": ["policy"], "critic": ["policy"]},
        clip_actions=1.0,
        policy=RslRlPpoActorCriticCfg(
            init_noise_std=args.init_noise_std,
            actor_obs_normalization=True,
            critic_obs_normalization=True,
            actor_hidden_dims=[256, 256, 128],
            critic_hidden_dims=[256, 256, 128],
            activation="elu",
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=args.entropy_coef,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=3e-4,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
    )
    if args.replay:
        n = len(task["heldout_initial_states"])
        cfg = make_cfg(task, franka, n, "eval", task["control"]["control_steps"] / task["control"]["control_hz"])
        cfg.sim.device = device
        cfg.seed = 12345
        env = PortEnv(cfg)
        rec = json.load(open(args.replay))
        T = max(len(e["targets"]) for e in rec["episodes"].values())
        tgt = torch.tensor(task["robot"]["initial_q"]).repeat(n, T, 1)
        length = torch.ones(n, dtype=torch.long)
        for i in range(n):
            e = rec["episodes"].get(str(i))
            if e:
                tgt[i, : len(e["targets"])] = torch.tensor(e["targets"])
                length[i] = len(e["targets"])
        env.set_replay(tgt.to(device), length.to(device))
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        label = "replay_" + rec["variant"]
        evaluate(wrapped, env, lambda obs: torch.zeros(n, 8, device=device), task, args.out, label)
        rows = [json.loads(line) for line in open(os.path.join(args.out, f"eval_{label}_episodes.jsonl"))]
        cmp = []
        for r in rows:
            e = rec["episodes"].get(str(r["heldout_index"]))
            if e:
                cmp.append(
                    {
                        "i": r["heldout_index"],
                        "paper_success": e["success"],
                        "paper_reasons": e["reasons"],
                        "paper_steps": len(e["targets"]),
                        "port_success": r["success"],
                        "port_outcome": r["outcome"],
                        "port_steps": r["control_steps"],
                        "port_final_metric": r["final_metric"],
                        "paper_roi_dist_mm": e.get("roi_dist_mm"),
                        "paper_touch_states": e.get("touch_states"),
                        "port_roi_dist_mm": float(env.roi_dist[r["heldout_index"]]) * 1000.0,
                        "port_touch_substeps": int(env.touch_steps[r["heldout_index"]]),
                        "port_pen_mm": r["pen_mm"],
                        "port_first_fatal_pen": r["first_fatal_pen"],
                        "paper_pen_mm": e.get("pen_mm"),
                    }
                )
        agree = sum(c["paper_success"] == c["port_success"] for c in cmp)
        out = {
            "asset_id": task["asset_id"],
            "variant": rec["variant"],
            "table": args.table,
            "bounce": args.bounce,
            "ccd": args.ccd,
            "obj_tweak": args.obj_tweak,
            "rigid_rule": args.rigid_rule,
            "settled": args.settled,
            "device": device,
            "agreement": agree,
            "episodes": len(cmp),
            "paper_successes": sum(c["paper_success"] for c in cmp),
            "port_successes": sum(c["port_success"] for c in cmp),
            "rows": cmp,
        }
        json.dump(out, open(os.path.join(args.out, f"replay_compare_{rec['variant']}.json"), "w"), indent=1)
        print("REPLAY", json.dumps({k: v for k, v in out.items() if k != "rows"}))
        env.close()
        return
    if args.eval_only:
        n = len(task["heldout_initial_states"])
        cfg = make_cfg(task, franka, n, "eval", task["control"]["control_steps"] / task["control"]["control_hz"])
        if args.dev_eval:
            rng = task["success"]["initial_center_range_world_m"]
            g = torch.Generator().manual_seed(args.dev_seed)
            u = torch.rand(args.dev_eval, 2, generator=g)
            lo, hi = torch.tensor(rng["min"]), torch.tensor(rng["max"])
            n = args.dev_eval
            cfg = make_cfg(task, franka, n, "eval", task["control"]["control_steps"] / task["control"]["control_hz"])
            cfg.dev_centres = (lo + (hi - lo) * u).tolist()
        cfg.sim.device = device
        cfg.seed = 12345
        env = PortEnv(cfg)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=device)
        runner.load(args.eval_only)
        policy = runner.get_inference_policy(device=device)
        label = ("dev%d_seed%d_" % (args.dev_eval, args.dev_seed) if args.dev_eval else "") + os.path.splitext(
            os.path.basename(args.eval_only)
        )[0]
        evaluate(wrapped, env, policy, task, args.out, label)
        env.close()
        return
    cfg = make_cfg(task, franka, args.num_envs, "train", args.episode_s)
    cfg.sim.device = device
    cfg.seed = args.seed
    cfg.train_max_pen = args.train_max_pen
    cfg.start_bank = args.start_bank
    cfg.start_bank_frac = args.start_bank_frac
    env = RslRlVecEnvWrapper(PortEnv(cfg), clip_actions=agent.clip_actions)
    runner = OnPolicyRunner(env, agent.to_dict(), log_dir=args.out, device=device)
    if args.bc:
        bc_warm_start(runner.alg.policy, args.bc, args.bc_epochs, args.out)
    t0 = time.time()
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
    train_s = time.time() - t0
    cands = sorted(
        [f for f in os.listdir(args.out) if f.startswith("model_") and f.endswith(".pt")], key=lambda f: int(f[6:-3])
    )
    json.dump(
        {
            "train_s": train_s,
            "iterations": args.max_iterations,
            "num_envs": args.num_envs,
            "env_steps": args.max_iterations * args.num_envs * args.steps_per_env,
            "final_checkpoint": os.path.join(args.out, cands[-1]) if cands else None,
            "torch_peak_gib": (
                torch.cuda.max_memory_allocated(device) / 2**30 if str(device).startswith("cuda") else None
            ),
        },
        open(os.path.join(args.out, "train_summary.json"), "w"),
        indent=1,
    )
    print("TRAIN_DONE", train_s)
    env.close()


if __name__ == "__main__":
    import traceback

    try:
        main()
    except BaseException:
        msg = traceback.format_exc()
        print("FATAL_PY", msg, flush=True)
        os.makedirs(args.out, exist_ok=True)
        open(os.path.join(args.out, "error.txt"), "w").write(msg)
        sys.stdout.flush()
        os._exit(1)
    simulation_app.close()
