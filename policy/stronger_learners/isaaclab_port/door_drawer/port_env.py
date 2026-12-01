"""The ten single-asset tasks (registered run v0.167; Appendix "Single-asset manipulation tasks") as a
vectorised Isaac Lab environment for a state-based learner (PPO).

Same as the paper: asset USD (clean copy of the registered file), placement, robot
(franka_flat.usd, same base pose and initial joints), table and pedestal, 60 Hz physics
with 10 Hz control, the paper's action pipeline (joint target clipped to the action limits,
then moved at most 0.06 rad per tick from the measured joints, whole vector scaled as in
limit_target), the 20 frozen held-out initial states and the success predicate of
i2ia.tasks.complete_robot_precision: correct operation contact, goal held stable for 2 s,
release where the instruction asks for it; fatal on forbidden contact, penetration above
max_penetration_m, drop, object joint-limit violation or a robot action out of range.
Contacts and fatal conditions are checked at every 60 Hz physics step, goal and stability at 10 Hz.

Different from the paper: the policy observes privileged object state (pose, joint,
goal) instead of the camera image and outputs one target increment per tick (integrated
on the previous target) instead of eight-step chunks; on the push tasks the gripper stays
closed (as in the paper's push episodes) and the eighth action is unused; PhysX runs on
the GPU in Isaac Lab instead of the single-scene runner.

Import only after the Isaac Sim app is running.
"""

from __future__ import annotations

import json
import math

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.utils import configclass

EPS_FORCE = 6e-4  # N; the paper's impulse floor 1e-5 N s at 60 Hz
MAX_SEPARATION = 1e-3  # m; the paper's maximum_contact_separation_m
ACTION_EPS = 1e-6  # rad; float32 rounding of target = q + f * delta (the paper's check runs in float64)
ARM = [f"panda_joint{i}" for i in range(1, 8)]
FINGERS = ["panda_finger_joint1", "panda_finger_joint2"]


def qconj(q):
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


def qrot(q, v):
    w = q[..., :1]
    xyz = q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def qrot_inv(q, v):
    return qrot(qconj(q), v)


def qmul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


@configclass
class PortEnvCfg(DirectRLEnvCfg):
    decimation = 6
    episode_length_s = 25.0
    action_space = 8
    observation_space = 60
    state_space = 0
    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 60.0,
        render_interval=6,
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.5, dynamic_friction=0.5, restitution=0.0),
        physx=PhysxCfg(
            solver_type=1,
            gpu_max_rigid_contact_count=2**23,
            gpu_max_rigid_patch_count=2**21,
            gpu_found_lost_pairs_capacity=2**23,
            gpu_found_lost_aggregate_pairs_capacity=2**26,
            gpu_total_aggregate_pairs_capacity=2**23,
        ),
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=256, env_spacing=4.0, replicate_physics=True)
    robot: ArticulationCfg = None
    obj_art: ArticulationCfg = None
    obj_rigid: RigidObjectCfg = None
    table: RigidObjectCfg = None
    pedestal: RigidObjectCfg = None
    sensor_cfgs: dict = None
    task: dict = None
    franka: dict = None
    mode: str = "train"  # "train" samples initial states, "eval" uses the frozen held-out states
    train_max_pen: float = 0.0  # > 0: fatal penetration limit used in training only (evaluation keeps the task's limit)
    hold_steps: int = 21  # 2.0 s at 10 Hz: 21 consecutive good samples span 2.0 s
    # reward: potential-based shaping terms (differences of a state potential, so hovering near the goal
    # earns nothing and the shaping cannot change which policy is optimal) plus success / failure terms
    w_approach: float = 10.0  # per metre of distance gained to the handle / push point
    w_progress: float = 5.0  # full task progress (initial joint range -> goal, or 0.15 m towards the region)
    w_goal: float = 1.0  # entering (+) / leaving (-) the goal set
    w_hold: float = 2.0  # stable-hold counter progress towards the 2 s requirement
    w_release: float = 1.0  # tasks that require release: steps without touching while the goal holds
    w_contact: float = 0.5  # first operation contact inside the region of interest
    w_time: float = 0.005
    w_action: float = 0.0005
    w_success: float = 10.0
    w_fail: float = 5.0
    w_pen: float = 1.0  # per centimetre of penetration above 2 mm (fatal above max_penetration_m)


def build_cfg(task: dict, franka: dict, num_envs: int, mode: str, episode_s: float) -> PortEnvCfg:
    cfg = PortEnvCfg()
    cfg.task = task
    cfg.franka = franka
    cfg.mode = mode
    cfg.scene.num_envs = num_envs
    cfg.episode_length_s = episode_s
    rob = task["robot"]
    q = rob["initial_q"]
    jp = {ARM[i]: float(q[i]) for i in range(7)}
    jp.update({FINGERS[0]: float(q[7]), FINGERS[1]: float(q[8])})
    cfg.robot = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=rob["usd"], activate_contact_sensors=False),
        init_state=ArticulationCfg.InitialStateCfg(pos=tuple(rob["base_pos"]), rot=(1.0, 0.0, 0.0, 0.0), joint_pos=jp),
        actuators={
            "arm": ImplicitActuatorCfg(joint_names_expr=["panda_joint[1-7]"], stiffness=None, damping=None),
            "hand": ImplicitActuatorCfg(joint_names_expr=["panda_finger_joint.*"], stiffness=None, damping=None),
        },
    )
    pl = task["placement"]
    if pl["kind"] == "articulation":
        jpos = {m["name"]: float(m["authored_state_si"]) for m in pl["movable_joints"]}
        jpos[pl["target_joint_name"]] = float(task["heldout_initial_states"][0])
        cfg.obj_art = ArticulationCfg(
            prim_path="/World/envs/env_.*/Object",
            spawn=sim_utils.UsdFileCfg(usd_path=task["object_usd"], activate_contact_sensors=True),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=tuple(pl["root_link_world"]["pos"]), rot=tuple(pl["root_link_world"]["quat_wxyz"]), joint_pos=jpos
            ),
            actuators={"passive": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=None, damping=None)},
        )
    else:
        cfg.obj_rigid = RigidObjectCfg(
            prim_path="/World/envs/env_.*/Object",
            spawn=sim_utils.UsdFileCfg(usd_path=task["object_usd"], activate_contact_sensors=True),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=tuple(pl["body_world_ep0"]["pos"]), rot=tuple(pl["body_world_ep0"]["quat_wxyz"])
            ),
        )
    top = task["table"]["top_z"]
    size = task["table"]["size"]
    kin = sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True)
    cfg.table = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Table",
        spawn=sim_utils.CuboidCfg(
            size=tuple(size),
            rigid_props=kin,
            mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            activate_contact_sensors=True,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.25, 0.22, 0.18)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, top - size[2] / 2.0)),
    )
    ped = rob["pedestal"]
    if ped:
        lo, hi = ped["min"], ped["max"]
        cfg.pedestal = RigidObjectCfg(
            prim_path="/World/envs/env_.*/Pedestal",
            spawn=sim_utils.CuboidCfg(
                size=tuple(h - l for l, h in zip(lo, hi)),
                rigid_props=kin,
                mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                activate_contact_sensors=True,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.32, 0.35, 0.36)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple((l + h) / 2.0 for l, h in zip(lo, hi))),
        )
    robot_links = ["/World/envs/env_.*/Robot/" + n for n in franka["link_rel_paths"]]
    obj_bodies = ["/World/envs/env_.*/Object/" + rel for rel in task["bodies"].keys()]
    sensors = {
        "target": ContactSensorCfg(
            prim_path="/World/envs/env_.*/Object/" + task["target_link"],
            filter_prim_paths_expr=robot_links,
            history_length=6,
            track_contact_points=True,
            max_contact_data_count_per_prim=64,
        ),
        "table": ContactSensorCfg(
            prim_path="/World/envs/env_.*/Table",
            filter_prim_paths_expr=robot_links + obj_bodies,
            history_length=6,
            max_contact_data_count_per_prim=64,
        ),
    }
    for k, rel in enumerate(task["bodies"].keys()):
        if rel != task["target_link"]:
            sensors[f"other{k}"] = ContactSensorCfg(
                prim_path="/World/envs/env_.*/Object/" + rel,
                filter_prim_paths_expr=robot_links,
                history_length=6,
                max_contact_data_count_per_prim=64,
            )
    if ped:
        sensors["pedestal"] = ContactSensorCfg(
            prim_path="/World/envs/env_.*/Pedestal",
            filter_prim_paths_expr=robot_links + obj_bodies,
            history_length=6,
            max_contact_data_count_per_prim=64,
        )
    cfg.sensor_cfgs = sensors
    cfg.observation_space = 56 if pl["kind"] == "articulation" else 63
    return cfg


class PortEnv(DirectRLEnv):
    cfg: PortEnvCfg

    def __init__(self, cfg: PortEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        t = cfg.task
        self.task = t
        self.articulated = t["placement"]["kind"] == "articulation"
        self.ctrl_dt = cfg.sim.dt * cfg.decimation
        dev = self.device
        N = self.num_envs
        # robot indices
        self.arm_ids = self._robot.find_joints(ARM, preserve_order=True)[0]
        self.finger_ids = self._robot.find_joints(FINGERS, preserve_order=True)[0]
        lim = t["robot"]["action_limits"]
        self.act_lo = torch.tensor(lim["min"], device=dev)
        self.act_hi = torch.tensor(lim["max"], device=dev)
        self.hand_idx = self._robot.find_bodies("panda_hand")[0][0]
        self.lf_idx = self._robot.find_bodies("panda_leftfinger")[0][0]
        self.rf_idx = self._robot.find_bodies("panda_rightfinger")[0][0]
        link_names = [p.rsplit("/", 1)[-1] for p in cfg.franka["link_rel_paths"]]
        allowed = set(t["robot"]["allowed_contact_links"])
        self.allowed_mask = torch.tensor([n in allowed for n in link_names], device=dev)
        self.allowed_ids = self.allowed_mask.nonzero().squeeze(-1)
        self.n_links = len(link_names)
        # object
        s = t["success"]
        if self.articulated:
            self.tj = self._obj.find_joints(t["placement"]["target_joint_name"])[0][0]
            self.tl = self._obj.find_bodies(t["target_link_name"])[0][0]
            self.obj_joint_names = self._obj.joint_names
            lims = s["joint_limits"]
            tol = s["joint_limit_tolerance"]
            self.jlim_ids = [self._obj.find_joints(n)[0][0] for n in lims]
            self.jlim_lo = torch.tensor([lims[n][0] - tol for n in lims], device=dev)
            self.jlim_hi = torch.tensor([lims[n][1] + tol for n in lims], device=dev)
            self.goal_lo, self.goal_hi = s["target_joint_range"]
            self.init_lo, self.init_hi = s["initial_joint_range"]
            tjtype = [j for j in t["joints"] if j["name"] == t["placement"]["target_joint_name"]][0]["type"]
            self.stable_q_speed = (
                s["max_hold_angular_speed_rad_s"] if tjtype == "revolute" else s["max_hold_linear_speed_m_s"]
            )
            self.default_obj_q = self._obj.data.default_joint_pos.clone()
            roi = s["operation_region_link_local"]
            self.roi_lo = torch.tensor(roi["min"], device=dev) - s["contact_roi_tolerance_m"]
            self.roi_hi = torch.tensor(roi["max"], device=dev) + s["contact_roi_tolerance_m"]
            self.handle_local = (torch.tensor(roi["min"], device=dev) + torch.tensor(roi["max"], device=dev)) / 2.0
        else:
            body = t["bodies"][t["target_link"]]
            self.vis_pts = torch.tensor(body["visual_points_body"], device=dev, dtype=torch.float32)
            roi = s["operation_region_link_local"]
            self.roi_lo = torch.tensor(roi["min"], device=dev) - s["contact_roi_tolerance_m"]
            self.roi_hi = torch.tensor(roi["max"], device=dev) + s["contact_roi_tolerance_m"]
            reg = s["target_region_world_m"]
            self.reg_lo = torch.tensor(reg["min"], device=dev)
            self.reg_hi = torch.tensor(reg["max"], device=dev)
            self.reg_tol = s["region_tolerance_m"]
            self.goal_c = (self.reg_lo + self.reg_hi) / 2.0
            self.goal_half = (self.reg_hi - self.reg_lo) / 2.0
            rng = s["initial_center_range_world_m"]
            self.c_lo = torch.tensor(rng["min"], device=dev)
            self.c_hi = torch.tensor(rng["max"], device=dev)
            self.c0 = torch.tensor(t["placement"]["center_xy_ep0"], device=dev)
            self.drop_z = s["support_top_z_m"] - s["drop_tolerance_m"]
            aabb = body["visual_aabb_body"]
            self.obj_half_xy = 0.5 * max(aabb[1][0] - aabb[0][0], aabb[1][1] - aabb[0][1])
            self.obj_h = aabb[1][2] - aabb[0][2]
        self.release_required = bool(s["release_required"])
        self.max_pen = float(s["max_penetration_m"])
        if cfg.mode == "train" and cfg.train_max_pen > 0:
            self.max_pen = float(cfg.train_max_pen)
        self.step_rad = float(t["control"]["max_arm_step_rad"])
        self._karange = torch.arange(64, device=dev).unsqueeze(0)
        self._substep = 0
        self._pen_step = torch.zeros(N, device=dev)
        self._jl_step = torch.zeros(N, dtype=torch.bool, device=dev)
        self._drop_step = torch.zeros(N, dtype=torch.bool, device=dev)
        self._op_step = torch.zeros(N, dtype=torch.bool, device=dev)
        self.roi_dist = torch.full((N,), float("inf"), device=dev)  # replay diagnostics, first episode only
        self.touch_steps = torch.zeros(N, dtype=torch.long, device=dev)
        self.act_out = torch.zeros(N, dtype=torch.bool, device=dev)
        self.replay = None
        self.max_lin = s["max_hold_linear_speed_m_s"]
        self.max_ang = s["max_hold_angular_speed_rad_s"]
        self.heldout = t["heldout_initial_states"]
        # buffers
        self.actions = torch.zeros(N, 8, device=dev)
        self.prev_actions = torch.zeros(N, 8, device=dev)
        self.contact_seen = torch.zeros(N, dtype=torch.bool, device=dev)
        self.hold = torch.zeros(N, dtype=torch.long, device=dev)
        self.since_contact = torch.full((N,), 10_000, dtype=torch.long, device=dev)
        self.prev_metric = torch.zeros(N, device=dev)
        self.success = torch.zeros(N, dtype=torch.bool, device=dev)
        self.failed = torch.zeros(N, dtype=torch.bool, device=dev)
        self.fail_code = torch.zeros(N, dtype=torch.long, device=dev)  # 1 forbidden, 2 drop, 3 joint limit
        self.first_contact_bonus = torch.zeros(N, dtype=torch.bool, device=dev)
        self.prev_phi_a = torch.zeros(N, device=dev)
        self.prev_goal = torch.zeros(N, device=dev)
        self.prev_hold = torch.zeros(N, device=dev)
        self.prev_rel = torch.zeros(N, device=dev)
        self.fresh = torch.ones(N, dtype=torch.bool, device=dev)
        self.ep_succ_ema = torch.zeros((), device=dev)
        self.ep_fail_ema = torch.zeros((), device=dev)
        self.ep_done_count = 0
        self.ep_index = torch.arange(N, device=dev) % max(1, len(self.heldout))
        self.arm_targets = torch.zeros(N, 7, device=dev)
        self.finger_targets = torch.zeros(N, 2, device=dev)
        self.tcp_offset = torch.tensor([0.0, 0.0, 0.1034], device=dev)
        self._step_info = {}
        # eval bookkeeping: first episode of every env (-1 = not finished yet)
        self.outcome = torch.full(
            (N, 6), -1.0, device=dev
        )  # success, fail_code, steps, contact_seen, final metric, goal

    # ------------------------------------------------------------------ scene
    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot
        if self.cfg.obj_art is not None:
            self._obj = Articulation(self.cfg.obj_art)
            self.scene.articulations["object"] = self._obj
        else:
            self._obj = RigidObject(self.cfg.obj_rigid)
            self.scene.rigid_objects["object"] = self._obj
        self._table = RigidObject(self.cfg.table)
        self.scene.rigid_objects["table"] = self._table
        if self.cfg.pedestal is not None:
            self._pedestal = RigidObject(self.cfg.pedestal)
            self.scene.rigid_objects["pedestal"] = self._pedestal
        self._sensors = {}
        for name, scfg in self.cfg.sensor_cfgs.items():
            sensor = ContactSensor(scfg)
            self.scene.sensors[name] = sensor
            self._sensors[name] = sensor
        self.scene.clone_environments(copy_from_source=False)
        light = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.8, 0.8, 0.8))
        light.func("/World/Light", light)

    # ---------------------------------------------------------------- actions
    def set_replay(self, targets, lengths):
        """targets (N, T, 9): recorded joint targets of the paper's episodes, sent unchanged; the last one is held"""
        self.replay = targets
        self.replay_len = lengths
        self._env_ar = torch.arange(self.num_envs, device=self.device)

    def _pre_physics_step(self, actions: torch.Tensor):
        self.prev_actions[:] = self.actions
        self.actions = actions.clone().clamp(-1.0, 1.0)
        self._substep = 0
        self._pen_step.zero_()
        self._jl_step.zero_()
        self._drop_step.zero_()
        self._op_step.zero_()
        if self.replay is not None:
            k = torch.minimum(self.episode_length_buf, self.replay_len - 1)
            tgt = self.replay[self._env_ar, k]
            self.arm_targets = tgt[:, :7]
            self.finger_targets = tgt[:, 7:]
            self.act_out = (
                (self.arm_targets < self.act_lo[:7] - ACTION_EPS) | (self.arm_targets > self.act_hi[:7] + ACTION_EPS)
            ).any(dim=-1)
            return
        q_arm = self._robot.data.joint_pos[:, self.arm_ids]
        # requested target = previous target + increment; then the paper's pipeline: clip to the action limits,
        # then limit_target (whole delta scaled so that no joint moves more than 0.06 rad from the measured joints)
        req = self.arm_targets + self.step_rad * self.actions[:, :7]
        req = torch.max(torch.min(req, self.act_hi[:7]), self.act_lo[:7])
        delta = req - q_arm
        f = (self.step_rad / delta.abs().amax(dim=-1, keepdim=True).clamp_min(1e-9)).clamp(max=1.0)
        self.arm_targets = q_arm + f * delta
        self.act_out = (
            (self.arm_targets < self.act_lo[:7] - ACTION_EPS) | (self.arm_targets > self.act_hi[:7] + ACTION_EPS)
        ).any(dim=-1)
        w = 0.02 * (self.actions[:, 7:8] + 1.0) if self.articulated else torch.zeros_like(self.actions[:, 7:8])
        self.finger_targets = torch.cat([w, w], dim=-1).clamp(0.0, 0.04)

    def _apply_action(self):
        if self._substep > 0:  # state after the previous physics step of this control step
            self._accumulate_fatal()
        self._substep += 1
        self._robot.set_joint_position_target(self.arm_targets, joint_ids=self.arm_ids)
        self._robot.set_joint_position_target(self.finger_targets, joint_ids=self.finger_ids)

    def _gather(self, sensor):
        """PhysX contact data of the sensor's filtered pairs: flat buffers, buffer index (pairs, K) and validity"""
        forces, points, _, sep, cnt, start = sensor.contact_physx_view.get_contact_data(dt=self.physics_dt)
        sep = sep.reshape(-1)
        idx = (start.reshape(-1, 1).long() + self._karange).clamp(0, max(sep.numel() - 1, 0))
        return (
            forces.reshape(-1).abs(),
            points.reshape(-1, 3),
            sep,
            idx,
            self._karange < cnt.reshape(-1, 1).long(),
        )  # forces come negative

    def _accumulate_fatal(self):
        """what the paper checks at every physics step: penetration, operation contact, object joint limits, drop"""
        for name, sensor in self._sensors.items():
            forces, points, sep, idx, valid = self._gather(sensor)
            vals = torch.where(valid, sep[idx], torch.full(idx.shape, float("inf"), device=sep.device))
            pen = -vals.amin(dim=1).view(self.num_envs, -1).amin(dim=1)
            self._pen_step = torch.max(self._pen_step, pen.clamp_min(0.0))
            if name == "target":
                # operation contact: an allowed link touching the target inside the region of interest (link-local)
                ids = idx.view(self.num_envs, self.n_links, -1)[:, self.allowed_ids]
                ok = valid.view(self.num_envs, self.n_links, -1)[:, self.allowed_ids]
                tp, tq = self._target_pose()
                pts = points[ids]
                local = qrot_inv(tq[:, None, None, :].expand(*pts.shape[:3], 4), pts - tp[:, None, None, :])
                ok = ok & (forces[ids] > EPS_FORCE) & (sep[ids] <= MAX_SEPARATION)
                if self.replay is not None:
                    d = torch.max(self.roi_lo - local, local - self.roi_hi).clamp_min(0.0).amax(dim=-1)
                    d = torch.where(ok, d, torch.full_like(d, float("inf"))).flatten(1).amin(dim=1)
                    live = self.outcome[:, 0] < 0
                    self.roi_dist = torch.where(live, torch.min(self.roi_dist, d), self.roi_dist)
                    self.touch_steps += (live & ok.flatten(1).any(dim=1)).long()
                ok = ok & ((local >= self.roi_lo) & (local <= self.roi_hi)).all(dim=-1)
                self._op_step |= ok.flatten(1).any(dim=1)
        if self.articulated:
            ql = self._obj.data.joint_pos[:, self.jlim_ids]
            self._jl_step |= ((ql < self.jlim_lo) | (ql > self.jlim_hi)).any(dim=1)
        else:
            lo, _ = self._aabb_xy()
            self._drop_step |= lo[:, 2] < self.drop_z

    # ------------------------------------------------------------- utilities
    def _tcp(self):
        hp = self._robot.data.body_pos_w[:, self.hand_idx]
        hq = self._robot.data.body_quat_w[:, self.hand_idx]
        return hp + qrot(hq, self.tcp_offset.expand_as(hp)), hp, hq

    def _target_pose(self):
        if self.articulated:
            return self._obj.data.body_pos_w[:, self.tl], self._obj.data.body_quat_w[:, self.tl]
        return self._obj.data.root_pos_w, self._obj.data.root_quat_w

    def _fmax(self, name):
        """max |F| over the substeps of the last control step: (N, n_filters)"""
        d = self._sensors[name].data
        f = d.force_matrix_w_history if d.force_matrix_w_history is not None else d.force_matrix_w.unsqueeze(1)
        return f.norm(dim=-1).amax(dim=1)[:, 0, :]

    def _contacts(self):
        L = self.n_links
        f_t = self._fmax("target")  # (N, L)
        forbidden = (f_t[:, ~self.allowed_mask] > EPS_FORCE).any(dim=1)
        allowed_touch = f_t[:, self.allowed_mask] > EPS_FORCE
        any_obj_touch = allowed_touch.any(dim=1)
        for name in self._sensors:
            if name.startswith("other"):
                f_o = self._fmax(name)
                forbidden |= (f_o > EPS_FORCE).any(dim=1)
        f_tab = self._fmax("table")
        forbidden |= (f_tab[:, :L] > EPS_FORCE).any(dim=1)
        support = (f_tab[:, L:] > EPS_FORCE).any(dim=1)
        if "pedestal" in self._sensors:
            f_p = self._fmax("pedestal")
            forbidden |= (f_p > EPS_FORCE).any(dim=1)  # robot or object on the robot mount
        return forbidden, any_obj_touch, support

    def _aabb_xy(self):
        p, q = self._obj.data.root_pos_w, self._obj.data.root_quat_w
        P = self.vis_pts.shape[0]
        w = p.unsqueeze(1) + qrot(
            q.unsqueeze(1).expand(-1, P, -1), self.vis_pts.unsqueeze(0).expand(p.shape[0], -1, -1)
        )
        w = w - self.scene.env_origins.unsqueeze(1)
        return w.amin(dim=1), w.amax(dim=1)

    # ------------------------------------------------------------- dones etc.
    def _get_dones(self):
        self._accumulate_fatal()  # last physics step of this control step
        forbidden, touch, support = self._contacts()
        op = self._op_step
        self.contact_seen |= op
        new_contact = op & ~self.first_contact_bonus
        self.first_contact_bonus |= op
        self.since_contact = torch.where(touch, torch.zeros_like(self.since_contact), self.since_contact + 1)
        if self.articulated:
            qo = self._obj.data.joint_pos
            qt = qo[:, self.tj]
            qd = self._obj.data.joint_vel[:, self.tj]
            goal = (qt >= self.goal_lo - 1e-8) & (qt <= self.goal_hi + 1e-8)
            w_link = self._obj.data.body_ang_vel_w[:, self.tl].norm(dim=-1)
            stable = (qd.abs() <= self.stable_q_speed) & (w_link <= self.max_ang)
            out_of_limits = self._jl_step.clone()
            dropped = torch.zeros_like(goal)
            metric = qt
        else:
            lo, hi = self._aabb_xy()
            goal = ((lo[:, :2] >= self.reg_lo - self.reg_tol) & (hi[:, :2] <= self.reg_hi + self.reg_tol)).all(dim=1)
            v = self._obj.data.root_lin_vel_w.norm(dim=-1)
            wv = self._obj.data.root_ang_vel_w.norm(dim=-1)
            stable = (v <= self.max_lin) & (wv <= self.max_ang) & support
            dropped = self._drop_step.clone()
            out_of_limits = torch.zeros_like(goal)
            c = self._obj.data.root_pos_w[:, :2] - self.scene.env_origins[:, :2]
            metric = (c - self.goal_c).norm(dim=-1)
        good = self.contact_seen & goal & stable
        if self.release_required:
            good = good & (self.since_contact >= self.cfg.hold_steps - 1)
        self.hold = torch.where(good, self.hold + 1, torch.zeros_like(self.hold))
        success = self.hold >= self.cfg.hold_steps
        pen = self._pen_step > self.max_pen
        fail = forbidden | dropped | out_of_limits | self.act_out | pen
        code = torch.where(
            forbidden,
            1,
            torch.where(
                dropped, 2, torch.where(out_of_limits, 3, torch.where(self.act_out, 4, torch.where(pen, 5, 0)))
            ),
        )
        self.success = success & ~fail
        self.failed = fail
        self.fail_code = torch.where(fail, code, self.fail_code)
        self._step_info = dict(
            goal=goal,
            stable=stable,
            metric=metric,
            new_contact=new_contact,
            op=op,
            touch=touch,
            release_ok=self.contact_seen & goal & stable,
        )
        terminated = self.success | self.failed
        truncated = self.episode_length_buf >= self.max_episode_length  # exactly control_steps actions per episode
        return terminated, truncated

    def _get_rewards(self):
        info = self._step_info
        tcp, _, _ = self._tcp()
        if self.articulated:
            tp, tq = self._target_pose()
            handle = tp + qrot(tq, self.handle_local.expand_as(tp))
            d = (tcp - handle).norm(dim=-1)
            span = max(self.init_hi - self.goal_hi, 1e-3)
            progress = (self.prev_metric - info["metric"]) / span
        else:
            p = self._obj.data.root_pos_w
            c = p[:, :2] - self.scene.env_origins[:, :2]
            to_goal = self.goal_c - c
            n = to_goal / to_goal.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            push_xy = p[:, :2] - n * (self.obj_half_xy - 0.01)  # just inside the object: reaching for it is pushing
            # the paper's successful pushes touch the upper part of the object with the hand
            push_z = (
                torch.full_like(p[:, 2], self.task["table"]["top_z"] + 0.75 * self.obj_h) + self.scene.env_origins[:, 2]
            )
            push = torch.cat([push_xy, push_z.unsqueeze(-1)], dim=-1)
            d = (tcp - push).norm(dim=-1)
            progress = (self.prev_metric - info["metric"]) / 0.15
        goal = info["goal"].float()
        # where release is required or the object has to come to rest, the hand has to stop following the target
        # once the goal holds, so the approach potential is switched off inside the goal set
        off = self.release_required or not self.articulated
        phi_a = torch.where(info["goal"], torch.zeros_like(d), -d) if off else -d
        hold_f = self.hold.float() / self.cfg.hold_steps
        if self.release_required:
            rel = (
                info["release_ok"].float()
                * self.since_contact.clamp(max=self.cfg.hold_steps - 1).float()
                / (self.cfg.hold_steps - 1)
            )
        else:
            rel = torch.zeros_like(d)
        keep = (~self.fresh).float()  # the first step after a reset has no valid previous potential
        r = keep * self.cfg.w_approach * (phi_a - self.prev_phi_a)
        r += keep * self.cfg.w_progress * progress
        r += self.cfg.w_goal * (goal - self.prev_goal)
        r += self.cfg.w_hold * (hold_f - self.prev_hold)
        r += self.cfg.w_release * (rel - self.prev_rel)
        r += self.cfg.w_contact * info["new_contact"].float()
        r -= self.cfg.w_time + self.cfg.w_action * (self.actions**2).sum(dim=-1)
        r -= self.cfg.w_pen * ((self._pen_step - 0.002) / 0.01).clamp_min(0.0)
        r += self.cfg.w_success * self.success.float() - self.cfg.w_fail * self.failed.float()
        self.prev_metric = info["metric"].clone()
        self.prev_phi_a = phi_a
        self.prev_goal = goal
        self.prev_hold = hold_f
        self.prev_rel = rel
        self.fresh[:] = False
        self.extras["log"] = {
            "ep_success_ema": self.ep_succ_ema.clone(),
            "ep_fail_ema": self.ep_fail_ema.clone(),
            "goal_frac": goal.mean(),
            "contact_seen_frac": self.contact_seen.float().mean(),
            "tcp_dist": d.mean(),
            "pen_mm_max": self._pen_step.max() * 1000.0,
        }
        return r

    # ------------------------------------------------------------------ reset
    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self._robot._ALL_INDICES
        if self.cfg.mode == "eval" and hasattr(self, "outcome"):
            steps = self.episode_length_buf[env_ids]
            fresh = (steps > 0) & (self.outcome[env_ids, 0] < 0)
            ids = env_ids[fresh]
            if len(ids):
                code = torch.where(self.failed[ids], self.fail_code[ids], torch.where(self.success[ids], 0, 9))
                metric = self._step_info.get("metric")
                goal = self._step_info.get("goal")
                self.outcome[ids, 0] = self.success[ids].float()
                self.outcome[ids, 1] = code.float()
                self.outcome[ids, 2] = steps[fresh].float()
                self.outcome[ids, 3] = self.contact_seen[ids].float()
                self.outcome[ids, 4] = metric[ids] if metric is not None else -1.0
                self.outcome[ids, 5] = goal[ids].float() if goal is not None else -1.0
        if self.cfg.mode == "train" and hasattr(self, "ep_succ_ema"):
            done = env_ids[self.episode_length_buf[env_ids] > 0]
            if len(done):
                a = 0.995 ** len(done)  # running mean over roughly the last 200 finished episodes
                self.ep_succ_ema = a * self.ep_succ_ema + (1 - a) * self.success[done].float().mean()
                self.ep_fail_ema = a * self.ep_fail_ema + (1 - a) * self.failed[done].float().mean()
                self.ep_done_count += len(done)
        super()._reset_idx(env_ids)
        n = len(env_ids)
        dev = self.device
        q0 = self._robot.data.default_joint_pos[env_ids].clone()
        self._robot.write_joint_state_to_sim(q0, torch.zeros_like(q0), env_ids=env_ids)
        self._robot.set_joint_position_target(q0, env_ids=env_ids)
        self.arm_targets[env_ids] = q0[:, self.arm_ids]
        self.finger_targets[env_ids] = q0[:, self.finger_ids]
        origins = self.scene.env_origins[env_ids]
        if self.cfg.mode == "eval":
            idx = self.ep_index[env_ids]
        if self.articulated:
            root = self._obj.data.default_root_state[env_ids].clone()
            root[:, :3] += origins
            self._obj.write_root_pose_to_sim(root[:, :7], env_ids=env_ids)
            self._obj.write_root_velocity_to_sim(torch.zeros_like(root[:, 7:]), env_ids=env_ids)
            qo = self.default_obj_q[env_ids].clone()
            if self.cfg.mode == "eval":
                qt = torch.tensor(self.heldout, device=dev)[idx]
            else:
                qt = self.init_lo + (self.init_hi - self.init_lo) * torch.rand(n, device=dev)
            qo[:, self.tj] = qt
            self._obj.write_joint_state_to_sim(qo, torch.zeros_like(qo), env_ids=env_ids)
            self.prev_metric[env_ids] = qt
        else:
            root = self._obj.data.default_root_state[env_ids].clone()
            if self.cfg.mode == "eval":
                cen = torch.tensor(self.heldout, device=dev)[idx]
            else:
                cen = self.c_lo + (self.c_hi - self.c_lo) * torch.rand(n, 2, device=dev)
            root[:, :2] += cen - self.c0
            root[:, :3] += origins
            root[:, 7:] = 0.0
            self._obj.write_root_pose_to_sim(root[:, :7], env_ids=env_ids)
            self._obj.write_root_velocity_to_sim(root[:, 7:], env_ids=env_ids)
            self.prev_metric[env_ids] = (cen - self.goal_c).norm(dim=-1)
        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.contact_seen[env_ids] = False
        self.first_contact_bonus[env_ids] = False
        self.hold[env_ids] = 0
        self.since_contact[env_ids] = 10_000
        self.prev_phi_a[env_ids] = 0.0
        self.prev_goal[env_ids] = 0.0
        self.prev_hold[env_ids] = 0.0
        self.prev_rel[env_ids] = 0.0
        self.fresh[env_ids] = True
        self.success[env_ids] = False
        self.failed[env_ids] = False
        self.fail_code[env_ids] = 0

    # ------------------------------------------------------------ observation
    def _get_observations(self):
        q = self._robot.data.joint_pos
        qd = self._robot.data.joint_vel
        o = self.scene.env_origins
        tcp, hp, hq = self._tcp()
        rob = [
            q[:, self.arm_ids],
            q[:, self.finger_ids] * 25.0,
            qd[:, self.arm_ids] * 0.2,
            tcp - o,
            hq,
            (self.arm_targets - q[:, self.arm_ids]) / self.step_rad,
        ]
        if self.articulated:
            tp, tq = self._target_pose()
            handle = tp + qrot(tq, self.handle_local.expand_as(tp))
            qo = self._obj.data.joint_pos[:, self.tj : self.tj + 1]
            qdo = self._obj.data.joint_vel[:, self.tj : self.tj + 1]
            obj = [qo, qdo, handle - o, handle - tcp, tp - o, tq]
        else:
            p = self._obj.data.root_pos_w
            qq = self._obj.data.root_quat_w
            lo, hi = self._aabb_xy()
            obj = [
                p - o,
                qq,
                self._obj.data.root_lin_vel_w,
                self._obj.data.root_ang_vel_w * 0.2,
                (p - tcp),
                lo[:, :2],
                hi[:, :2],
                self.goal_c.expand(p.shape[0], -1) - (p[:, :2] - o[:, :2]),
            ]
        flags = [
            self.contact_seen.float().unsqueeze(-1),
            (self.hold.float() / self.cfg.hold_steps).unsqueeze(-1),
            (self.episode_length_buf.float() / self.max_episode_length).unsqueeze(-1),
        ]
        obs = torch.cat(rob + obj + flags + [self.actions], dim=-1)
        return {"policy": torch.nan_to_num(obs).clamp(-10.0, 10.0)}
