"""Push-task settings shared by teacher.py and train_ppo.py."""

import json
import os

# the paper's task_spec.json: rigid_contact_height_policy = source_forbidden_wrist_envelope_v0_1 only for the bottle
WRIST_TASKS = {"rigid_00_bottle"}


def apply_push_settings(cfg, task, here, push_rule="teacher", hull=False):
    """push height rule, wrist rule for the bottle, measured tool geometry and hull points (geometry/<asset>.json)"""
    geo = json.load(open(os.path.join(here, "geometry", task["asset_id"] + ".json")))
    cfg.push_rule = push_rule
    cfg.push_wrist = task["asset_id"] in WRIST_TASKS
    cfg.tool_depth = float(geo["tool_depth_m"])
    cfg.wrist_offset = float(geo["wrist_offset_m"])
    if hull:
        assert geo["hull_bounds_max_abs_diff_m"] <= 1e-6, "hull bounds differ from the full point set"
        cfg.vis_pts_hull = geo["hull_points_body"]
    return geo
