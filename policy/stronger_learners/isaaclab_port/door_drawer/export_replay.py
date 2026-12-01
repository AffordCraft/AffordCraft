"""Export the paper's recorded joint targets of one task and one variant for train_ppo.py --replay.
usage: python3 export_replay.py <asset_id> <trained_vla|untrained_vla> <out.json>
Reads the v0.167 evaluation episodes (case_result.json: action_trace, sim_task_success, failure reasons)."""

import glob
import json
import os
import re
import sys

E = os.path.join(
    os.environ["AFFORDCRAFT_RUNS"],
    "exp3-complete-robot-tasks-v0-167/feedback-denoising-training-001/execution-001/evaluation",
)
asset, variant, out = sys.argv[1:4]
episodes = {}
for f in sorted(
    glob.glob(f"{E}/{variant}/gpu_*/assets/{asset}/worker/episodes/{asset}/episode_*/episode/case_result.json")
):
    i = int(re.search(r"episode_(\d+)/episode/case_result", f).group(1))
    d = json.load(open(f))
    tr = d.get("action_trace") or []
    if not tr:
        continue
    ev = d.get("complete_task_evaluation") or {}
    spec = json.load(open(f.rsplit("/episode/", 1)[0] + "/task_spec.json"))
    roi, tol = spec["operation_region"], spec["contact_roi_tolerance_m"]
    best, touch = float("inf"), 0
    for st in json.load(open(f.replace("case_result.json", "complete_task_raw_trace.json")))["states"]:
        hit = False
        for c in st["contacts"]:
            if (
                c.get("object_link") != spec["target_link"]
                or c.get("robot_link") not in spec["allowed_robot_contact_links"]
                or sum(x * x for x in c["impulse_world_ns"]) ** 0.5 < spec["minimum_contact_impulse_ns"]
                or c["separation_m"] > spec["maximum_contact_separation_m"]
            ):
                continue
            hit = True
            best = min(
                best,
                max(
                    max(a - tol - x, x - b - tol, 0.0)
                    for x, a, b in zip(c["point_link_local_m"], roi["min"], roi["max"])
                ),
            )
        touch += hit
    episodes[str(i)] = {
        "targets": [list(a["action"]) + list(a["gripper_action"]) for a in tr],
        "success": bool(d.get("sim_task_success")),
        "reasons": ev.get("failure_reasons", []),
        "roi_dist_mm": best * 1000.0 if best < 1e9 else None,
        "touch_states": touch,
    }
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
json.dump({"asset_id": asset, "variant": variant, "episodes": episodes}, open(out, "w"))
print(asset, variant, len(episodes), "episodes, paper successes", sum(e["success"] for e in episodes.values()))
