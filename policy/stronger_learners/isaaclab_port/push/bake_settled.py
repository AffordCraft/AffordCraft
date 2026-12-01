"""Settled start poses of the push tasks: the paper's runner lets the object settle under gravity for 180 physics steps
before the episode, so its state 0 is the settled pose. For every held-out episode this writes the target body's pose
at state 0 (translation of target_body_world_matrix_row_major, orientation from the same matrix, checked against
object_orientation_wxyz) and the object's bounds at state 0, from the trained_vla episodes (the settle is the same for
every policy). Pure python.
usage: python3 bake_settled.py <out_dir> <asset> [<asset> ...]"""

import glob
import json
import math
import os
import sys

E = os.path.join(
    os.environ["AFFORDCRAFT_RUNS"],
    "exp3-complete-robot-tasks-v0-167/feedback-denoising-training-001/" "execution-001/evaluation/trained_vla",
)
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "door_drawer", "baked")


def mat_to_quat(R):
    """rotation matrix (column-vector convention) -> wxyz"""
    t = R[0][0] + R[1][1] + R[2][2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2][1] - R[1][2]) / s, (R[0][2] - R[2][0]) / s, (R[1][0] - R[0][1]) / s
    elif R[0][0] > R[1][1] and R[0][0] > R[2][2]:
        s = math.sqrt(1.0 + R[0][0] - R[1][1] - R[2][2]) * 2
        w, x, y, z = (R[2][1] - R[1][2]) / s, 0.25 * s, (R[0][1] + R[1][0]) / s, (R[0][2] + R[2][0]) / s
    elif R[1][1] > R[2][2]:
        s = math.sqrt(1.0 + R[1][1] - R[0][0] - R[2][2]) * 2
        w, x, y, z = (R[0][2] - R[2][0]) / s, (R[0][1] + R[1][0]) / s, 0.25 * s, (R[1][2] + R[2][1]) / s
    else:
        s = math.sqrt(1.0 + R[2][2] - R[0][0] - R[1][1]) * 2
        w, x, y, z = (R[1][0] - R[0][1]) / s, (R[0][2] + R[2][0]) / s, (R[1][2] + R[2][1]) / s, 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z)
    q = [w / n, x / n, y / n, z / n]
    return q if q[0] >= 0 else [-c for c in q]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for asset in sys.argv[2:]:
        task = json.load(open(os.path.join(B, asset, "task.json")))
        eps = []
        for i in range(len(task["heldout_initial_states"])):
            f = sorted(
                glob.glob(
                    f"{E}/gpu_*/assets/{asset}/worker/episodes/{asset}/episode_{i:03d}/episode/complete_task_raw_trace.json"
                )
            )
            s0 = json.load(open(f[0]))["states"][0]
            M = s0["target_body_world_matrix_row_major"]
            M = [M[4 * r : 4 * r + 4] for r in range(4)] if len(M) == 16 else M
            if max(abs(M[r][3]) for r in range(3)) < 1e-9:  # row-vector convention (USD): translation in the last row
                pos = M[3][:3]
                R = [[M[c][r] for c in range(3)] for r in range(3)]
            else:
                pos = [M[r][3] for r in range(3)]
                R = [[M[r][c] for c in range(3)] for r in range(3)]
            qm = mat_to_quat(R)
            qo = list(s0["object_orientation_wxyz"])
            qo = qo if qo[0] >= 0 else [-c for c in qo]
            dq = max(abs(a - b) for a, b in zip(qm, qo))
            dp = max(abs(a - b) for a, b in zip(pos, s0["object_position_world_m"]))
            b = s0["object_bounds_world_m"]
            eps.append(
                {
                    "i": i,
                    "pos": pos,
                    "quat_wxyz": qo,
                    "quat_from_matrix": qm,
                    "quat_diff": dq,
                    "object_position_diff": dp,
                    "bounds_min": b["min"],
                    "bounds_max": b["max"],
                    "requested_center_xy": task["heldout_initial_states"][i],
                }
            )
            if dq > 1e-4 or dp > 1e-4:
                print(f"WARN {asset} ep {i}: matrix vs recorded orientation {dq:.2e}, position {dp:.2e}")
        json.dump(
            {"asset_id": asset, "source": E, "episodes": eps}, open(os.path.join(out, asset + ".json"), "w"), indent=1
        )
        print(
            asset,
            "episodes",
            len(eps),
            "max quat diff",
            max(e["quat_diff"] for e in eps),
            "max pos diff",
            max(e["object_position_diff"] for e in eps),
        )


if __name__ == "__main__":
    main()
