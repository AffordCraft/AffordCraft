"""The LoRA learner against the paper's frozen-backbone head on the same 100 scene episodes: per scene
success and first-subgoal counts, a check that every (scene, episode) pair started from the same initial
scene (seed, placements, assets, objects), the paired table and the exact two-sided McNemar p-value.
usage: python3 compare_paired.py <LoRA variant dir, e.g. eval/lora_vla> <paper variant dir> [<out json>]"""

import json
import math
import sys
from pathlib import Path

lora_dir, paper_dir = Path(sys.argv[1]), Path(sys.argv[2])
out = Path(sys.argv[3]) if len(sys.argv) > 3 else lora_dir.parent / "paired_vs_paper.json"
SCENES = [
    "cabinet_cup",
    "fridge_cup",
    "drawer_cup",
    "drawer_to_cabinet",
    "laptop_cup",
    "cabinet1_box",
    "microwave_box",
    "drawer_two",
    "drawer_to_fridge",
    "trashcan_box",
]


def load(d):
    eps = {}
    for p in sorted(d.glob("*/episode_*/episode.json")):
        e = json.loads(p.read_text())
        goals = e["result"].get("goals", [])
        eps[(e["scene"], e["index"])] = {
            "passed": e["result"]["status"] == "passed",
            "stage1": bool(goals and goals[0].get("ok")),
            "init": json.dumps([e.get("seed"), e.get("placements"), e.get("assets"), e.get("objects")], sort_keys=True),
            "reason": e["result"].get("failure_reason"),
        }
    return eps


a, b = load(lora_dir), load(paper_dir)
keys = sorted(set(a) & set(b))
same_init = sum(a[k]["init"] == b[k]["init"] for k in keys)
tab = {"both": 0, "only_lora": 0, "only_paper": 0, "neither": 0}
for k in keys:
    x, y = a[k]["passed"], b[k]["passed"]
    tab["both" if x and y else "only_lora" if x else "only_paper" if y else "neither"] += 1
n_d = tab["only_lora"] + tab["only_paper"]
p = (
    min(1.0, 2 * sum(math.comb(n_d, i) for i in range(min(tab["only_lora"], tab["only_paper"]) + 1)) / 2**n_d)
    if n_d
    else 1.0
)
rows = []
for s in SCENES:
    ks = [k for k in keys if k[0] == s]
    rows.append(
        {
            "scene": s,
            "episodes": len(ks),
            "lora": sum(a[k]["passed"] for k in ks),
            "paper": sum(b[k]["passed"] for k in ks),
            "lora_stage1": sum(a[k]["stage1"] for k in ks),
            "paper_stage1": sum(b[k]["stage1"] for k in ks),
        }
    )
res = {
    "lora_episodes": len(a),
    "paper_episodes": len(b),
    "paired": len(keys),
    "same_initial_scene": same_init,
    "lora_passed": sum(a[k]["passed"] for k in keys),
    "paper_passed": sum(b[k]["passed"] for k in keys),
    "lora_stage1": sum(a[k]["stage1"] for k in keys),
    "paper_stage1": sum(b[k]["stage1"] for k in keys),
    "paired_table": tab,
    "mcnemar_exact_two_sided_p": p,
    "per_scene": rows,
    "lora_failure_reasons": {},
    "paper_failure_reasons": {},
}
for name, eps in (("lora_failure_reasons", a), ("paper_failure_reasons", b)):
    for k in keys:
        if not eps[k]["passed"]:
            r = str(eps[k]["reason"]).split(":")[0]
            res[name][r] = res[name].get(r, 0) + 1
out.write_text(json.dumps(res, indent=1))
print("| Scene | LoRA | Paper head | LoRA first sub-goal | Paper head first sub-goal |")
print("|---|---|---|---|---|")
for r in rows:
    print(
        f"| {r['scene']} | {r['lora']}/{r['episodes']} | {r['paper']}/{r['episodes']} | {r['lora_stage1']}/{r['episodes']} | {r['paper_stage1']}/{r['episodes']} |"
    )
print(
    f"| Total | {res['lora_passed']}/{len(keys)} | {res['paper_passed']}/{len(keys)} | {res['lora_stage1']}/{len(keys)} | {res['paper_stage1']}/{len(keys)} |"
)
print(json.dumps({k: v for k, v in res.items() if k != "per_scene"}, ensure_ascii=False))
