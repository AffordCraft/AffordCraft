"""Summaries of the visuomotor policy evaluations (read-only on episode records).

dev:     python3 summarize_visuomotor.py dev <eval dir> <out json>
         per candidate and scene: successes and first-sub-goal counts on the dev seed; choice = most successes,
         then most first sub-goals, then V1.
heldout: python3 summarize_visuomotor.py heldout <eval dir> <out json>
         per training seed and scene x/10 and first sub-goal; per seed x/100, pooled x/300; for every (scene,
         episode) the initial-scene check against the paper head and LoRA-OFT; per seed the paired table and
         exact two-sided McNemar p against the paper head; per initial scene (success = at least 2 of 3 seeds)
         against the paper head; failure modes with the paper's rules (analyse() copied from
         ../../scenes/vla_head/failure_modes_round2.py).
Paper head: $AFFORDCRAFT_RUNS/scenes_vla/v20_vla/round2/eval/trained_vla; LoRA: $AFFORDCRAFT_RUNS/stronger_learners/lora/eval/lora_vla.
"""

import glob
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

S = os.path.join(os.environ["AFFORDCRAFT_RUNS"], "scenes_vla")
PAPER = Path(S) / "v20_vla/round2/eval/trained_vla"
LORA = Path(os.environ["AFFORDCRAFT_RUNS"]) / "stronger_learners/lora/eval/lora_vla"
SCENES_ORDER = [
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
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scenes"))
from scene_specs import SCENES  # noqa: E402


def analyse(ep_dir):
    """Copied unchanged (apart from layout) from ../../scenes/vla_head/failure_modes_round2.py."""
    e = json.load(open(ep_dir + "/episode.json"))
    sc = e["scene"]
    spec = SCENES[sc]
    tr = [json.loads(l) for l in open(ep_dir + "/trace.jsonl")]
    goals = e["result"]["goals"]
    s1 = bool(goals and goals[0].get("ok"))
    obj = [r["key"] for r in spec["rigid"]][0]
    z = np.array([t["objects"][obj]["center"][2] for t in tr])
    lift = float(z.max() - z[0])
    ee = np.array([t["ee"] for t in tr])
    oc = np.array([t["objects"][obj]["center"] for t in tr])
    dist = np.linalg.norm(ee - oc, axis=1)
    mind = float(dist.min())
    argmin = int(dist.argmin())
    fin = np.array([t["proprio"][7] for t in tr])
    closed_near = bool(((fin < 0.02) & (dist < 0.06)).any())
    contact = bool(any(t["contacts"].get(obj, 0) > 0 for t in tr))
    g0 = goals[0]
    art = None
    if g0["kind"] in ("joint_min", "joint_le", "joint_max"):
        q = np.array([t["joints"][g0["asset"]][g0["joint"]] for t in tr])
        art = dict(q0=float(q[0]), qmax=float(q.max()), qmin=float(q.min()), threshold=g0.get("deg", g0.get("m")))
    reason = e["result"].get("failure_reason")
    if e["result"]["status"] == "passed":
        mode = "passed"
    elif not s1:
        if g0["kind"].startswith("joint"):
            moved = abs(art["qmax"] - art["q0"]) if g0["kind"] != "joint_le" else abs(art["qmin"] - art["q0"])
            mode = "stage1_articulation_untouched" if moved < 0.02 else "stage1_articulation_partial"
        else:
            mode = "stage1_transfer_not_placed" + (
                "_lifted" if lift > 0.03 else ("_grasp_missed" if closed_near else "_not_approached")
            )
    else:
        if lift > 0.03:
            mode = "after_stage1_lifted_not_placed"
        elif closed_near or contact:
            mode = "after_stage1_grasp_missed"
        elif mind < 0.10:
            mode = "after_stage1_approached_no_grasp"
        else:
            mode = "after_stage1_not_approached"
    return dict(
        scene=sc,
        episode=e["index"],
        status=e["result"]["status"],
        reason=reason,
        stage1=s1,
        lift_m=round(lift, 3),
        min_ee_obj_m=round(mind, 3),
        min_at_tick=argmin,
        closed_near=closed_near,
        contact=contact,
        art=art,
        ticks=e["ticks"],
        mode=mode,
    )


def load(d, modes=False):
    eps = {}
    for p in sorted(glob.glob(str(d) + "/*/episode_*/episode.json")):
        e = json.load(open(p))
        goals = e["result"].get("goals", [])
        r = dict(
            passed=e["result"]["status"] == "passed",
            stage1=bool(goals and goals[0].get("ok")),
            init=json.dumps([e.get("seed"), e.get("placements"), e.get("assets"), e.get("objects")], sort_keys=True),
            reason=e["result"].get("failure_reason"),
            ticks=e.get("ticks"),
        )
        if modes:
            r["mode"] = analyse(os.path.dirname(p))["mode"]
        eps[(e["scene"], e["index"])] = r
    return eps


def mcnemar(only_a, only_b):
    n = only_a + only_b
    if not n:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n)


def per_scene(eps):
    out = {}
    for s in SCENES_ORDER:
        ks = [k for k in eps if k[0] == s]
        out[s] = dict(n=len(ks), success=sum(eps[k]["passed"] for k in ks), stage1=sum(eps[k]["stage1"] for k in ks))
    return out


def main():
    mode, root, outp = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    pols = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name not in ("crashed",))
    res = dict(eval_dir=str(root), policies={})
    if mode == "dev":
        for p in pols:
            eps = load(root / p)
            ps = per_scene(eps)
            res["policies"][p] = dict(
                episodes=len(eps),
                success=sum(v["success"] for v in ps.values()),
                stage1=sum(v["stage1"] for v in ps.values()),
                per_scene=ps,
            )
        kinds = {p: res["policies"][p] for p in pols}
        order = sorted(kinds, key=lambda p: (-kinds[p]["success"], -kinds[p]["stage1"], 0 if p.startswith("V1") else 1))
        res["choice"] = order[0]
        res["rule"] = "most successes, then most first sub-goals, then V1"
    else:
        paper, lora = load(PAPER, modes=True), load(LORA)
        res["paper_head"] = dict(
            success=sum(v["passed"] for v in paper.values()),
            stage1=sum(v["stage1"] for v in paper.values()),
            n=len(paper),
            per_scene=per_scene(paper),
            modes=dict(Counter(v["mode"] for v in paper.values())),
        )
        res["lora_oft"] = dict(
            success=sum(v["passed"] for v in lora.values()), stage1=sum(v["stage1"] for v in lora.values()), n=len(lora)
        )
        seeds = {}
        for p in pols:
            eps = load(root / p, modes=True)
            keys = sorted(set(eps) & set(paper))
            tab = Counter()
            for k in keys:
                x, y = eps[k]["passed"], paper[k]["passed"]
                tab["both" if x and y else "only_visuomotor" if x else "only_paper" if y else "neither"] += 1
            seeds[p] = eps
            res["policies"][p] = dict(
                episodes=len(eps),
                success=sum(v["passed"] for v in eps.values()),
                stage1=sum(v["stage1"] for v in eps.values()),
                per_scene=per_scene(eps),
                same_init_as_paper=sum(eps[k]["init"] == paper[k]["init"] for k in keys),
                same_init_as_lora=sum(eps[k]["init"] == lora[k]["init"] for k in set(eps) & set(lora)),
                paired_vs_paper=dict(tab),
                mcnemar_p_vs_paper=mcnemar(tab["only_visuomotor"], tab["only_paper"]),
                modes=dict(Counter(v["mode"] for v in eps.values())),
            )
        keys = sorted(set(paper).intersection(*[set(e) for e in seeds.values()])) if seeds else []
        tab = Counter()
        for k in keys:
            x = sum(seeds[p][k]["passed"] for p in seeds) >= 2
            y = paper[k]["passed"]
            tab["both" if x and y else "only_visuomotor" if x else "only_paper" if y else "neither"] += 1
        res["pooled"] = dict(
            success=sum(res["policies"][p]["success"] for p in pols),
            episodes=sum(res["policies"][p]["episodes"] for p in pols),
            per_initial_scene_vs_paper=dict(tab),
            initial_scenes=len(keys),
            per_scene={s: sum(res["policies"][p]["per_scene"][s]["success"] for p in pols) for s in SCENES_ORDER},
        )
    outp.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "policies"}, indent=1)[:3000])
    for p in pols:
        r = res["policies"][p]
        print(p, "success", r["success"], "stage1", r["stage1"], "episodes", r["episodes"])


if __name__ == "__main__":
    main()
