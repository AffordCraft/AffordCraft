"""Summaries for run_push.sh (pure python, run in this folder).
  dev      per config and task: successes on the 20 training-range starts; the config with the most in total
           wins, ties go to the lower index (E0 < E1 < E2 < E3)
  heldout  per task: PPO successes per seed on the 20 held-out starts, pooled /60; same-host replay /20;
           paper /20; per start: PPO seeds that succeed, replay, paper; outcome counts
usage: python3 summarize_push.py dev
       python3 summarize_push.py heldout [<runs dir> <out json>]   (default runs_heldout, heldout_summary.json)
Configs E0-E3, directories runs_dev / runs_heldout."""

import glob
import json
import os
import sys

CONFIGS = ["E0", "E1", "E2", "E3"]
TASKS = [
    "rigid_00_bottle",
    "rigid_compact_box_cf109672",
    "rigid_compact_camera_9f360f3c",
    "rigid_compact_clock_ddb96318",
    "rigid_compact_display_67ea5509",
]
SHORT = {
    "rigid_00_bottle": "bottle",
    "rigid_compact_box_cf109672": "box",
    "rigid_compact_camera_9f360f3c": "camera",
    "rigid_compact_clock_ddb96318": "clock",
    "rigid_compact_display_67ea5509": "display",
}


def load(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def final_eval(d, prefix=""):
    """summary of the final checkpoint's evaluation in run dir d (model with the highest iteration)"""
    best = None
    for f in glob.glob(os.path.join(d, f"eval_{prefix}model_*_summary.json")):
        it = int(f.rsplit("model_", 1)[1].split("_")[0])
        if best is None or it > best[0]:
            best = (it, f)
    if best is None:
        return None, None
    rows = [json.loads(x) for x in open(best[1].replace("_summary.json", "_episodes.jsonl"))]
    return load(best[1]), rows


def dev():
    res = {}
    for c in CONFIGS:
        res[c] = {}
        for t in TASKS:
            s, _ = final_eval(f"runs_dev/{c}/{t}", "dev20_seed777_")
            res[c][t] = None if s is None else s["successes"]
    print("config " + " ".join(f"{SHORT[t]:>8s}" for t in TASKS) + "   total")
    for c, r in res.items():
        tot = sum(v for v in r.values() if v is not None)
        miss = sum(v is None for v in r.values())
        print(
            f"{c:6s} "
            + " ".join(f"{('-' if r[t] is None else r[t]):>8}" for t in TASKS)
            + f"   {tot}/100"
            + (f"  ({miss} missing)" if miss else "")
        )
    complete = {c: sum(r.values()) for c, r in res.items() if all(v is not None for v in r.values())}
    chosen = None
    if len(complete) == 4:
        best = max(complete.values())
        chosen = min(c for c, v in complete.items() if v == best)
        print("chosen", chosen, "with", best, "/100 (ties go to the lower index: E0 < E1 < E2 < E3)")
    else:
        print("not all configs complete: no choice")
    json.dump({"dev_successes": res, "totals": complete, "chosen": chosen}, open("dev_summary.json", "w"), indent=1)


def heldout(runs="runs_heldout", out_json="heldout_summary.json"):
    out = {}
    print("task      PPO s0 s1 s2  pooled  replay  paper | starts: PPO>=2/3 & replay F, replay S & PPO<=1/3")
    for t in TASKS:
        per_seed, rows_by_seed = [], []
        for s in (0, 1, 2):
            sm, rows = final_eval(f"{runs}/seed{s}/{t}")
            per_seed.append(None if sm is None else sm["successes"])
            rows_by_seed.append(rows)
        rp = load(f"{runs}/replay/{t}/replay_compare_trained_vla.json")
        starts = []
        for i in range(20):
            ppo = [None if r is None else bool(r[i]["success"]) for r in rows_by_seed]
            rr = None if rp is None else next((x for x in rp["rows"] if x["i"] == i), None)
            starts.append(
                {
                    "i": i,
                    "ppo": ppo,
                    "replay": None if rr is None else rr["port_success"],
                    "paper": None if rr is None else rr["paper_success"],
                    "ppo_outcomes": [None if r is None else r[i]["outcome"] for r in rows_by_seed],
                }
            )
        outc = {}
        for r in rows_by_seed:
            for x in r or []:
                outc[x["outcome"]] = outc.get(x["outcome"], 0) + 1
        pooled = sum(v for v in per_seed if v is not None)
        only_ppo = sum(1 for x in starts if x["replay"] is False and sum(bool(v) for v in x["ppo"]) >= 2)
        only_rep = sum(1 for x in starts if x["replay"] is True and sum(bool(v) for v in x["ppo"]) <= 1)
        out[t] = {
            "ppo_per_seed": per_seed,
            "ppo_pooled": pooled,
            "replay": None if rp is None else rp["port_successes"],
            "paper": None if rp is None else rp["paper_successes"],
            "replay_vs_paper_agree": None if rp is None else rp["agreement"],
            "ppo_outcomes": outc,
            "starts": starts,
        }
        print(
            f"{SHORT[t]:8s}  {' '.join(f'{(-1 if v is None else v):2d}' for v in per_seed)}   {pooled:2d}/60  "
            f"{out[t]['replay'] if rp else '-':>2}/20   {out[t]['paper'] if rp else '-':>2}/20 | {only_ppo:2d}  {only_rep:2d}   {outc}"
        )
    json.dump(out, open(out_json, "w"), indent=1)


if __name__ == "__main__":
    {"dev": dev, "heldout": heldout}[sys.argv[1]](*sys.argv[2:])
