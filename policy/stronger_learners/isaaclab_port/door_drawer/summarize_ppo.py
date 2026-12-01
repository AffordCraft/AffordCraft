"""PPO on the five door/drawer tasks: per task and seed, the final checkpoint on the 20 held-out initial
states, against the paper head's recorded episodes replayed in the same port (replay.sh). Paper episodes
that the paper's run blocked (no recorded actions, counted as failures in the paper's table) count as
replay failures; the replayable count is printed too. Per held-out state: both / only PPO / only replay /
neither. Reads <port dir>/baked/<task>/task.json and <port dir>/runs_ppo/seed<s>/<task>/eval_*.
usage: python3 summarize_ppo.py <port dir> <replay dir> [<out json>]"""

import glob
import json
import os
import sys

port, rep_dir = sys.argv[1], sys.argv[2]
out = sys.argv[3] if len(sys.argv) > 3 else os.path.join(port, "runs_ppo", "summary_ppo.json")
TASKS = [
    "articulated_03_storage_45638",
    "articulated_02_storage_45526",
    "articulated_01_microwave",
    "articulated_04_storage_46889",
    "articulated_drawer_46236",
]
SEEDS = [0, 1, 2]
NAME = {t: t.replace("articulated_0", "").split("_", 1)[-1] if "drawer" not in t else "drawer_46236" for t in TASKS}
res = {"tasks": {}, "missing": []}
tot = {"ppo": 0, "ppo_n": 0, "rep": 0, "rep_n": 0, "paper": 0}
print("| Task | Paper (paper runner) | Replay (port) | PPO seed 0 | seed 1 | seed 2 | PPO total | Failure types |")
print("|---|---|---|---|---|---|---|---|")
for t in TASKS:
    task = json.load(open(os.path.join(port, "baked", t, "task.json")))
    n = len(task["heldout_initial_states"])
    paper = task.get("paper_result_v0167") or {}
    rep = json.load(open(os.path.join(rep_dir, t, "replay_compare_trained_vla.json")))
    rep_ok = {r["i"]: bool(r["port_success"]) for r in rep["rows"]}
    rep_vec = [rep_ok.get(i, False) for i in range(n)]
    row = {"paper": paper, "replay": sum(rep_vec), "replayable": len(rep_ok), "n": n, "seeds": {}}
    fails = {}
    cells = []
    for s in SEEDS:
        d = os.path.join(port, "runs_ppo", f"seed{s}", t)
        summ = sorted(glob.glob(os.path.join(d, "eval_*_summary.json")))
        if not summ:
            res["missing"].append(f"{t} seed{s}")
            cells.append("—")
            continue
        S = json.load(open(summ[-1]))
        eps = [json.loads(x) for x in open(summ[-1].replace("_summary.json", "_episodes.jsonl"))]
        vec = [False] * n
        for e in eps:
            vec[e["heldout_index"]] = bool(e["success"])
            if not e["success"]:
                fails[e["outcome"]] = fails.get(e["outcome"], 0) + 1
        pair = [
            sum(a and b for a, b in zip(vec, rep_vec)),
            sum(a and not b for a, b in zip(vec, rep_vec)),
            sum(b and not a for a, b in zip(vec, rep_vec)),
            sum(not a and not b for a, b in zip(vec, rep_vec)),
        ]
        row["seeds"][s] = {
            "checkpoint": S["label"],
            "successes": S["successes"],
            "denominator": S["denominator"],
            "outcomes": S["outcomes"],
            "pair_both_onlyppo_onlyreplay_neither": pair,
        }
        cells.append(f"{S['successes']}/{S['denominator']}")
    got = [v for v in row["seeds"].values()]
    ppo, ppo_n = sum(v["successes"] for v in got), sum(v["denominator"] for v in got)
    row["ppo"], row["ppo_n"], row["fail_types"] = ppo, ppo_n, fails
    res["tasks"][t] = row
    tot["ppo"] += ppo
    tot["ppo_n"] += ppo_n
    tot["rep"] += row["replay"]
    tot["rep_n"] += n
    tot["paper"] += paper.get("trained", 0)
    blocked = f" ({n - len(rep_ok)} paper episodes blocked, counted as failures)" if len(rep_ok) < n else ""
    ft = ", ".join(f"{k} {v}" for k, v in sorted(fails.items(), key=lambda x: -x[1])) or "—"
    print(
        f"| {NAME[t]} | {paper.get('trained')}/{paper.get('denominator')} | {row['replay']}/{n}{blocked} | "
        + " | ".join(cells)
        + f" | {ppo}/{ppo_n} | {ft} |"
    )
res["total"] = tot
print(f"| Total | {tot['paper']}/100 | {tot['rep']}/{tot['rep_n']} | | | | {tot['ppo']}/{tot['ppo_n']} | |")
print()
print("| Task | Both succeed | Only PPO | Only replay | Neither |")
print("|---|---|---|---|---|")
for t, row in res["tasks"].items():
    p = [sum(v["pair_both_onlyppo_onlyreplay_neither"][k] for v in row["seeds"].values()) for k in range(4)]
    print(f"| {NAME[t]} | " + " | ".join(str(x) for x in p) + " |")
if res["missing"]:
    print("MISSING:", ", ".join(res["missing"]))
json.dump(res, open(out, "w"), indent=1)
print("wrote", out)
