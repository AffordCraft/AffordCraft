"""Stage 2 on the assets of the Table 1 run that differ from the deliveries tested in the main run of the actuation test:
per joint and per asset, for one or more sets of stage-2 records, each given as label=dir[,dir...] (output directories
read in order, a later record replacing an earlier one). Outcomes: actuation_common.outcome.

  python summarize_stage2_table1.py JOBS.jsonl OUT_PREFIX LABEL=DIR[,DIR...] [...]

Writes OUT_PREFIX.json and OUT_PREFIX.md."""

import json, os, sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from actuation_common import outcome, load_runs, NOT_COUNTED  # noqa: E402

JOBS, OUT = sys.argv[1:3]
VAR = [(a.split("=", 1)[0], a.split("=", 1)[1].split(",")) for a in sys.argv[3:]]
jobs = [json.loads(l) for l in open(JOBS) if l.strip()]
key = lambda j: (j["method"], j["source_id"], j["joint"])


def rates(js, recs, fn, skip):
    got = [(j, recs[key(j)]) for j in js if key(j) in recs]
    done = [(j, r) for j, r in got if fn(r) not in skip]
    per = defaultdict(list)
    for j, r in done:
        per[j["source_id"]].append(fn(r) == "success")
    return dict(
        jobs=len(js),
        job_assets=len({j["source_id"] for j in js}),
        not_run=len(js) - len(got),
        not_counted=dict(Counter(fn(r) for j, r in got if fn(r) in skip)),
        joints=len(done),
        joint_success=sum(1 for j, r in done if fn(r) == "success"),
        assets=len(per),
        asset_any_success=sum(1 for v in per.values() if any(v)),
        outcomes=dict(Counter(fn(r) for j, r in done)),
    )


res = dict(variants={})
for lab, dirs in VAR:
    recs = load_runs(dirs)
    res["variants"][lab] = rates(jobs, recs, outcome, NOT_COUNTED)
json.dump(res, open(OUT + ".json", "w"), indent=1)
pc = lambda a, b: f"{a}/{b} ({100 * a / b:.1f}%)" if b else "-"
row = lambda name, x: (
    f"| {name} | {pc(x['joint_success'], x['joints'])} | {pc(x['asset_any_success'], x['assets'])} | "
    + ", ".join(f"{k} {c}" for k, c in sorted(x["outcomes"].items(), key=lambda kv: -kv[1]))
    + " | "
    + (", ".join(f"{k} {c}" for k, c in x["not_counted"].items()) or "0")
    + " |"
)
L = [
    "# Stage 2 on the assets of the Table 1 run",
    "",
    f"Assets with a tested joint: {res['variants'][VAR[0][0]]['job_assets'] if VAR else '-'}; " f"joints: {len(jobs)}.",
    "",
    "| Records | Per joint | At least one joint (per asset) | Outcomes | Not counted |",
    "|---|---|---|---|---|",
]
L += [row(lab, res["variants"][lab]) for lab, _ in VAR]
open(OUT + ".md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
