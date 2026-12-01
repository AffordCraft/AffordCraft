"""Numbers of the held-out-object tables from the two sets' summary files (nothing new is run):
 - per source over the 65 objects (15 + 50): rows rebuilt from both summary_per_gt.json as pooled_contrasts.py (object ids
   tagged first:/second:), the aggregation of run_study.py stage_summary (render failures left out; Wilson; bootstrap over objects,
   study_common.bootstrap_assets); the same rebuilt per set is compared with each summary.json first;
 - over the 65 objects: gt - rand1est, gt - rand1estp, ours - gt with paired_contrast as the secondary contrasts (perms 2000);
 - the first set: by_source (with the bootstrap interval) and the hinge-side tables from its summary.json;
 - asset errors: asset_metrics/summary.json of both sets, and the same aggregation (source_tables.py metrics) over the 65.
usage: paper_numbers.py <first set root> <second set root>"""

import json, sys, statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "unseen_assets")]
from study_common import paired_contrast, wilson, bootstrap_assets

F1, F2 = Path(sys.argv[1]), Path(sys.argv[2])  # roots of the first and the second set
V = dict(
    first=dict(s=F1 / "summary.json", per=F1 / "summary_per_gt.json", am=F1 / "asset_metrics"),
    second=dict(s=F2 / "summary.json", per=F2 / "summary_per_gt.json", am=F2 / "asset_metrics"),
)
SRC = [
    "gt",
    "gt#untrained",
    "ours",
    "ours_part",
    "rand1est",
    "rand1estp",
    "rand1",
    "rand1def",
    "ours_t080",
    "ours_part_t080",
]


def rows(per, tag):
    out = []
    for gt, srcs in per.items():
        for src, (k, n, rf) in srcs.items():
            out += [dict(gt=f"{tag}:{gt}", head=src, source=src, passed=True, render_failure=False)] * k
            out += [dict(gt=f"{tag}:{gt}", head=src, source=src, passed=False, render_failure=False)] * (n - k - rf)
            out += [dict(gt=f"{tag}:{gt}", head=src, source=src, passed=False, render_failure=True)] * rf
    return out


def agg(rs, src):
    q = [r for r in rs if r["source"] == src]
    ok = [r for r in q if not r["render_failure"]]
    k = sum(r["passed"] for r in ok)
    return dict(
        success=f"{k}/{len(ok)}",
        rate=round(k / len(ok), 4) if ok else None,
        wilson=wilson(k, len(ok)),
        gt_bootstrap=bootstrap_assets(ok, key="gt"),
        render_failures=sum(r["render_failure"] for r in q),
        gts=len({r["gt"] for r in q}),
    )


S = {v: json.load(open(f["s"])) for v, f in V.items()}
R = {v: rows(json.load(open(f["per"])), v) for v, f in V.items()}
out = dict(check={}, pooled_65={}, pooled_65_contrasts={}, first_15={})
for (
    v
) in V:  # the rebuilt rows give each summary's per-source numbers (GT ids tagged, so the bootstrap order can differ)
    bad = []
    for src, d in S[v]["by_source"].items():
        a = agg(R[v], src)
        if a["success"] != d["success"] or a["wilson"] != tuple(d["wilson"]) and list(a["wilson"]) != d["wilson"]:
            bad.append((src, a["success"], d["success"]))
    out["check"][v] = dict(sources=len(S[v]["by_source"]), mismatches=bad)
ALL = R["first"] + R["second"]
for src in SRC:
    out["pooled_65"][src] = agg(ALL, src)
for x, y in (("gt", "rand1est"), ("gt", "rand1estp"), ("ours", "gt")):
    c = paired_contrast(ALL, [x], [y], key="gt", perms=2000)
    out["pooled_65_contrasts"][f"{x}-{y}"] = dict(
        estimate_pp=round(100 * c["estimate"], 1),
        ci95_pp=[round(100 * t, 1) for t in c["ci95"]],
        p_sign_flip=c["p_sign_flip"],
        gts=c["assets"],
        a=c["a"],
        b=c["b"],
    )
s1 = S["first"]
out["first_15"] = dict(
    by_source={
        k: {x: v[x] for x in ("success", "rate", "wilson", "gt_bootstrap", "render_failures", "no_policy")}
        for k, v in s1["by_source"].items()
    },
    hinge_same_side={k: v["success"] for k, v in s1["secondary"]["hinge_same_side"].items()},
    hinge_opposite_side={k: v["success"] for k, v in s1["secondary"]["hinge_opposite_side"].items()},
    secondary_contrasts={
        k: {x: v.get(x) for x in ("estimate", "ci95", "p_sign_flip", "assets")}
        for k, v in s1["secondary"]["contrasts"].items()
    },
    external_arms=s1.get("external_arms"),
)
out["second_50_hinge"] = dict(
    same={k: v["success"] for k, v in S["second"]["secondary"]["hinge_same_side"].items()},
    opposite={k: v["success"] for k, v in S["second"]["secondary"]["hinge_opposite_side"].items()},
)
# asset errors: the summaries per set, the same aggregation over the 65
am = {v: json.load(open(f["am"] / "summary.json")) for v, f in V.items()}
ps = {v: [json.loads(l) for l in open(f["am"] / "per_source.jsonl")] for v, f in V.items()}


def amagg(rs):
    out = {}
    for src in sorted({r["source"] for r in rs}):
        q = [r for r in rs if r["source"] == src]
        hp = [r for r in q if r["has_part"]]
        med = lambda k, xs: (
            round(statistics.median([r[k] for r in xs if r.get(k) is not None]), 4)
            if any(r.get(k) is not None for r in xs)
            else None
        )
        doors = [r for r in hp if "hinge_side_match" in r]
        dr = [r for r in hp if r["kind"] == "close_drawer"]
        out[src] = dict(
            n=len(q),
            has_part=len(hp),
            maxdim_rel_err=med("maxdim_rel_err", q),
            size_log_err=med("size_log_err", hp),
            axis_err_deg=med("axis_err_deg", hp),
            door_range_err_deg=round(statistics.median([r["range_err"] for r in doors]), 2) if doors else None,
            drawer_range_err_m=round(statistics.median([r["range_err"] for r in dr]), 4) if dr else None,
            part_width_log_err=med("part_width_log_err", hp),
            part_height_log_err=med("part_height_log_err", hp),
            part_offset_err_m=med("part_offset_err_m", hp),
            hinge_side_match=f"{sum(r['hinge_side_match'] for r in doors)}/{len(doors)}",
            sim_to_gt_median=med("sim_to_gt", q),
        )
    return out


chk = {}
for v in V:
    mine = amagg(ps[v])
    chk[v] = [
        s
        for s in mine
        if s in am[v]
        and any(
            mine[s].get(k) != am[v][s].get(k)
            for k in (
                "maxdim_rel_err",
                "size_log_err",
                "axis_err_deg",
                "door_range_err_deg",
                "drawer_range_err_m",
                "hinge_side_match",
            )
        )
    ]
out["asset_errors"] = dict(
    check_vs_summary=chk,
    first_15=amagg(ps["first"]),
    second_50=amagg(ps["second"]),
    pooled_65=amagg(ps["first"] + ps["second"]),
)
print(json.dumps(out, default=list))
