"""Analysis of the category-random control. Main: ours (category-only instruction) minus randcat, paired by object, success on
the object with render failures left out (study_common.paired_contrast: 95% interval from 2,000 object resamples, two-sided sign
flips 10,000); a source without a policy counts as 10 failures (run_study.py). Three groups: the second set's 50 objects (ours:
its own evaluation, summary_per_gt.json), the first set's 15 (ours: the re-evaluation of category_random_eval.py) and the 65
together: the pooled 65 is the main reading (one test, no correction). Secondary, descriptive: rand1est minus randcat (first set:
the re-evaluated rand1est); the re-evaluated ours minus rand1est of the first set beside its original evaluation (a check of the
evaluation, no conclusion); randcat entries that carry the object's mechanism against the expectation from the category shares
(share of the pool without missing-mesh entries, category_share.py) and its success against share x rand1est; randcat's asset
errors and hinge side (source_tables.py metrics, canonical frame of the part rule); randcat outcomes and skipped draws. Sources
resolve through same_as as run_study.py summary does: a randcat identical to a second-set source takes that source's episodes,
to a first-set source the re-evaluated head's (a source of the first set without a head keeps its no-policy rows).
Longer level caps (randcat built with materialize_longer_caps.py: the level caps of the decomposition x1.25, budget 2,500 s),
reported beside the main reading: (1) the list of randcat builds, taken and skipped, with every decomposition level (any link,
any piece; skipped levels left out) whose seconds (with snapping and audit) exceed the method's cap of that level (90, 90, 90,
120, 170 s) or that timed out; a skipped build keeps no per-level record (reason and time only); (2) an object is flagged when
its taken randcat build has such a level; (3) the main contrasts again without the flagged objects (sensitivity: same
paired_contrast, 2,000 resamples, 10,000 sign flips; the pooled group beside the main reading, the two sets apart).
Every randcat build must name the longer-caps builder and the 2,500 s budget (randcat.json), else the analysis stops.
usage: category_random_analysis.py [--first DIR --second DIR --category-random DIR --pools FILE] [--out FILE] [--allow-incomplete]
"""

import argparse, json, math, statistics, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "unseen_assets")]
from study_common import episode, passed_episodes, dataset_jobs, paired_contrast, wilson, bootstrap_assets, ROOT
from task_rules import analyze_articulated, choose_part, yaw_for, rotated_extent, yaw_vec, C, E, body_bounds

SEED0 = 20000
CAP = 40
DEMOS = 20
SEEDS = range(910000, 910010)
A = argparse.ArgumentParser()
A.add_argument("--first", default=str(ROOT / "heldout/first"))
A.add_argument("--second", default=str(ROOT / "heldout/second"))
A.add_argument("--category-random", default=str(ROOT / "heldout/category_random"))
A.add_argument("--pools", default=str(ROOT / "heldout/category_random/pools.json"))
A.add_argument("--out", default="")
A.add_argument("--allow-incomplete", action="store_true")
a = A.parse_args()
FIRST, SECOND, CR = Path(a.first), Path(a.second), Path(a.category_random)
EVAL = CR / "eval"
P = json.load(open(a.pools))["sets"]


def meta(root):
    return json.load(open(root / "tasks/task_meta.json"))


def specs(root):  # run_study.py specs()
    keep = dataset_jobs(root / "dataset") if (root / "dataset" / "episodes.jsonl").exists() else None
    out = {}
    for t, m in meta(root).items():
        if m["has_task"] and m["source"] != "gt":
            eps = passed_episodes(root / "teacher", t, SEED0, CAP, keep)[:DEMOS]
            if eps:
                out[t] = eps
    return out


def resolve(m, t):
    while m[t].get("same_as"):
        t = m[t]["same_as"]
    return t


rows = []
missing = []
prov = {}


def add_counts(v, gt, src, cnt, how):
    k, n, rf = cnt
    prov[(v, gt, src)] = how
    rows.extend(
        [dict(version=v, gt=gt, source=src, head=src, passed=True, render_failure=False)] * k
        + [dict(version=v, gt=gt, source=src, head=src, passed=False, render_failure=False)] * (n - rf - k)
        + [dict(version=v, gt=gt, source=src, head=src, passed=False, render_failure=True)] * rf
    )


def add_eps(v, gt, src, t, how):
    prov[(v, gt, src)] = how
    for s in SEEDS:
        e = episode(EVAL / f"episode_{t}_on_gt_s{s}")
        if e is None:
            missing.append(f"episode_{t}_on_gt_s{s}")
            continue
        rows.append(
            dict(
                version=v,
                gt=gt,
                source=src,
                head=src,
                passed=bool(e["passed"]),
                render_failure=bool(e["render_failure"]),
            )
        )


def add_nopolicy(v, gt, src, root, t, m):  # run_study.py summary collect()
    rf = sum(
        bool((episode(root / "teacher" / f"episode_{t}_s{s}") or {}).get("render_failure"))
        for s in range(SEED0, SEED0 + CAP)
    )
    why = (
        "no_asset"
        if str(m.get("note") or "").startswith(("not_run", "no_physical_pass", "build_failed"))
        else "no_task" if not m["has_task"] else "render_failure" if rf else "no_teacher_demos"
    )
    prov[(v, gt, src)] = "no_policy:" + why
    rows.extend(
        [
            dict(
                version=v,
                gt=gt,
                source=src,
                head=src,
                passed=False,
                render_failure=why == "render_failure",
                reason="no_policy:" + why,
            )
        ]
        * 10
    )


per1 = json.load(open(FIRST / "summary_per_gt.json"))
per2 = json.load(open(SECOND / "summary_per_gt.json"))
m1 = meta(FIRST)
m2 = meta(SECOND)
hs1 = json.load(open(FIRST / "head_specs.json"))
ma = {v: meta(CR / v) for v in ("first", "second")}
sp = {v: specs(CR / v) for v in ("first", "second")}
rc = {v: json.load(open(CR / v / "randcat.json")) for v in ("first", "second")}
for g in P["second"]["gts"]:
    gt = g["gt"]
    add_counts("second", gt, "ours", per2[gt]["ours"], "second set (summary_per_gt.json)")
    add_counts("second", gt, "rand1est", per2[gt]["rand1est"], "second set (summary_per_gt.json)")
    t = f"L{gt}_randcat"
    m = ma["second"][t]
    if t in sp["second"]:
        add_eps("second", gt, "randcat", t, "category-random evaluation")
    elif m.get("same_as"):
        add_counts(
            "second", gt, "randcat", per2[gt][m2[m["same_as"]]["source"]], "same_as " + m["same_as"] + " (second set)"
        )
    else:
        add_nopolicy("second", gt, "randcat", CR / "second", t, m)
for g in P["first"]["gts"]:
    gt = g["gt"]
    for src in ("ours", "rand1est"):
        rt = resolve(m1, f"L{gt}_{src}")
        if rt in hs1:
            add_eps("first", gt, src, rt, "re-evaluation of " + rt)
        else:
            if per1[gt][src][0] != 0:
                raise SystemExit(f"first set {gt} {src}: no head but its summary has passed episodes {per1[gt][src]}")
            add_counts("first", gt, src, per1[gt][src], "no policy (first-set summary)")
    t = f"L{gt}_randcat"
    m = ma["first"][t]
    if t in sp["first"]:
        add_eps("first", gt, "randcat", t, "category-random evaluation")
    elif m.get("same_as"):
        rt = resolve(m1, m["same_as"])
        if rt in hs1:
            add_eps("first", gt, "randcat", rt, "same_as " + m["same_as"] + " (re-evaluation of " + rt + ")")
        else:
            add_counts(
                "first",
                gt,
                "randcat",
                per1[gt][m1[m["same_as"]]["source"]],
                "same_as " + m["same_as"] + " (no policy, first-set summary)",
            )
    else:
        add_nopolicy("first", gt, "randcat", CR / "first", t, m)
if missing and not a.allow_incomplete:
    raise SystemExit(f"{len(missing)} episodes without a result, e.g. {missing[:3]}")
G = {
    "second_50": [r for r in rows if r["version"] == "second"],
    "first_15": [r for r in rows if r["version"] == "first"],
    "pooled_65": rows,
}


def agg(rs):
    out = {}
    for src in ("ours", "rand1est", "randcat"):
        q = [r for r in rs if r["source"] == src]
        ok = [r for r in q if not r["render_failure"]]
        k = sum(r["passed"] for r in ok)
        out[src] = dict(
            success=f"{k}/{len(ok)}",
            rate=round(k / len(ok), 4) if ok else None,
            wilson=wilson(k, len(ok)),
            gt_bootstrap=bootstrap_assets(ok, key="gt"),
            render_failures=sum(r["render_failure"] for r in q),
            no_policy_gts=sum(
                1
                for x in {r["gt"] for r in q}
                if all(str(r.get("reason") or "").startswith("no_policy") for r in q if r["gt"] == x)
            ),
        )
    return out


out = dict(
    analysis="category_random",
    note="category-random control: ours minus randcat, paired by object",
    main_reading="pooled_65: ours - randcat (one test, no correction)",
    by_source={k: agg(v) for k, v in G.items()},
    main={k: paired_contrast(v, ["ours"], ["randcat"], key="gt", reps=2000, perms=10000) for k, v in G.items()},
    secondary=dict(
        rand1est_minus_randcat={
            k: paired_contrast(v, ["rand1est"], ["randcat"], key="gt", reps=2000, perms=2000) for k, v in G.items()
        }
    ),
)
ind = json.load(open(FIRST / "summary.json"))["primary"]["contrasts"].get("ours-rand1est", {})
out["secondary"]["evaluation_check_first"] = dict(
    reevaluation=paired_contrast(G["first_15"], ["ours"], ["rand1est"], key="gt", reps=2000, perms=2000),
    first_evaluation=ind,
    note="first set: its original evaluation and the re-evaluation of the same heads; a check of the evaluation, no conclusion",
)


# mechanism of the drawn entries against the derived analysis (share of the pool without missing-mesh entries)
def pbinom(ps):
    d = [1.0]
    for p in ps:
        nd = [0.0] * (len(d) + 1)
        for i, x in enumerate(d):
            nd[i] += x * (1 - p)
            nd[i + 1] += x * p
        d = nd
    c = 0
    lo = hi = None
    for i, x in enumerate(d):
        c += x
        if lo is None and c >= 0.025:
            lo = i
        if hi is None and c >= 0.975:
            hi = i
    return lo, hi


mech = {}
succ = {}
for v, per in (("second", per2), ("first", per1)):
    sh = []
    obs = 0
    exp_s = []
    got = []
    for g in P[v]["gts"]:
        nm = [o for o in g["order"] if not o[2]]
        s = sum(o[1] for o in nm) / len(nm)
        sh.append(s)
        x = rc[v].get(g["gt"]) or {}
        obs += bool(x.get("has_mechanism"))
        k, n, rf = per[g["gt"]]["rand1est"]
        exp_s.append(s * (k / (n - rf) if n - rf else 0.0))
    mech[v] = dict(drawn_with_mechanism=obs, expected=round(sum(sh), 2), range95=pbinom(sh), gts=len(sh))
    rs = [r for r in rows if r["version"] == v and r["source"] == "randcat" and not r["render_failure"]]
    succ[v] = dict(
        randcat_rate=round(sum(r["passed"] for r in rs) / len(rs), 4) if rs else None,
        expected_rate=round(sum(exp_s) / len(exp_s), 4),
    )
out["secondary"]["mechanism_of_drawn_entries"] = dict(
    mech,
    pooled=dict(
        drawn_with_mechanism=mech["first"]["drawn_with_mechanism"] + mech["second"]["drawn_with_mechanism"],
        expected=round(mech["first"]["expected"] + mech["second"]["expected"], 2),
    ),
)
out["secondary"]["success_against_derived_expectation"] = succ
# randcat outcomes and skipped draws
oc = {}
for v in ("first", "second"):
    c = {}
    for t, m in ma[v].items():
        k = (
            "own_head"
            if t in sp[v]
            else (
                ("same_as:" + m["same_as"].split("_", 1)[1])
                if m.get("same_as")
                else prov.get((v, m["gt"], "randcat"), "?")
            )
        )
        c[k] = c.get(k, 0) + 1
    sk = [s for x in rc[v].values() for s in x["randcat_skipped"]]
    oc[v] = dict(
        outcomes=c,
        skipped_draws=len(sk),
        skip_reasons={
            r: sum(1 for s in sk if str(s["reason"])[:60] == r) for r in sorted({str(s["reason"])[:60] for s in sk})
        },
        draws=sum(x["draws"] for x in rc[v].values()),
    )
out["randcat_outcomes"] = oc


# asset errors of randcat against the GT (source_tables.py metrics, part of the secondary list)
def canon(r, kind):
    p = choose_part(analyze_articulated(r, kind), kind)
    if p is None:
        return None
    yaw = yaw_for(p["front"])
    ext = rotated_extent(E(r["bounds_collision"]), yaw)
    mov = [j for j in r["joints"] if j["type"] in ("revolute", "prismatic")]
    children = {j["body1"][0] for j in mov if j["body1"]}
    bb = body_bounds(r, children) or r["bounds_collision"]
    bc = C(bb)
    off = yaw_vec(p["center"] - bc, yaw)
    side = float(np.sign(yaw_vec(p["pivot"] - p["center"], yaw)[1])) if kind == "close_door" else 0.0
    rng = abs(p["qo"] - p["qc"])
    ax = next((np.asarray(j["frame"]["axis"], float) for j in mov if j["name"] == p["joint"]), np.array([0, 0, 1.0]))
    ax = yaw_vec(ax / np.linalg.norm(ax), yaw)
    return dict(
        ext=ext,
        width=p["width"],
        height=p["height"],
        off=off,
        side=side,
        range=rng,
        n_mov=len(mov),
        joint=p["joint"],
        axis=ax,
    )


def lg(x, y):
    return abs(math.log(max(x, 1e-6) / max(y, 1e-6)))


ae = []
for v, orig in (("first", FIRST), ("second", SECOND)):
    for g in P[v]["gts"]:
        x = (rc[v].get(g["gt"]) or {}).get("taken")
        if not x:
            continue
        r = json.load(open(CR / v / "inventory" / f"{x['name']}.json"))
        rg = json.load(open(orig / "inventory" / f"gt_{g['gt']}.json"))
        cg = canon(rg, g["kind"])
        c = canon(r, g["kind"])
        row = dict(
            set=v,
            gt=g["gt"],
            cid=x["cid"],
            has_part=c is not None,
            maxdim_rel_err=round(
                abs(float(max(E(r["bounds_collision"]))) / float(max(E(rg["bounds_collision"]))) - 1), 4
            ),
        )
        if c is not None:
            row.update(
                size_log_err=round(float(np.mean([lg(p, q) for p, q in zip(c["ext"], cg["ext"])])), 4),
                part_width_log_err=round(lg(c["width"], cg["width"]), 4),
                part_height_log_err=round(lg(c["height"], cg["height"]), 4),
            )
            if g["kind"] == "close_door":
                row["hinge_side_match"] = bool(c["side"] == cg["side"])
        ae.append(row)


def med(k, rs):
    v = [r[k] for r in rs if k in r]
    return round(statistics.median(v), 4) if v else None


doors = [r for r in ae if "hinge_side_match" in r]
out["secondary"]["randcat_asset_errors"] = dict(
    n=len(ae),
    has_part=sum(r["has_part"] for r in ae),
    maxdim_rel_err=med("maxdim_rel_err", ae),
    size_log_err=med("size_log_err", ae),
    part_width_log_err=med("part_width_log_err", ae),
    part_height_log_err=med("part_height_log_err", ae),
    hinge_side_match=f"{sum(r['hinge_side_match'] for r in doors)}/{len(doors)}",
    rows=ae,
)
# randcat builds past the method's level caps; the main contrasts without the flagged objects (sensitivity)
CAP0 = {0: 90.0, 1: 90.0, 2: 90.0, 3: 120.0, 4: 170.0}
BUILDER = str(HERE / "materialize_longer_caps.py")


def over_cap(folder):
    m = folder / "asset_manifest.json"
    if not m.exists():
        return None
    hits = []
    for link, d in (json.load(open(m)).get("collision_diagnostics") or {}).items():
        for pc in d.get("pieces", []):
            for t in pc.get("trials", []):
                if not isinstance(t.get("level"), int) or t.get("skipped"):
                    continue
                s = float(t.get("seconds") or 0)
                if t.get("timeout") or s > CAP0[t["level"]]:
                    hits.append(
                        dict(
                            link=link,
                            piece=pc["cache_key"][:12],
                            level=t["level"],
                            seconds=round(s, 1),
                            timeout=bool(t.get("timeout")),
                            passed=bool(t.get("pass")),
                            from_cache=bool(t.get("from_cache")),
                        )
                    )
    return hits


blist = []
flag = set()
nomf = []
wrong = []
for v in ("first", "second"):
    for gt, x in sorted(rc[v].items()):
        tk = x.get("taken")
        for s in x["randcat_skipped"] + ([tk] if tk else []):
            if (s.get("builder"), s.get("budget_s")) != (BUILDER, 2500.0):
                wrong.append(s["name"])
            h = over_cap(CR / v / "builds" / s["name"]) if s.get("exported") else None
            if s.get("exported") and h is None:
                nomf.append(s["name"])
            blist.append(
                dict(
                    set=v,
                    gt=gt,
                    cid=s["cid"],
                    name=s["name"],
                    taken=s is tk,
                    exported=bool(s.get("exported")),
                    reason=s.get("reason"),
                    build_s=s.get("build_s"),
                    levels_over_original_cap=h,
                )
            )
            if s is tk and h:
                flag.add((v, gt))
if (nomf or wrong) and not a.allow_incomplete:
    raise SystemExit(
        f"randcat builds without asset_manifest.json {nomf[:3]} ({len(nomf)}) or not built with the longer level caps and 2,500 s {wrong[:3]} ({len(wrong)})"
    )
keep = [r for r in rows if (r["version"], r["gt"]) not in flag]
GS = {
    "second": [r for r in keep if r["version"] == "second"],
    "first": [r for r in keep if r["version"] == "first"],
    "pooled": keep,
}
out["longer_caps"] = dict(
    builder="the method builder with the level caps x1.25, budget 2,500 s",
    original_caps_s=CAP0,
    rule="flagged: the taken randcat build has a decomposition level (any link, any piece; skipped levels left out) whose seconds with snapping and audit exceed the original cap of the level, or that timed out",
    flagged_gts=sorted(f"{v}:{g}" for v, g in flag),
    sensitivity_without_flagged={
        k: (paired_contrast(x, ["ours"], ["randcat"], key="gt", reps=2000, perms=10000) if x else None)
        for k, x in GS.items()
    },
    builds_with_levels_over_original_cap=[b for b in blist if b["levels_over_original_cap"]],
    builds=blist,
    exported_without_manifest=nomf,
    not_built_with_longer_caps=wrong,
)
pg = {}
for r in rows:
    x = pg.setdefault(f"{r['version']}:{r['gt']}", {}).setdefault(r["source"], [0, 0, 0])
    x[0] += r["passed"]
    x[1] += 1
    x[2] += r["render_failure"]
out["per_gt"] = pg
out["provenance"] = {f"{v}:{gt}:{s}": h for (v, gt, s), h in prov.items()}
out["incomplete"] = missing
f = Path(a.out or CR / "summary.json")
f.write_text(json.dumps(out, indent=1))
print(
    json.dumps(
        dict(
            out=str(f),
            main={
                k: {x: v.get(x) for x in ("estimate", "ci95", "p_sign_flip", "assets")} for k, v in out["main"].items()
            },
            rates={k: {s: v[s]["rate"] for s in v} for k, v in out["by_source"].items()},
            mechanism=out["secondary"]["mechanism_of_drawn_entries"],
            incomplete=len(missing),
            longer_caps=dict(
                flagged=out["longer_caps"]["flagged_gts"],
                sensitivity={
                    k: ({x: v.get(x) for x in ("estimate", "ci95", "p_sign_flip", "assets")} if v else None)
                    for k, v in out["longer_caps"]["sensitivity_without_flagged"].items()
                },
            ),
        )
    )
)
