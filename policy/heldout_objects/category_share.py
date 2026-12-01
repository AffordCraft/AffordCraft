"""Expectation for a control drawn by category only, from the category shares (CPU, read only; no new episodes).
Per object, the pool of the main control without its mechanism condition: catalog entries of the object's catalog category,
minus the object, its near-duplicates (> 0.9), its same-mesh entries and the development entries (select_objects.py, the main
control's draw). Entries whose source mesh is missing are left out (a build that fails on a missing mesh counts, and the draw
takes the next entry); every other build failure is assumed to hit entries with and without the mechanism at the same rate
(break-even check below). share = entries carrying the object's mechanism (PartNet door / drawer semantics, gt_candidates.json:
the main control's condition) / all entries of that pool. Expected success of such a control on an object = share x rand1est's
success on the object (an entry without the mechanism has no part of the object's kind and counts as 10 failures). ours
(category-only instruction) against it, paired by object: 95% interval from 2,000 object resamples (random.Random(0)), two-sided
sign flips (10,000). Also: entries ours selected that carry the object's mechanism vs the expected count under the category
draw (Poisson-binomial); the buildability ratio rho (entries without / with the mechanism) at which the advantage would vanish;
observed skips of the main control's draws.
The method's success on an object comes from each set's summary_per_gt.json. With --reevaluated-first, the first set's
objects take it from the re-evaluation of the method's heads in the category-random evaluation instead (per_gt
'first:<object>' 'ours' of category_random_analysis.py's summary.json, the basis of the category-random comparison); the
second set and rand1est are unchanged.
usage (runtime python): category_share.py <first set root> <second set root> [--reevaluated-first <category-random summary.json>]
"""

import argparse, json, sys, random, math, collections
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "unseen_assets")]
from task_rules import DEV
from near_duplicates import mesh_dups
from study_paths import ROOT, CATALOG, PROJECT_ROOT as P

A = argparse.ArgumentParser()
A.add_argument("first_root")
A.add_argument("second_root")
A.add_argument(
    "--reevaluated-first", default="", help="category-random summary.json: the method's first-set success from it"
)
a = A.parse_args()
CAT = {str(e["candidate_id"]): e for e in json.load(open(CATALOG))["entries"]}
GTC = json.load(open(ROOT / "pools/gt_candidates.json"))
F1, F2 = Path(a.first_root), Path(a.second_root)  # roots of the first and the second set
REEVAL = {}
if a.reevaluated_first:
    REEVAL = {
        k.split(":", 1)[1]: v["ours"]
        for k, v in json.load(open(a.reevaluated_first))["per_gt"].items()
        if k.startswith("first:")
    }


def missing_mesh(c):
    e = CAT[c]
    if e.get("missing_mesh_paths"):
        return True
    v = e.get("visual")
    if isinstance(v, dict) and v.get("path"):
        p = Path(v["path"])
        p = p if p.is_absolute() else P / p
        return not p.exists()
    return False


SETS = dict(
    second=dict(gt=F2 / "gt.json", per=F2 / "summary_per_gt.json", run=F2 / "affordcraft_run/per_input.jsonl"),
    first=dict(gt=F1 / "gt.json", per=F1 / "summary_per_gt.json", run=F1 / "affordcraft_run/per_input.jsonl"),
)
rows = []
checks = {}
skips = {}
for v, f in SETS.items():
    gts = json.load(open(f["gt"]))["gts"]
    per = json.load(open(f["per"]))
    sel = {}
    for l in open(f["run"]):
        r = json.loads(l)
        sel[r["input_id"][2:]] = (
            (r.get("selected_asset") or {}).get("candidate_id") if r.get("physical_pass") is True else None
        )
    pool_ok = 0
    att = 0
    sk = collections.Counter()
    for g in gts:
        c = g["cid"]
        key = "door_links" if g["kind"] == "close_door" else "drawer_links"
        nd = set(g["near_dup_090"]) | set(g["mesh_dups"] if "mesh_dups" in g else mesh_dups(c))
        U = [
            x for x, e in CAT.items() if e.get("category") == g["category"] and x != c and x not in nd and x not in DEV
        ]
        M = [x for x in U if (GTC.get(x) or {}).get(key)]
        pool_ok += len(M) == g.get("random_pool")
        Ub = [x for x in U if not missing_mesh(x)]
        Mb = [x for x in M if not missing_mesh(x)]
        att += len([b for b in g.get("random_builds", []) if not str(b.get("name", "")).startswith("randdef_")]) + len(
            g.get("random_skipped", [])
        )
        for s in g.get("random_skipped", []):
            sk[str(s.get("reason"))[:60]] += 1
        so = sel.get(c)
        oc = per[c]["ours"]  # [passed, episodes, render failures]
        if REEVAL and v == "first":
            if c not in REEVAL:
                raise SystemExit(f"{a.reevaluated_first}: no re-evaluated method counts for first:{c}")
            oc = REEVAL[c]
        rows.append(
            dict(
                set=v,
                gt=c,
                category=g["category"],
                kind=g["kind"],
                pool=len(Ub),
                with_mechanism=len(Mb),
                share=len(Mb) / len(Ub),
                share_all=len(M) / len(U),
                pool_objaverse=sum(x.startswith("objaverse") for x in Ub),
                missing_mesh_left_out=len(U) - len(Ub),
                ours=oc[0] / oc[1],
                rand1est=per[c]["rand1est"][0] / per[c]["rand1est"][1],
                ours_entry=so,
                ours_entry_has_mechanism=bool(so and (GTC.get(str(so)) or {}).get(key)),
            )
        )
    checks[v] = dict(gts=len(gts), mechanism_pool_equals_main_control_pool=f"{pool_ok}/{len(gts)}")
    skips[v] = dict(main_control_draws=att, skipped=sum(sk.values()), reasons=dict(sk))


def boot(d, reps=2000):
    rng = random.Random(0)
    n = len(d)
    b = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return [round(100 * b[int(0.025 * reps)], 1), round(100 * b[int(0.975 * reps) - 1], 1)]


def flip(d, perms=10000):
    rng = random.Random(0)
    obs = abs(sum(d) / len(d))
    hit = sum(abs(sum(x if rng.random() < 0.5 else -x for x in d) / len(d)) >= obs - 1e-12 for _ in range(perms))
    return round((hit + 1) / (perms + 1), 5)


def pbinom(ps):
    dist = [1.0]
    for p in ps:
        nd = [0.0] * (len(dist) + 1)
        for k, q in enumerate(dist):
            nd[k] += q * (1 - p)
            nd[k + 1] += q * p
        dist = nd
    cum = 0
    lo = hi = None
    for k, q in enumerate(dist):
        cum += q
        if lo is None and cum >= 0.025:
            lo = k
        if hi is None and cum >= 0.975:
            hi = k
    return dist, lo, hi


def summary(rs, share="share"):
    e = [r[share] * r["rand1est"] for r in rs]
    o = [r["ours"] for r in rs]
    d = [a - b for a, b in zip(o, e)]
    dist, lo, hi = pbinom([r[share] for r in rs])
    obs = sum(r["ours_entry_has_mechanism"] for r in rs)
    return dict(
        gts=len(rs),
        ours=round(100 * sum(o) / len(o), 1),
        rand1est=round(100 * sum(r["rand1est"] for r in rs) / len(rs), 1),
        derived_control=round(100 * sum(e) / len(e), 1),
        difference_pp=round(100 * sum(d) / len(d), 1),
        ci95_pp=boot(d),
        p_sign_flip=flip(d),
        mean_share=round(sum(r[share] for r in rs) / len(rs), 3),
        ours_entries_with_mechanism=f"{obs}/{len(rs)}",
        expected_with_mechanism_under_derived_draw=round(sum(r[share] for r in rs), 1),
        expected_95=[lo, hi],
        p_at_least_observed=float(f"{sum(dist[obs:]):.2e}"),
    )


def rho_star(rs):
    o = sum(r["ours"] for r in rs)

    def diff(rho):
        return o - sum(
            (
                r["with_mechanism"] / (r["with_mechanism"] + rho * (r["pool"] - r["with_mechanism"])) * r["rand1est"]
                if r["with_mechanism"]
                else 0.0
            )
            for r in rs
        )

    if diff(1.0) <= 0:
        return None
    lo, hi = 1e-6, 1.0
    if diff(lo) > 0:
        return 0.0
    for _ in range(60):
        m = (lo + hi) / 2
        if diff(m) > 0:
            hi = m
        else:
            lo = m
    return round(hi, 3)


out = dict(checks=checks, main_control_skips=skips)
if REEVAL:
    out["first_set_method_success"] = "re-evaluation in the category-random evaluation (" + a.reevaluated_first + ")"
for name, sel_ in (
    ("second_50", lambda r: r["set"] == "second"),
    ("first_15", lambda r: r["set"] == "first"),
    ("pooled_65", lambda r: True),
):
    rs = [r for r in rows if sel_(r)]
    out[name] = dict(
        main=summary(rs),
        all_entries_incl_missing_mesh=summary(rs, "share_all"),
        break_even_buildability_ratio=rho_star(rs),
    )
by = collections.defaultdict(list)
for r in rows:
    by[(r["set"], r["category"], r["kind"])].append(r)
out["pools"] = {
    f"{v}|{c}|{k}": dict(
        gts=len(rs),
        pool_median=sorted(r["pool"] for r in rs)[len(rs) // 2],
        with_mechanism_median=sorted(r["with_mechanism"] for r in rs)[len(rs) // 2],
        share_mean=round(sum(r["share"] for r in rs) / len(rs), 3),
        objaverse_median=sorted(r["pool_objaverse"] for r in rs)[len(rs) // 2],
        missing_mesh_left_out_median=sorted(r["missing_mesh_left_out"] for r in rs)[len(rs) // 2],
    )
    for (v, c, k), rs in sorted(by.items())
}
out["rows"] = rows
print(json.dumps(out))
