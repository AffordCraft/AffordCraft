#!/usr/bin/env python3
"""randcat's success over the 65 objects with the per-source interval of paper_numbers.py (held-out table, "95% interval (65)"):
rows tagged first:/second: per object, render failures left out, Wilson, study_common.bootstrap_assets over objects (2,000
resamples, seed 0). Check first: the same code on the two sets' per-object files gives paper_numbers.py's rand1est and ours rows.
usage: category_random_interval.py <category-random summary.json> <first set root> <second set root>"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "unseen_assets")]
from study_common import wilson, bootstrap_assets


def rows(per, tag):  # paper_numbers.py rows()
    out = []
    for gt, srcs in per.items():
        for src, (k, n, rf) in srcs.items():
            out += [dict(gt=f"{tag}:{gt}", source=src, passed=True, render_failure=False)] * k
            out += [dict(gt=f"{tag}:{gt}", source=src, passed=False, render_failure=False)] * (n - k - rf)
            out += [dict(gt=f"{tag}:{gt}", source=src, passed=False, render_failure=True)] * rf
    return out


def agg(rs, src):  # paper_numbers.py agg()
    q = [r for r in rs if r["source"] == src]
    ok = [r for r in q if not r["render_failure"]]
    k = sum(r["passed"] for r in ok)
    return dict(
        success=f"{k}/{len(ok)}",
        rate=round(k / len(ok), 4),
        wilson=wilson(k, len(ok)),
        gt_bootstrap=bootstrap_assets(ok, key="gt"),
        gts=len({r["gt"] for r in q}),
    )


sets = rows(json.load(open(Path(sys.argv[2]) / "summary_per_gt.json")), "first") + rows(
    json.load(open(Path(sys.argv[3]) / "summary_per_gt.json")), "second"
)
check = {s: agg(sets, s) for s in ("ours", "rand1est")}
pg = json.load(open(sys.argv[1]))["per_gt"]
cr = []
for key, srcs in pg.items():
    v, gt = key.split(":")
    cr += rows({gt: {"randcat": srcs["randcat"]}}, v)
print(json.dumps(dict(check_sets=check, randcat=agg(cr, "randcat"))))
