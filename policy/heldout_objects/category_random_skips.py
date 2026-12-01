#!/usr/bin/env python3
"""ours minus randcat without the objects whose randcat draw skipped an entry: (a) without the first-set object 7263 (its skip
replaced an entry with the object's mechanism by one without); (b) without all four objects with a skip (first set 7263; second
set 45374, 48490, 32761). Rows are rebuilt from the summary's per-object counts [passed, episodes, render failures];
study_common.paired_contrast as the main reading (2,000 object resamples, 10,000 sign flips, seed 0). The rebuilt rows must give
the main reading of the summary exactly.
usage: category_random_skips.py <category-random summary.json>"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "unseen_assets")]
from study_common import paired_contrast

s = json.load(open(sys.argv[1]))
pg = s["per_gt"]


def rows(drop=frozenset(), ver=None):
    out = []
    for key, src in pg.items():
        v, gt = key.split(":")
        if (ver and v != ver) or key in drop:
            continue
        for h in ("ours", "randcat"):
            k, n, rf = src[h]
            out += (
                [dict(gt=gt, head=h, passed=True, render_failure=False)] * k
                + [dict(gt=gt, head=h, passed=False, render_failure=False)] * (n - rf - k)
                + [dict(gt=gt, head=h, passed=False, render_failure=True)] * rf
            )
    return out


def c(r):
    x = paired_contrast(r, ["ours"], ["randcat"], key="gt", reps=2000, perms=10000)
    return {k: x.get(k) for k in ("estimate", "a", "b", "ci95", "p_sign_flip", "assets")}


G = (("pooled", None, "pooled_65"), ("first", "first", "first_15"), ("second", "second", "second_50"))
out = {"check_main": {}}
for g, v, m in G:
    x = c(rows(ver=v))
    f = {k: s["main"][m].get(k) for k in x}
    out["check_main"][g] = dict(
        rebuilt=x,
        summary=f,
        same=x["estimate"] == f["estimate"]
        and list(x["ci95"]) == list(f["ci95"])
        and x["p_sign_flip"] == f["p_sign_flip"]
        and x["assets"] == f["assets"],
    )
if not all(v["same"] for v in out["check_main"].values()):
    print(json.dumps(out["check_main"]))
    sys.exit("the rebuilt rows do not give the main reading")
for name, drop in (
    ("a_without_first_7263", {"first:7263"}),
    ("b_without_4_skip_objects", {"first:7263", "second:45374", "second:48490", "second:32761"}),
):
    out[name] = {g: c(rows(frozenset(drop), v)) for g, v, _ in G}
print(json.dumps(out, indent=1))
