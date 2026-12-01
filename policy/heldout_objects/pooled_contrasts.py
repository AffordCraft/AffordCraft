"""Analyses across the two sets of held-out objects (first set: 15 objects, second set: 50), after run_study.py summary of both.
 - second set alone: the two primary contrasts of its summary.json (Holm over the two);
 - pooled: the same two contrasts over all 65 objects, rows rebuilt from summary_per_gt.json of both roots (per object and
   source: passed, episodes, render failures), paired_contrast (bootstrap over objects, two-sided sign-flip test), Holm over
   the two;
 - Stouffer: per primary contrast z_i = sign(estimate_i) * Phi^-1(1 - p_i / 2) of each set, Z = (sqrt(n1) z1 + sqrt(n2) z2) /
   sqrt(n1 + n2) with n the objects of each contrast, two-sided p.
Writes <second set root>/pooled_summary.json.
usage: pooled_contrasts.py <first set root> <second set root>"""

import json, math, statistics, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "unseen_assets")]
from study_common import paired_contrast, holm

FIRST, SECOND = Path(sys.argv[1]), Path(sys.argv[2])
PRIMARY = [("ours", "rand1est"), ("ours_part", "rand1estp")]
s1, s2 = json.loads((FIRST / "summary.json").read_text()), json.loads((SECOND / "summary.json").read_text())
if s1.get("provisional") or s2.get("provisional"):
    sys.exit("a provisional summary: run run_study.py summary on a finished evaluation first")
g2 = json.loads((SECOND / "gt.json").read_text())
if not g2.get("second_set"):
    sys.exit(f"{SECOND}/gt.json is not the second-set selection")


def rows(root, tag):
    out = []
    for gt, srcs in json.loads((root / "summary_per_gt.json").read_text()).items():
        for src, (k, n, rf) in srcs.items():
            out += [dict(gt=f"{tag}:{gt}", head=src, passed=True, render_failure=False)] * k
            out += [dict(gt=f"{tag}:{gt}", head=src, passed=False, render_failure=False)] * (n - k - rf)
            out += [dict(gt=f"{tag}:{gt}", head=src, passed=False, render_failure=True)] * rf
    return out


R = rows(FIRST, "first") + rows(SECOND, "second")


def check(s, root, tag):
    # the rebuilt rows give the contrasts of the summary (same estimate and GT count)
    for x, y in PRIMARY:
        c = paired_contrast(rows(root, tag), [x], [y], key="gt", perms=10000)
        d = s["primary"]["contrasts"][f"{x}-{y}"]
        if c["estimate"] != d["estimate"] or c["assets"] != d["assets"]:
            sys.exit(f"{root}: rows rebuilt from summary_per_gt.json give {c} for {x}-{y}, the summary {d}")


check(s1, FIRST, "first")
check(s2, SECOND, "second")
pooled = {f"{x}-{y}": paired_contrast(R, [x], [y], key="gt", perms=10000) for x, y in PRIMARY}
for k, p in zip(pooled, holm([v["p_sign_flip"] for v in pooled.values()])):
    pooled[k]["p_holm"] = p
N = statistics.NormalDist()


def z(c):
    p = min(max(c["p_sign_flip"], 1e-12), 1.0)
    return math.copysign(N.inv_cdf(1 - p / 2), c["estimate"]) if c["estimate"] else 0.0


stouffer = {}
for x, y in PRIMARY:
    k = f"{x}-{y}"
    a, b = s1["primary"]["contrasts"][k], s2["primary"]["contrasts"][k]
    n1, n2 = a["assets"], b["assets"]
    Z = (math.sqrt(n1) * z(a) + math.sqrt(n2) * z(b)) / math.sqrt(n1 + n2)
    stouffer[k] = dict(
        z_first=round(z(a), 4),
        z_second=round(z(b), 4),
        n_first=n1,
        n_second=n2,
        Z=round(Z, 4),
        p_two_sided=round(2 * (1 - N.cdf(abs(Z))), 5),
    )
out = dict(
    analysis="two sets of held-out objects",
    first_set=dict(
        note="first set: primary contrasts of its summary",
        primary=s1["primary"]["contrasts"],
        by_source={k: v["rate"] for k, v in s1["by_source"].items()},
    ),
    second_set=dict(
        note="second set only, same methods, Holm over the two",
        gts=len(g2["gts"]),
        selection=g2["second_set"],
        primary=s2["primary"]["contrasts"],
        by_source={k: v["rate"] for k, v in s2["by_source"].items()},
    ),
    pooled=dict(note="both sets pooled", gts=len({r["gt"] for r in R}), primary=pooled),
    stouffer=stouffer,
)
(SECOND / "pooled_summary.json").write_text(json.dumps(out, indent=1))
print(
    json.dumps(
        dict(
            second_set={
                k: (v["estimate"], v["p_sign_flip"], v.get("p_holm")) for k, v in s2["primary"]["contrasts"].items()
            },
            pooled={k: (v["estimate"], v["p_sign_flip"], v["p_holm"]) for k, v in pooled.items()},
            stouffer={k: (v["Z"], v["p_two_sided"]) for k, v in stouffer.items()},
        )
    )
)
