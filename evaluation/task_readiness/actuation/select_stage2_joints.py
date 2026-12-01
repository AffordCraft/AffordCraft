"""Stage-2 jobs, one per joint, from stage-1 records (criteria.json, stage2.tested_joints): every joint that moves in
stage 1 (status ok, swept >= 80 % of its limit range, grounded side <= 5 cm and <= 5 deg during its stroke), has finite
limits (not continuous, range <= 360 deg) and an opening stroke >= 20 deg or >= 5 cm, the opening stroke being the distance
from the settled rest position of stage 1 to the opening-side limit (the farther limit; a rest position within 0.5 deg /
1 mm of a limit counts as at that limit; compared with the threshold with a 1e-6 margin, rad / m). Eligibility is decided
here only; stage 2 does not check it again. At most --cap joints per asset, largest moving part first. Assets in
sha256(ORDER_SALT + source_id) order. Writes one job per (asset, joint) with the stage-1 job fields plus joint, main (the
joint is the stage-1 main joint), moving_size_m and opening_stroke (rad / m).
Stage-1 records: lower / upper in degrees for revolute joints (authored), start and range in rad; prismatic in m.

  python select_stage2_joints.py --run STAGE1_OUT [...] --jobs STAGE1_JOBS.jsonl [...] --out JOBS.jsonl [--cap 6]"""

import argparse, glob, hashlib, json, math, os, sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from actuation_common import CRITERIA_SHA256  # noqa: E402

ORDER_SALT = "b2:"  # salt of the asset order; kept so that the job lists are those of the paper's run

a = argparse.ArgumentParser()
a.add_argument("--run", nargs="+", required=True)
a.add_argument("--jobs", nargs="+", required=True)
a.add_argument("--out", required=True)
a.add_argument("--criteria", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "criteria.json"))
a.add_argument("--cap", type=int, default=6)
args = a.parse_args()
raw = open(args.criteria, "rb").read()
assert hashlib.sha256(raw).hexdigest() == CRITERIA_SHA256, "criteria file is not the published criteria.json"
T = json.loads(raw.decode("utf-8"))["stage1_joint"]["thresholds"]
MIN = {"revolute": math.radians(20.0), "prismatic": 0.05}
TOL = {"revolute": math.radians(0.5), "prismatic": 0.001}
jobs = {(j["method"], j["source_id"]): j for f in args.jobs for j in (json.loads(l) for l in open(f) if l.strip())}
recs = {}
for d in args.run:
    for f in sorted(glob.glob(os.path.join(d, "results_w*.jsonl"))):
        for l in open(f):
            if l.strip():
                r = json.loads(l)
                recs[(r["method"], r["source_id"])] = r


def moves(j):
    return (
        j.get("status") == "ok"
        and (j.get("sweep_fraction") or 0) >= T["sweep_fraction_min"]
        and (j.get("grounded_drift_m") or 0) <= T["grounded_drift_m_max"]
        and (j.get("grounded_drift_deg") or 0) <= T["grounded_drift_deg_max"]
    )


def opening(j):
    lo, hi, st = j.get("lower"), j.get("upper"), j.get("start")
    if lo is None or hi is None or st is None or j.get("type") not in MIN:
        return None
    if j["type"] == "revolute":
        lo, hi = math.radians(lo), math.radians(hi)
    if not (math.isfinite(lo) and math.isfinite(hi) and math.isfinite(st)):
        return None
    tol = TOL[j["type"]]
    if abs(st - lo) <= tol:  # settling noise: a rest position this close to a limit counts as at the limit
        st = lo
    elif abs(hi - st) <= tol:
        st = hi
    return max(hi - st, st - lo)


pick = []
per = Counter()
dup = 0
why = Counter()
for k in sorted(recs, key=lambda k: hashlib.sha256((ORDER_SALT + k[1]).encode()).hexdigest()):
    r = recs[k]
    if k not in jobs:
        continue
    names = [j["joint"] for j in r.get("joints", [])]
    if len(names) != len(set(names)):
        dup += 1
        continue  # joint names not unique in this USD: stage 2 addresses joints by name
    el = []
    for j in r.get("joints", []):
        if not moves(j) or j.get("continuous") or j.get("over_360") or j.get("range") is None:
            continue
        op = opening(j)
        if op is None:
            why["no_rest_or_limits"] += 1
            continue
        if op < MIN[j["type"]] - 1e-6:  # margin for single-precision limits
            why["opening_below_threshold"] += 1
            continue
        el.append(dict(j, _opening=op))
    el.sort(key=lambda j: -(j.get("moving_size_m") or 0))
    for j in el[: args.cap]:
        job = dict(jobs[k])
        job.update(
            joint=j["joint"],
            main=j["joint"] == r.get("main_joint"),
            moving_size_m=j.get("moving_size_m"),
            opening_stroke=j["_opening"],
        )
        pick.append(job)
        per[k[0]] += 1
with open(args.out, "w", newline="\n") as f:
    f.write("".join(json.dumps(j) + "\n" for j in pick))
print(
    json.dumps(
        dict(
            jobs=len(pick),
            per_method=dict(per),
            assets=len({(j["method"], j["source_id"]) for j in pick}),
            skipped_duplicate_joint_names=dup,
            not_selected=dict(why),
        )
    )
)
