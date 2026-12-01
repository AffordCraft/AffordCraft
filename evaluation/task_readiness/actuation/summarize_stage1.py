"""Summarize stage 1 of the actuation test (results_w*.jsonl of one or more output directories) per method, under
criteria.json (its sha256 is checked). Every rate is given with and without the tuning assets (--tuning-runs: the output
directories of the tuning set) and with a Wilson 95 % interval.

Per asset, at sweep threshold theta (secondary in the criteria):
  actuated   = run finished without timeout/instability, at least one tested joint has a non-degenerate range, every tested
               non-degenerate joint swept >= theta of its limit range, grounded side <= 5 cm and <= 5 deg on every stroke;
  clean      = actuated and no stroke added more than tau of interpenetration;
  usable     = clean and the main joint (largest moving part) swept >= 30 deg / 5 cm.
Per input (secondary): actuated assets over the method's inputs; inputs whose asset was not tested (USD not available) are
left out of the denominator. Main metric (reference part, needs the photograph labels of the human annotation): see
--photo-labels.
Coverage: accepted articulated assets, tested, not tested, by category (inputs.json target_noun) and by joint type.
Writes <out>.json and <out>.md."""

import argparse, glob, hashlib, json, math, os, statistics as st, sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from actuation_common import CRITERIA_SHA256  # noqa: E402

NAMES = {
    "affordcraft": "AffordCraft (ours)",
    "physx_anything": "PhysX-Anything",
    "pact": "PAct",
    "physx_omni": "PhysX-Omni",
    "gpt6_agent": "GPT-6 Astra agent",
    "articulate_anything": "Articulate-Anything (adapted)",
}
ORDER = list(NAMES)
SUBSET_METHODS = ("gpt6_agent", "articulate_anything")
DRIFT_M = DRIFT_DEG = SWEEP = MAIN_TAU = STROKE_DEG = STROKE_M = THETAS = TAUS = None


def set_criteria(cr):
    global DRIFT_M, DRIFT_DEG, SWEEP, MAIN_TAU, STROKE_DEG, STROKE_M, THETAS, TAUS
    t = cr["stage1_joint"]["thresholds"]
    DRIFT_M, DRIFT_DEG, SWEEP, MAIN_TAU = (
        t["grounded_drift_m_max"],
        t["grounded_drift_deg_max"],
        t["sweep_fraction_min"],
        t["new_interpenetration_m_max"],
    )
    STROKE_DEG, STROKE_M = t["stroke_revolute_deg_min"], t["stroke_prismatic_m_min"]
    THETAS = tuple(cr["stage1_metrics"]["sweeps"]["sweep_fraction_min"])
    TAUS = tuple(cr["stage1_metrics"]["sweeps"]["new_interpenetration_m_max"])


def load(dirs):
    recs = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "results_w*.jsonl"))):
            for line in open(f):
                if line.strip():
                    r = json.loads(line)
                    recs[(r["method"], r["source_id"])] = r
    return recs


def joints_ok(r):
    return [j for j in r.get("joints", []) if j.get("status") != "degenerate_range"]


def swept_abs(j):
    s = j.get("swept")
    if s is None:
        return None
    return math.degrees(s) if j["type"] == "revolute" else s


def joint_moves(j, theta=None):
    theta = SWEEP if theta is None else theta
    return (
        j.get("status") == "ok"
        and (j.get("sweep_fraction") or 0) >= theta
        and (j.get("grounded_drift_m") or 0) <= DRIFT_M
        and (j.get("grounded_drift_deg") or 0) <= DRIFT_DEG
    )


def joint_clean(j):
    return joint_moves(j) and (j.get("interference_new_m") or 0) <= MAIN_TAU


def joint_stroke(j):
    s = swept_abs(j) or 0
    return joint_clean(j) and s >= (STROKE_DEG if j["type"] == "revolute" else STROKE_M)


def classify(r, theta=None, tau=None):
    """returns (actuated, clean, usable, reason)"""
    theta = SWEEP if theta is None else theta
    tau = MAIN_TAU if tau is None else tau
    st_ = r.get("status")
    if st_ in ("infrastructure_error", "process_crash"):
        return None, None, None, "infrastructure"
    if st_ == "no_testable_joint":
        return False, False, False, "no_testable_joint"
    if st_ == "timeout":
        return False, False, False, "timeout"
    js = joints_ok(r)
    if not js:
        return False, False, False, "degenerate_range_only"
    if st_ != "ok" or any(j.get("status") != "ok" for j in js):
        return False, False, False, "unstable"
    if any(
        (j.get("grounded_drift_m", j.get("base_drift_m")) or 0) > DRIFT_M
        or (j.get("grounded_drift_deg", j.get("base_drift_deg")) or 0) > DRIFT_DEG
        for j in js
    ):
        return False, False, False, "base_moved"
    low = [j for j in js if (j.get("sweep_fraction") or 0) < theta]
    if low:
        j = min(low, key=lambda x: x.get("sweep_fraction") or 0)
        why = (
            "stalled_by_own_part"
            if j.get("self_contacts")
            else "stalled_by_floor" if j.get("floor_contacts") else "stalled_other"
        )
        return False, False, False, why
    if any((j.get("interference_new_m") or 0) > tau for j in js):
        return True, False, False, "sweeps_through_own_body"
    main = main_joint(r)
    s = swept_abs(main) or 0
    big = s >= (STROKE_DEG if main["type"] == "revolute" else STROKE_M)
    return True, True, big, "ok" if big else "main_range_small"


def main_joint(r):
    js = joints_ok(r)
    if not js:
        return None
    return next((j for j in js if j["joint"] == r.get("main_joint")), None) or max(
        js, key=lambda x: x.get("moving_size_m") or 0
    )


def main_actuated(r):
    if r.get("status") != "ok":
        return False
    mj = main_joint(r)
    return mj is not None and joint_moves(mj)


def actuated_any_base(r):
    js = joints_ok(r)
    if r.get("status") != "ok" or not js or any(j.get("status") != "ok" for j in js):
        return False
    return all((j.get("sweep_fraction") or 0) >= SWEEP for j in js)


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, 100 * (c - h)), 1), round(min(100.0, 100 * (c + h)), 1)]


def rate(k, n):
    return dict(k=k, n=n, pct=round(100.0 * k / n, 1) if n else None, ci=wilson(k, n))


def per_method(rs):
    valid = [r for r in rs if classify(r)[0] is not None]
    n = len(valid)
    row = dict(evaluated=len(rs), valid=n, infrastructure=len(rs) - n)
    c = [classify(r) for r in valid]
    row["actuated"] = rate(sum(1 for x in c if x[0]), n)
    row["clean"] = rate(sum(1 for x in c if x[1]), n)
    row["usable"] = rate(sum(1 for x in c if x[2]), n)
    row["reasons"] = dict(Counter(x[3] for x in c))
    row["main_actuated"] = rate(sum(1 for r in valid if main_actuated(r)), n)
    row["actuated_any_base"] = rate(sum(1 for r in valid if actuated_any_base(r)), n)
    row["theta_sweep"] = {
        str(t): dict(
            actuated=rate(sum(1 for r in valid if classify(r, t)[0]), n),
            clean=rate(sum(1 for r in valid if classify(r, t)[1]), n),
        )
        for t in THETAS
    }
    row["tau_sweep"] = {str(t): rate(sum(1 for r in valid if classify(r, None, t)[1]), n) for t in TAUS}
    js = [j for r in valid for j in joints_ok(r)]
    row["joints_tested"] = len(js)
    row["joints_move_by_type"] = {
        t: rate(sum(1 for j in js if j["type"] == t and joint_moves(j)), sum(1 for j in js if j["type"] == t))
        for t in ("revolute", "prismatic")
    }
    row["joints_interference_gt"] = rate(sum(1 for j in js if (j.get("interference_new_m") or 0) > MAIN_TAU), len(js))
    mains = [main_joint(r) for r in valid if main_joint(r)]
    rev = [swept_abs(j) for j in mains if j["type"] == "revolute" and swept_abs(j) is not None]
    pri = [swept_abs(j) for j in mains if j["type"] == "prismatic" and swept_abs(j) is not None]
    row["main_revolute_swept_deg_median"] = round(st.median(rev), 1) if rev else None
    row["main_prismatic_swept_cm_median"] = round(100 * st.median(pri), 2) if pri else None
    row["degenerate_joints"] = sum(
        1 for r in valid for j in r.get("joints", []) if j.get("status") == "degenerate_range"
    )
    secs = [r.get("seconds") for r in rs if r.get("seconds")]
    row["seconds_mean"] = round(st.mean(secs), 1) if secs else None
    row["sha_mismatch"] = sum(1 for r in rs if r.get("sha_ok") is False)
    return row, valid


# ---- reference part (main metric; needs the photograph labels of the human annotation) ----
def words_fn():
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository root: the method package affordcraft/
    from affordcraft.mechanism import words

    return words


def ours_ref_joints(entry, wanted, words):
    lab = {p["link"]: p for p in entry.get("semantic_parts") or [] if isinstance(p, dict) and p.get("link")}
    out = []
    try:
        root = ET.parse((entry.get("urdf") or {}).get("path")).getroot()
    except Exception:
        return out
    for j in root.iter("joint"):
        ch = j.find("child")
        if j.get("type") in ("revolute", "continuous", "prismatic") and ch is not None:
            p = lab.get(ch.get("link")) or {}
            if p.get("joint_semantic") in ("hinge", "slider") and set(wanted) & set(words(p.get("part"))):
                out.append(j.get("name"))
    return out


def reference_metric(recs, jobs, inputs, cov_missing, cr, labels_path, jid_path, catalog_path, tuning):
    """per method, on inputs whose photograph label needs a movable part: delivered, reference part found, its joint moves."""
    words = words_fn()
    opt = cr["reference_part"]["part_option_words"]
    lab = {}
    for l in open(labels_path, encoding="utf-8"):
        if l.strip():
            x = json.loads(l)
            lab[x["input_id"]] = x
    jid = defaultdict(dict)
    if jid_path:
        for l in open(jid_path, encoding="utf-8"):
            if l.strip():
                x = json.loads(l)
                jid[x["method"]][x["input_id"]] = x.get("joint_ids") or []
    cat = {str(e["candidate_id"]): e for e in json.load(open(catalog_path))["entries"]} if catalog_path else {}
    need = {i: x for i, x in lab.items() if x.get("target_ok") and x.get("part") not in (None, "none")}
    out = {}
    for m in ORDER:
        ids = [
            i
            for i in need
            if (inputs.get(i, {}).get("subset200") if m in SUBSET_METHODS else True)
            and i not in cov_missing.get(m, set())
        ]
        for tag, keep in (("with_tuning", lambda i: True), ("without_tuning", lambda i: (m, i) not in tuning)):
            sel = [i for i in ids if keep(i)]
            k = 0
            why = Counter()
            left_out = Counter()
            for i in sel:
                r = recs.get((m, i))
                x = need[i]
                if r is None:
                    why["no_articulated_asset"] += 1
                    continue
                if r.get("status") in ("infrastructure_error", "process_crash"):
                    left_out["infrastructure"] += 1
                    continue
                if m == "affordcraft":
                    w = opt.get(x["part"]) or words(x.get("part_text") or "")
                    refs = ours_ref_joints(cat.get(str(jobs.get((m, i), {}).get("candidate_id")), {}), w, words)
                else:
                    refs = jid.get(m, {}).get(i)
                    if refs is None:
                        left_out["joint_id_not_labelled"] += 1
                        continue
                by = {j["joint"]: j for j in r.get("joints", [])}
                if not refs:
                    why["part_missing"] += 1
                    continue
                if any(joint_moves(by[n]) for n in refs if n in by):
                    k += 1
                else:
                    why["part_does_not_move"] += 1
            out.setdefault(m, {})[tag] = dict(
                rate=rate(k, len(sel) - sum(left_out.values())), why_not=dict(why), left_out=dict(left_out)
            )
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--runs", nargs="+", required=True)
    a.add_argument("--jobs", nargs="*", default=[])
    a.add_argument("--criteria", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "criteria.json"))
    a.add_argument("--tuning-runs", nargs="*", default=[], help="stage-1 output directories of the tuning set")
    a.add_argument(
        "--inputs",
        required=True,
        help='inputs.json of the annotation set: {"inputs": [{input_id, target_noun, subset200}]}',
    )
    a.add_argument(
        "--coverage", required=True, help='{"methods": {method: {articulated_passes, missing_ids: [{source_id}]}}}'
    )
    a.add_argument(
        "--not-tested",
        help="{method: [source_id, ...]} of accepted articulated assets whose USD was not available (full list)",
    )
    a.add_argument(
        "--photo-labels", help="adjudicated photograph labels: {input_id, target_ok, part, part_text, motion} per line"
    )
    a.add_argument("--joint-ids", help="asset-page answers: {method, input_id, joint_ids} per line")
    a.add_argument("--catalog")
    a.add_argument(
        "--tuning-ignore-methods", nargs="*", default=[], help="methods whose tuning-set records are not left out"
    )
    a.add_argument("--out", required=True)
    a.add_argument("--title", default="Stage 1: joint actuation")
    args = a.parse_args()
    cr = json.load(open(args.criteria, encoding="utf-8"))
    h = hashlib.sha256(open(args.criteria, "rb").read()).hexdigest()
    assert h == CRITERIA_SHA256, "criteria file is not the published criteria.json"
    set_criteria(cr)
    recs = load(args.runs)
    tuning = set(load(args.tuning_runs)) if args.tuning_runs else set()
    tuning = {k for k in tuning if k[0] not in set(args.tuning_ignore_methods)}
    jobs = {}
    for f in args.jobs:
        for line in open(f):
            if line.strip():
                j = json.loads(line)
                jobs[(j["method"], j["source_id"])] = j
    inputs = {x["input_id"]: x for x in json.load(open(args.inputs))["inputs"]}
    cov = json.load(open(args.coverage))["methods"]
    cov_missing = {m: {x["source_id"] for x in v.get("missing_ids", [])} for m, v in cov.items()}
    if args.not_tested:
        cov_missing = {m: set(v) for m, v in json.load(open(args.not_tested)).items() if isinstance(v, list)}
    out = dict(
        criteria=args.criteria,
        criteria_sha256=h,
        runs=args.runs,
        assets=len(recs),
        tuning_assets=len(tuning),
        methods={},
    )
    out["tuning_ignore_methods"] = args.tuning_ignore_methods
    by = defaultdict(list)
    for (m, _), r in recs.items():
        by[m].append(r)
    for m in ORDER:
        rs = by.get(m, [])
        row = dict(
            name=NAMES[m],
            jobs_listed=sum(1 for k in jobs if k[0] == m),
            articulated_passes=cov.get(m, {}).get("articulated_passes"),
            not_tested=len(cov_missing.get(m, ())),
        )
        row["with_tuning"], valid = per_method(rs)
        row["without_tuning"], valid_np = per_method([r for r in rs if (m, r["source_id"]) not in tuning])
        row["tuning_assets"] = sum(1 for r in rs if (m, r["source_id"]) in tuning)
        # per input: actuated assets over the method's inputs, not-tested inputs left out
        for tag, vv in (("with_tuning", valid), ("without_tuning", valid_np)):
            for sub in (("all", lambda i: True), ("subset200", lambda i: inputs.get(i, {}).get("subset200"))):
                if m in SUBSET_METHODS and sub[0] == "all":
                    continue
                base = [
                    i
                    for i, x in inputs.items()
                    if sub[1](i)
                    and i not in cov_missing.get(m, set())
                    and (tag == "with_tuning" or (m, i) not in tuning)
                ]
                k = sum(1 for r in vv if classify(r)[0] and r["source_id"] in set(base))
                row[tag][f"per_input_actuated_{sub[0]}"] = rate(k, len(base))
        # coverage by category and joint type
        cats = Counter((inputs.get(r["source_id"], {}).get("target_noun") or "?") for r in rs)
        miss = Counter((inputs.get(i, {}).get("target_noun") or "?") for i in cov_missing.get(m, ()))
        row["coverage_by_category"] = {
            c: dict(tested=cats.get(c, 0), not_tested=miss.get(c, 0)) for c in sorted(set(cats) | set(miss))
        }
        jt = Counter(j["type"] for r in rs for j in r.get("joints", []))
        row["tested_joint_types"] = dict(jt)
        out["methods"][m] = row
    if args.photo_labels:
        out["reference_part"] = reference_metric(
            recs, jobs, inputs, cov_missing, cr, args.photo_labels, args.joint_ids, args.catalog, tuning
        )
    json.dump(out, open(args.out + ".json", "w"), indent=1)
    open(args.out + ".md", "w", encoding="utf-8").write(md(out, args.title))
    print(open(args.out + ".md", encoding="utf-8").read())


def md(out, title):
    f = lambda x: f"{x['k']}/{x['n']} ({x['pct']}%, {x['ci'][0]}-{x['ci'][1]})" if x and x["n"] else "-"
    g = lambda x: f"{x['pct']}" if x and x["n"] else "-"
    M = out["methods"]
    L = [
        f"# {title}",
        "",
        f"Criteria file `{os.path.basename(out['criteria'])}`, sha256 `{out['criteria_sha256'][:12]}...`. Intervals: Wilson 95%.",
        "",
    ]
    if "reference_part" in out:
        L += [
            "## Main metric: reference part (inputs whose photograph needs a movable part)",
            "",
            "| Method | With tuning assets | Without tuning assets | Why not (with tuning assets) | Left out of the denominator (with tuning assets) |",
            "|---|---|---|---|---|",
        ]
        for m, v in out["reference_part"].items():
            L.append(
                f"| {NAMES[m]} | {f(v['with_tuning']['rate'])} | {f(v['without_tuning']['rate'])} | "
                + ", ".join(f"{k} {c}" for k, c in v["with_tuning"]["why_not"].items())
                + " | "
                + ", ".join(f"{k} {c}" for k, c in v["with_tuning"]["left_out"].items())
                + " |"
            )
        L.append("")
    else:
        L += [
            "The main metric (a joint of the labelled part moves) needs the photograph labels and the joint ids of the external assets; this table has the secondary metrics only.",
            "",
        ]
    for tag, name in (("with_tuning", "with tuning assets"), ("without_tuning", "without tuning assets")):
        L += [
            f"## Per asset ({name})",
            "",
            "| Method | Valid assets | Every joint moves, base steady | and does not pass through itself | and main part travel enough | Main joint only | Base ignored | Main failures |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for m, r in M.items():
            x = r[tag]
            top = ", ".join(f"{k} {v}" for k, v in sorted(x["reasons"].items(), key=lambda kv: -kv[1]) if k != "ok")
            L.append(
                f"| {r['name']} | {x['valid']} | {f(x['actuated'])} | {f(x['clean'])} | {f(x['usable'])} | {f(x['main_actuated'])} | {f(x['actuated_any_base'])} | {top} |"
            )
        L += [
            "",
            f"Inputs with an articulated asset whose every joint moves ({name}; inputs not tested are left out of the denominator):",
            "",
            "| Method | All inputs | 200 subset |",
            "|---|---|---|",
        ]
        for m, r in M.items():
            x = r[tag]
            L.append(
                f"| {r['name']} | {f(x.get('per_input_actuated_all'))} | {f(x.get('per_input_actuated_subset200'))} |"
            )
        L.append("")
    L += [
        "## Threshold sweep (with tuning assets, moves / and does not pass through itself, %)",
        "",
        "| Method | " + " | ".join(f">={t}" for t in THETAS) + " |",
        "|---" * (len(THETAS) + 1) + "|",
    ]
    for m, r in M.items():
        L.append(
            f"| {r['name']} | "
            + " | ".join(
                f"{g(r['with_tuning']['theta_sweep'][str(t)]['actuated'])} / {g(r['with_tuning']['theta_sweep'][str(t)]['clean'])}"
                for t in THETAS
            )
            + " |"
        )
    L += [
        "",
        'Interpenetration tolerance (with tuning assets, "does not pass through itself" at sweep >= 0.8, %):',
        "",
        "| Method | " + " | ".join(f"{t*100:g} cm" for t in TAUS) + " |",
        "|---" * (len(TAUS) + 1) + "|",
    ]
    for m, r in M.items():
        L.append(f"| {r['name']} | " + " | ".join(g(r["with_tuning"]["tau_sweep"][str(t)]) for t in TAUS) + " |")
    L += [
        "",
        "## Per joint (with tuning assets)",
        "",
        "| Method | Joints tested | Revolute moves | Prismatic moves | New interpenetration over 2 cm | Main revolute, median swept (deg) | Main prismatic, median swept (cm) | Degenerate range | Seconds per asset | sha mismatch |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m, r in M.items():
        x = r["with_tuning"]
        L.append(
            f"| {r['name']} | {x['joints_tested']} | {f(x['joints_move_by_type']['revolute'])} | {f(x['joints_move_by_type']['prismatic'])} | {f(x['joints_interference_gt'])} | "
            f"{x['main_revolute_swept_deg_median']} | {x['main_prismatic_swept_cm_median']} | {x['degenerate_joints']} | {x['seconds_mean']} | {x['sha_mismatch']} |"
        )
    L += [
        "",
        "## Coverage",
        "",
        "| Method | Accepted with joints | Tested | Not tested (neither numerator nor denominator) | Tuning assets among them | Joint types tested |",
        "|---|---|---|---|---|---|",
    ]
    for m, r in M.items():
        L.append(
            f"| {r['name']} | {r['articulated_passes']} | {r['with_tuning']['evaluated']} | {r['not_tested']} | {r['tuning_assets']} | {r['tested_joint_types']} |"
        )
    for m, r in M.items():
        if r["not_tested"]:
            L += [
                "",
                f"{r['name']} by category (tested / not tested): "
                + "; ".join(f"{c} {v['tested']}/{v['not_tested']}" for c, v in r["coverage_by_category"].items()),
            ]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
