"""Summarize stage 2 of the actuation test (jobs of select_stage2_joints.py, records of stage2_open_close.py) per method:
opening and closing with the gripper attached to the handle by a ball joint (no grasp; free-standing assets held at their
start pose). Success: opens to >= 80 % of the stroke and closes back to <= 20 % of it, in any of up to 3 counted
attempts. Eligibility (opening stroke >= 20 deg / 5 cm) is decided at job selection from the rest position of stage 1; a
record with status stroke_too_small would be counted apart, as not tested; a diverged simulation is its own outcome
(sim_diverged, not successful). Outcomes: actuation_common.outcome; criteria.json (its sha256 is checked).

Per method, with and without the tuning assets of stage 2 (--tuning-runs: the output directories of the tuning set):
  per joint        success over the tested joints, by joint type;
  main joint       per asset, the stage-1 main joint (largest moving part), when it was eligible (secondary);
  any joint        per asset, success on at least one tested joint;
  reference part   (needs the photograph labels) inputs whose reference part is door, drawer, lid, screen or sash: success
                   on at least one joint of that part; ours by PartNet labels, external methods by the annotators' joint
                   ids; a part with no tested joint counts as failure with its reason.
--runs: output directories read in order, a later record replacing an earlier one.
Writes <out>.json and <out>.md."""

import argparse, glob, hashlib, json, math, os, statistics as st, sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_stage1 as SUM1  # noqa: E402
from actuation_common import outcome, NOT_COUNTED, CRITERIA_SHA256  # noqa: E402

NAMES = SUM1.NAMES
OPEN_CLOSE = {"door", "drawer", "lid", "screen", "sash"}


def load(dirs, by_joint=True):
    recs = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "results_w*.jsonl"))):
            for line in open(f):
                if line.strip():
                    r = json.loads(line)
                    recs[
                        (
                            (r["method"], r["source_id"], r.get("job_joint", r.get("joint")))
                            if by_joint
                            else (r["method"], r["source_id"])
                        )
                    ] = r
    return recs


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--runs", nargs="+", required=True, help="stage-2 output directories, later ones win")
    a.add_argument("--jobs", required=True, help="stage-2 jobs (select_stage2_joints.py)")
    a.add_argument("--stage1-runs", nargs="+", required=True)
    a.add_argument("--stage1-jobs", nargs="+", required=True)
    a.add_argument("--criteria", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "criteria.json"))
    a.add_argument("--tuning-runs", nargs="*", default=[], help="stage-2 output directories of the tuning set")
    a.add_argument("--inputs", required=True)
    a.add_argument("--not-tested", required=True)
    a.add_argument("--photo-labels")
    a.add_argument("--joint-ids")
    a.add_argument("--catalog")
    a.add_argument("--methods", nargs="*", default=list(NAMES))
    a.add_argument("--tuning-ignore-methods", nargs="*", default=[])
    a.add_argument("--out", required=True)
    a.add_argument(
        "--title",
        default="Stage 2: opening and closing with the gripper attached to the handle by a ball joint (per joint)",
    )
    args = a.parse_args()
    cr = json.load(open(args.criteria, encoding="utf-8"))
    h = hashlib.sha256(open(args.criteria, "rb").read()).hexdigest()
    assert h == CRITERIA_SHA256, "criteria file is not the published criteria.json"
    SUM1.set_criteria(cr)
    recs = load(args.runs)
    jobs = [json.loads(l) for l in open(args.jobs) if l.strip()]
    tuning = {(m, s) for (m, s) in load(args.tuning_runs, by_joint=False)} if args.tuning_runs else set()
    tuning = {k for k in tuning if k[0] not in set(args.tuning_ignore_methods)}
    s1 = SUM1.load(args.stage1_runs)
    s1jobs = {
        (j["method"], j["source_id"]): j
        for f in args.stage1_jobs
        for j in (json.loads(l) for l in open(f) if l.strip())
    }
    inputs = {x["input_id"]: x for x in json.load(open(args.inputs))["inputs"]}
    nt = {m: set(v) for m, v in json.load(open(args.not_tested)).items() if isinstance(v, list)}
    out = dict(criteria_sha256=h, jobs=len(jobs), records=len(recs), tuning_assets=len(tuning), methods={})
    out["tuning_ignore_methods"] = args.tuning_ignore_methods
    by = defaultdict(list)
    for j in jobs:
        r = recs.get((j["method"], j["source_id"], j["joint"]))
        by[j["method"]].append((j, r))
    for m in args.methods:
        rows = by.get(m, [])
        e = dict(name=NAMES[m])
        for tag, keep in (
            ("with_tuning", lambda j: True),
            ("without_tuning", lambda j: (j["method"], j["source_id"]) not in tuning),
        ):
            rr = [(j, r) for j, r in rows if keep(j)]
            done = [(j, r) for j, r in rr if r is not None and outcome(r) not in NOT_COUNTED]
            x = dict(
                jobs=len(rr),
                done=len(done),
                infrastructure=sum(1 for j, r in rr if r is not None and outcome(r) == "infrastructure"),
                not_tested_stroke=sum(1 for j, r in rr if r is not None and outcome(r) == "not_tested_stroke"),
                not_run=sum(1 for j, r in rr if r is None),
            )
            x["per_joint"] = SUM1.rate(sum(1 for j, r in done if outcome(r) == "success"), len(done))
            for t in ("revolute", "prismatic"):
                d_ = [(j, r) for j, r in done if r.get("joint_type") == t]
                x[f"per_joint_{t}"] = SUM1.rate(sum(1 for j, r in d_ if outcome(r) == "success"), len(d_))
            x["outcomes"] = dict(Counter(outcome(r) for j, r in done))
            mains = [(j, r) for j, r in done if j.get("main")]
            x["main_joint"] = SUM1.rate(sum(1 for j, r in mains if outcome(r) == "success"), len(mains))
            assets = defaultdict(list)
            for j, r in done:
                assets[j["source_id"]].append(outcome(r) == "success")
            x["any_joint_per_asset"] = SUM1.rate(sum(1 for v in assets.values() if any(v)), len(assets))
            ok_inputs = {sid for sid, v in assets.items() if any(v)}
            for sub, cond in (("all", lambda i: True), ("subset200", lambda i: inputs.get(i, {}).get("subset200"))):
                if m in SUM1.SUBSET_METHODS and sub == "all":
                    continue
                base = {
                    i
                    for i in inputs
                    if cond(i) and i not in nt.get(m, set()) and (tag == "with_tuning" or (m, i) not in tuning)
                }
                x[f"per_input_{sub}"] = SUM1.rate(len(ok_inputs & base), len(base))
            secs = [r.get("seconds") for j, r in done if r.get("seconds")]
            x["seconds_mean"] = round(st.mean(secs), 1) if secs else None
            e[tag] = x
        out["methods"][m] = e
    if args.photo_labels:
        out["reference_part"] = reference(args, cr, recs, jobs, s1, s1jobs, tuning)
    json.dump(out, open(args.out + ".json", "w"), indent=1)
    open(args.out + ".md", "w", encoding="utf-8").write(md(out, args.title))
    print(open(args.out + ".md", encoding="utf-8").read())


def reference(args, cr, recs, jobs, s1, s1jobs, tuning):
    words = SUM1.words_fn()
    opt = cr["reference_part"]["part_option_words"]
    inputs = {x["input_id"]: x for x in json.load(open(args.inputs))["inputs"]}
    nt = json.load(open(args.not_tested))
    lab = {x["input_id"]: x for x in (json.loads(l) for l in open(args.photo_labels, encoding="utf-8") if l.strip())}
    jid = defaultdict(dict)
    if args.joint_ids:
        for l in open(args.joint_ids, encoding="utf-8"):
            if l.strip():
                x = json.loads(l)
                jid[x["method"]][x["input_id"]] = x.get("joint_ids") or []
    cat = {str(e["candidate_id"]): e for e in json.load(open(args.catalog))["entries"]} if args.catalog else {}
    tested = {(j["method"], j["source_id"], j["joint"]) for j in jobs}
    need = {i: x for i, x in lab.items() if x.get("target_ok") and x.get("part") in OPEN_CLOSE}
    res = {}
    for m in args.methods:
        ids = [
            i
            for i in need
            if (inputs.get(i, {}).get("subset200") if m in SUM1.SUBSET_METHODS else True)
            and i not in set(nt.get(m, []))
        ]
        for tag, keep in (("with_tuning", lambda i: True), ("without_tuning", lambda i: (m, i) not in tuning)):
            sel = [i for i in ids if keep(i)]
            k = 0
            why = Counter()
            left_out = Counter()
            for i in sel:
                r1 = s1.get((m, i))
                if r1 is None:
                    why["no_articulated_asset"] += 1
                    continue
                if m == "affordcraft":
                    refs = SUM1.ours_ref_joints(
                        cat.get(str(s1jobs.get((m, i), {}).get("candidate_id")), {}), opt.get(need[i]["part"]), words
                    )
                else:
                    refs = jid.get(m, {}).get(i)
                    if refs is None:
                        left_out["joint_id_not_labelled"] += 1
                        continue
                if not refs:
                    why["part_missing"] += 1
                    continue
                s1j = {j["joint"]: j for j in r1.get("joints", [])}
                if not any(SUM1.joint_moves(s1j[n]) for n in refs if n in s1j):
                    why["part_does_not_move_in_stage1"] += 1
                    continue
                tr = [n for n in refs if (m, i, n) in tested]
                if not tr:
                    why["stroke_below_20deg_5cm_or_beyond_cap"] += 1
                    continue
                done_ = [n for n in tr if (m, i, n) in recs and outcome(recs[(m, i, n)]) not in NOT_COUNTED]
                if not done_ and any((m, i, n) in recs and outcome(recs[(m, i, n)]) == "not_tested_stroke" for n in tr):
                    why["stroke_below_20deg_5cm_in_stage2"] += 1
                    continue
                if not done_:
                    left_out["not_run_or_infrastructure"] += 1
                    continue
                if any(outcome(recs[(m, i, n)]) == "success" for n in done_):
                    k += 1
                else:
                    why["stage2_failed"] += 1
            res.setdefault(m, {})[tag] = dict(
                rate=SUM1.rate(k, len(sel) - sum(left_out.values())), why_not=dict(why), left_out=dict(left_out)
            )
    return res


def md(out, title):
    f = lambda x: f"{x['k']}/{x['n']} ({x['pct']}%, {x['ci'][0]}-{x['ci'][1]})" if x and x["n"] else "-"
    L = [
        f"# {title}",
        "",
        f"Criteria file sha256 `{out['criteria_sha256'][:12]}...`. The gripper centre is attached to the handle by a ball joint, no grasp; free-standing assets are held at their start pose. Intervals: Wilson 95%. "
        "A revolute part is opened to 90 deg or until the hand has travelled 0.40 m, the same hand travel as for a drawer. The joints tested are chosen at job selection from the rest position of stage 1 (opening stroke at least 20 deg / 5 cm); stage 2 does not check it again.",
        "",
    ]
    if "reference_part" in out:
        L += [
            "## Main metric: reference part (door, drawer, lid, screen, sash)",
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
            "The main metric (the labelled part opens and closes) needs the photograph labels and the joint ids of the external assets; this table has the secondary metrics only.",
            "",
        ]
    for tag, name in (("with_tuning", "With tuning assets"), ("without_tuning", "Without tuning assets")):
        L += [
            f"## {name}",
            "",
            "| Method | Joints tested | Per joint | Revolute | Prismatic | Main joint (per asset) | At least one joint (per asset) | Outcomes | Seconds per joint |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for m, e in out["methods"].items():
            x = e[tag]
            L.append(
                f"| {e['name']} | {x['done']} (not run {x['not_run']}, infrastructure {x['infrastructure']}, stroke too small, not tested {x['not_tested_stroke']}) | {f(x['per_joint'])} | {f(x['per_joint_revolute'])} | {f(x['per_joint_prismatic'])} | "
                f"{f(x['main_joint'])} | {f(x['any_joint_per_asset'])} | "
                + ", ".join(f"{k} {c}" for k, c in sorted(x["outcomes"].items(), key=lambda kv: -kv[1]))
                + f" | {x['seconds_mean']} |"
            )
        L.append("")
    L += [
        "## Per input: at least one joint opens and closes (secondary)",
        "",
        "| Method | All inputs, with tuning assets | All inputs, without | 200 subset, with tuning assets | 200 subset, without |",
        "|---|---|---|---|---|",
    ]
    for m, e in out["methods"].items():
        L.append(
            f"| {e['name']} | {f(e['with_tuning'].get('per_input_all'))} | {f(e['without_tuning'].get('per_input_all'))} | "
            f"{f(e['with_tuning'].get('per_input_subset200'))} | {f(e['without_tuning'].get('per_input_subset200'))} |"
        )
    L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
