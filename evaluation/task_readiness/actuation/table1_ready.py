#!/usr/bin/env python3
"""Actuation-test records per delivery of the 200-input annotation set, for the Ready column of the task-readiness table:
for each delivery of the annotation set (its method label and input), the stage-1 and stage-2 records of the delivered
USD, and per joint whether it moves in stage 1 and its stage-2 outcome. Never reads the asset labels of the annotation.
The judging is done by the summarizers' own functions (summarize_stage1.joint_moves / ours_ref_joints,
actuation_common.outcome; criteria.json, its sha256 checked).

Record sources:
  main test: the deliveries of the main run and of the external methods (--stage1-runs / --stage1-jobs, --stage2-runs /
    --stage2-jobs; stage-2 directories are read in order, a later record replacing an earlier one), with the tuning sets
    (--stage1-tuning-runs, --stage2-tuning-runs; methods in --tuning-ignore-methods are not left out);
  Table 1 run (method label --table1-method): a delivery whose USD sha256 equals that of the main test's job reuses the
    main test's records; every other one with joints must have its records in --table1-stage1-runs / --table1-stage1-jobs
    and --table1-stage2-runs / --table1-stage2-jobs;
  added test: external deliveries without a job in the main test (--added-stage1-* and --added-stage2-*).
Stage-2 outcomes are actuation_common.outcome; 'not_tested_stroke' is not counted, like 'infrastructure'.
Our deliveries also get the reference joints (PartNet labels of the delivered catalog entry) for the part of the
photograph label (--photo-labels). The GIF joints of the delivered USD come from the render indexes (--render-indexes,
the first index listing a USD wins), for the range judgment of the annotation.
With --joint-ids (the annotators' joint ids per method label and input) it also runs the summarizers' reference-part
metrics on the same records (summarize_stage1.reference_metric, summarize_stage2.reference; method labels mapped to the
method names of the actuation test); their numbers go only to the summary file.
Writes <out>/table1_actuation.jsonl (one line per delivery) and <out>/table1_actuation_summary.json; prints checks only.
"""
import argparse, hashlib, json, os, sys, tempfile
from argparse import Namespace
from collections import Counter

sys.dont_write_bytecode = True  # importing the summarizers must not write into their directory
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_stage1 as SUM1  # noqa: E402
import summarize_stage2 as SUM2  # noqa: E402
from actuation_common import outcome as stage2_outcome, CRITERIA_SHA256  # noqa: E402

TESTED_SRC = ("table1_run", "main_test_same_usd", "main_test", "added_test")  # sources with actuation-test records

# method labels of the annotation set -> method names of the actuation test (the Table 1 run's label is added in main)
METHODS = {
    "affordcraft": "affordcraft",
    "physx-anything": "physx_anything",
    "physx-omni": "physx_omni",
    "pact": "pact",
    "articulate-anything": "articulate_anything",
    "gpt6-astra-agent": "gpt6_agent",
}
NO_JOINTS = ("partcrafter", "trellis2")


def norm(u):
    u = u or ""
    return u[:-4] if u.endswith(".zst") else u


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", required=True, help="annotation set: subset200_ids.txt, deliveries.jsonl, inputs.json")
    ap.add_argument(
        "--per-case", required=True, help="per-input records of the Table 1 run: input_id, usd_sha256, selected_asset"
    )
    ap.add_argument(
        "--photo-labels",
        required=True,
        help="adjudicated photograph labels: {input_id, target_ok, part, part_text, motion} per line",
    )
    ap.add_argument(
        "--joint-ids",
        default="",
        help="asset-page answers: {method, input_id, joint_ids} per line (method labels of the annotation set)",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--criteria", default=os.path.join(HERE, "criteria.json"))
    ap.add_argument(
        "--catalog",
        default=os.environ.get("AFFORDCRAFT_CATALOG"),
        help="library catalog.json (default: $AFFORDCRAFT_CATALOG)",
    )
    ap.add_argument("--stage1-runs", nargs="+", required=True)
    ap.add_argument("--stage1-jobs", required=True)
    ap.add_argument("--stage1-tuning-runs", nargs="*", default=[])
    ap.add_argument("--stage2-runs", nargs="+", required=True, help="later directories win")
    ap.add_argument("--stage2-jobs", required=True)
    ap.add_argument("--stage2-tuning-runs", nargs="*", default=[])
    ap.add_argument(
        "--tuning-ignore-methods", nargs="*", default=[], help="methods whose tuning-set records are not left out"
    )
    ap.add_argument(
        "--not-tested",
        required=True,
        help="{method: [source_id, ...]} of accepted articulated assets whose USD was not available",
    )
    ap.add_argument("--table1-method", required=True, help="method label of the Table 1 run in deliveries.jsonl")
    ap.add_argument(
        "--table1-condition", default=None, help="condition of the Table 1 run in its stage-1 jobs (checked when given)"
    )
    ap.add_argument("--table1-stage1-runs", nargs="*", default=[])
    ap.add_argument("--table1-stage1-jobs", nargs="*", default=[])
    ap.add_argument("--table1-stage2-runs", nargs="*", default=[])
    ap.add_argument("--table1-stage2-jobs", default=None)
    ap.add_argument("--added-stage1-runs", nargs="*", default=[])
    ap.add_argument("--added-stage1-jobs", default=None)
    ap.add_argument("--added-stage2-runs", nargs="*", default=[])
    ap.add_argument("--added-stage2-jobs", default=None)
    ap.add_argument("--render-indexes", nargs="*", default=[], help="render_index_w*.jsonl files of the GIF renderer")
    a = ap.parse_args()
    T1M = a.table1_method
    TEST_METHOD = dict(METHODS, **{T1M: "affordcraft"})
    os.makedirs(a.out, exist_ok=True)
    crf = a.criteria
    cr = json.load(open(crf, encoding="utf-8"))
    assert sha_file(crf) == CRITERIA_SHA256, "criteria file is not the published criteria.json"
    SUM1.set_criteria(cr)
    ignore = set(a.tuning_ignore_methods)
    st1 = SUM1.load(a.stage1_runs)
    st1_jobs = {(j["method"], j["source_id"]): j for j in jl(a.stage1_jobs)}
    st1_tuning = {k for k in SUM1.load(a.stage1_tuning_runs) if k[0] not in ignore}
    st2 = SUM2.load(a.stage2_runs)  # a later record replaces an earlier one
    st2_jobs = jl(a.stage2_jobs)
    st2_tuning = {k for k in SUM2.load(a.stage2_tuning_runs, by_joint=False) if k[0] not in ignore}
    nt = {m: set(v) for m, v in json.load(open(a.not_tested)).items() if isinstance(v, list)}
    t1m_st1 = SUM1.load(a.table1_stage1_runs)
    t1m_st1_jobs = {(j["method"], j["source_id"]): j for f in a.table1_stage1_jobs for j in jl(f)}
    t1m_st2 = SUM2.load(a.table1_stage2_runs)
    t1m_st2_jobs = jl(a.table1_stage2_jobs) if a.table1_stage2_jobs else []
    add_st1 = SUM1.load(a.added_stage1_runs)
    add_st1_jobs = {(j["method"], j["source_id"]): j for j in (jl(a.added_stage1_jobs) if a.added_stage1_jobs else [])}
    add_st2 = SUM2.load(a.added_stage2_runs)
    add_st2_jobs = jl(a.added_stage2_jobs) if a.added_stage2_jobs else []
    pc = {r["input_id"]: r for r in jl(a.per_case)}
    photo = {x["input_id"]: x for x in jl(a.photo_labels)}
    cat = {str(e["candidate_id"]): e for e in json.load(open(a.catalog))["entries"]}
    words = SUM1.words_fn()
    opt = cr["reference_part"]["part_option_words"]
    gif = {}
    for f in a.render_indexes:
        for g in jl(f):
            if g.get("status") == "ok" and g.get("gif") and os.path.exists(g["gif"]):
                gif.setdefault(norm(g["usd"]), g)
    sub = {l.strip() for l in open(os.path.join(a.master, "subset200_ids.txt")) if l.strip()}
    dl = [
        d
        for d in jl(os.path.join(a.master, "deliveries.jsonl"))
        if d["input_id"] in sub
        and (d["method"] in TEST_METHOD or d["method"] in NO_JOINTS)
        and not d.get("provisional")
    ]
    rows, used_new = [], set()
    ck = Counter()
    probs = []
    for d in dl:
        m, i = d["method"], d["input_id"]
        tm = TEST_METHOD.get(m)
        row = {
            "method": m,
            "input_id": i,
            "render_key": d["render_key"],
            "usd": d["usd"],
            "candidate_id": d.get("candidate_id"),
        }
        if tm is None:
            row["record_source"] = "method_without_joints"
            rows.append(row)
            ck[(m, row["record_source"])] += 1
            continue
        recs1, recs2, jobs2, tun1, tun2 = st1, st2, st2_jobs, st1_tuning, st2_tuning
        if m == T1M:
            p = pc.get(i) or {}
            sha = p.get("usd_sha256")
            arts = bool((p.get("selected_asset") or {}).get("expected_joint_axes_world"))
            row.update(usd_sha256=sha, articulated=arts)
            jn, jo = t1m_st1_jobs.get(("affordcraft", i)), st1_jobs.get(("affordcraft", i))
            new_ok, old_ok = jn is not None and jn.get("sha256") == sha, jo is not None and jo.get("sha256") == sha
            if new_ok and old_ok:
                src = "both"
            elif new_ok:
                src, job = "table1_run", jn
                recs1, recs2, jobs2, tun1, tun2 = t1m_st1, t1m_st2, t1m_st2_jobs, set(), set()
                used_new.add(("affordcraft", i))
            elif old_ok:
                src, job = "main_test_same_usd", jo
            elif jn is not None:
                src = "sha_mismatch"
            else:
                src = "rigid" if not arts else "missing"
        else:
            jo = st1_jobs.get((tm, i))
            jt = add_st1_jobs.get((tm, i))
            if jo is not None and jt is not None:
                probs.append({"method": m, "input_id": i, "problem": "in both the main test and the added test"})
            if jo is None and jt is not None:
                src, job = "added_test", jt
                row["usd_match"] = norm(jt.get("usd")) == norm(d["usd"])
                recs1, recs2, jobs2, tun1, tun2 = add_st1, add_st2, add_st2_jobs, set(), set()
            elif jo is None:
                src = "not_tested" if i in nt.get(tm, set()) else "no_job"
            else:
                src, job = "main_test", jo
                row["usd_match"] = norm(jo.get("usd")) == norm(d["usd"])
        row["record_source"] = src
        ck[(m, src)] += 1
        if src in ("both", "sha_mismatch", "missing") or row.get("usd_match") is False:
            probs.append({k: row.get(k) for k in ("method", "input_id", "record_source", "usd_match")})
        if src in TESTED_SRC:
            r1 = recs1.get((tm, i))
            row.update(
                job_sha256=job.get("sha256"),
                job_candidate_id=str(job.get("candidate_id")),
                stage1_status=r1 and r1.get("status"),
                stage1_record=r1 is not None,
                stage1_infrastructure=bool(r1 and r1.get("status") in ("infrastructure_error", "process_crash")),
                tuning_stage1=(tm, i) in tun1,
                tuning_stage2=(tm, i) in tun2,
            )
            row["joints"] = {
                j["joint"]: {"type": j.get("type"), "status": j.get("status"), "moves": SUM1.joint_moves(j)}
                for j in (r1 or {}).get("joints", [])
            }
            tested = sorted({j["joint"] for j in jobs2 if (j["method"], j["source_id"]) == (tm, i)})
            row["stage2_tested"] = tested
            row["stage2"] = {n: stage2_outcome(recs2[(tm, i, n)]) for n in tested if (tm, i, n) in recs2}
            if (
                src == "table1_run"
                and a.table1_condition is not None
                and r1
                and r1.get("condition") != a.table1_condition
            ):
                probs.append({"method": m, "input_id": i, "problem": "condition", "condition": r1.get("condition")})
        if tm == "affordcraft":
            x = photo.get(i)
            if x and x.get("target_ok") and x.get("part") not in (None, "none"):
                w = opt.get(x["part"]) or words(x.get("part_text") or "")
                row["ours_ref_joints"] = SUM1.ours_ref_joints(cat.get(str(d.get("candidate_id")), {}), w, words)
                row["photo_part"] = x["part"]
            if src in TESTED_SRC and row["job_candidate_id"] != str(d.get("candidate_id")):
                probs.append({"method": m, "input_id": i, "problem": "candidate_differs_from_job"})
        # a reused Table 1 delivery has the main run's bytes under another path: its GIF is the one rendered from the job's USD
        g = gif.get(norm(d["usd"])) or (gif.get(norm(job.get("usd"))) if src in TESTED_SRC else None)
        row["gif"] = g and g["gif"]
        row["gif_joints"] = g and g.get("joints")
        rows.append(row)
    with open(os.path.join(a.out, "table1_actuation.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    t1m_rows = [r for r in rows if r["method"] == T1M]
    ad_rows = [r for r in rows if r.get("record_source") == "added_test"]
    summ = {
        "record_dirs": {
            "stage1": a.stage1_runs,
            "stage2": a.stage2_runs,
            "table1_stage1": a.table1_stage1_runs,
            "table1_stage2": a.table1_stage2_runs,
            "added_stage1": a.added_stage1_runs,
            "added_stage2": a.added_stage2_runs,
        },
        "stage2_rule": "actuation_common.outcome; not counted: infrastructure, not_tested_stroke",
        "added_test": {
            "stage1_jobs": len(add_st1_jobs),
            "stage1_records": len(add_st1),
            "stage1_records_used": len(ad_rows),
            "usd_match": sum(1 for r in ad_rows if r.get("usd_match")),
            "stage2_jobs": len(add_st2_jobs),
            "stage2_records": len(add_st2),
            "stage2_outcomes": dict(Counter(stage2_outcome(r) for r in add_st2.values())),
            "stage2_records_used": sum(len(r.get("stage2", {})) for r in ad_rows),
        },
        "criteria_sha256": sha_file(crf),
        "deliveries": len(rows),
        "sources": {"%s %s" % k: v for k, v in sorted(ck.items())},
        "problems": probs,
        "table1_run": {
            "stage1_records": len(t1m_st1),
            "stage1_by_status": dict(Counter(r.get("status") for r in t1m_st1.values())),
            "stage1_jobs": len(t1m_st1_jobs),
            "stage1_records_used": len(used_new),
            "stage1_records_unused": sorted(s for (_, s) in set(t1m_st1) - used_new),
            "stage2_jobs": len(t1m_st2_jobs),
            "stage2_records": len(t1m_st2),
            "stage2_outcomes": dict(Counter(stage2_outcome(r) for r in t1m_st2.values())),
            "stage2_records_used": sum(
                len(r.get("stage2", {})) for r in t1m_rows if r.get("record_source") == "table1_run"
            ),
        },
        "table1_deliveries": {
            "deliveries": len(t1m_rows),
            "articulated": sum(1 for r in t1m_rows if r.get("articulated")),
            "by_source": dict(Counter(r["record_source"] for r in t1m_rows)),
        },
        "ours_reference_joints": {
            m: dict(
                Counter(
                    "needs part, %s" % ("no PartNet joint" if not r["ours_ref_joints"] else "has joint")
                    for r in rows
                    if r["method"] == m and "ours_ref_joints" in r
                )
            )
            for m in ("affordcraft", T1M)
        },
        "gif_for_ours_reference_joints": {
            m: dict(
                Counter(
                    (
                        "in GIF"
                        if set(r["ours_ref_joints"]) & set(r.get("gif_joints") or [])
                        else "not in GIF" if r.get("gif") else "no GIF"
                    )
                    for r in rows
                    if r["method"] == m and r.get("ours_ref_joints")
                )
            )
            for m in ("affordcraft", T1M)
        },
        "gif_per_method": {
            m: dict(
                Counter(
                    "GIF" if r.get("gif") else "no GIF" for r in rows if r["method"] == m and r.get("stage1_record")
                )
            )
            for m in sorted({r["method"] for r in rows})
        },
    }
    if a.joint_ids:  # the summarizers' reference-part metrics on the same records
        label_of = {v: k for k, v in TEST_METHOD.items() if k != T1M}
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
            for x in jl(a.joint_ids):
                if x["method"] in TEST_METHOD and x["method"] != T1M:
                    tf.write(json.dumps(dict(x, method=TEST_METHOD[x["method"]])) + "\n")
            jid_test = tf.name
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
            for x in jl(a.joint_ids):
                if x["method"] == T1M:
                    tf.write(json.dumps(dict(x, method="affordcraft")) + "\n")
            jid_t1m = tf.name
        inputs = {x["input_id"]: x for x in json.load(open(os.path.join(a.master, "inputs.json")))["inputs"]}
        ref = {}
        all_st1, all_st1_jobs, all_st2, all_st2_jobs = (
            {**st1, **add_st1},
            {**st1_jobs, **add_st1_jobs},
            {**st2, **add_st2},
            st2_jobs + add_st2_jobs,
        )  # with the added test
        r1 = SUM1.reference_metric(
            all_st1, all_st1_jobs, inputs, nt, cr, a.photo_labels, jid_test, a.catalog, st1_tuning
        )
        ns = Namespace(
            inputs=os.path.join(a.master, "inputs.json"),
            not_tested=a.not_tested,
            photo_labels=a.photo_labels,
            joint_ids=jid_test,
            catalog=a.catalog,
            methods=list(SUM1.NAMES),
        )
        r2 = SUM2.reference(ns, cr, all_st2, all_st2_jobs, all_st1, all_st1_jobs, st2_tuning)
        for tm in SUM1.NAMES:
            ref[label_of.get(tm, tm)] = {"stage1": r1.get(tm), "stage2": r2.get(tm)}
        # the Table 1 run: records of its deliveries only (new or reused), under the method name of the actuation test
        c1, cj, c2, c2j, cp1, cp2 = {}, {}, {}, [], set(), set()
        for r in t1m_rows:
            k = ("affordcraft", r["input_id"])
            if r["record_source"] == "table1_run":
                c1[k] = t1m_st1[k]
                cj[k] = t1m_st1_jobs[k]
                c2j += [j for j in t1m_st2_jobs if (j["method"], j["source_id"]) == k]
                c2.update({kk: v for kk, v in t1m_st2.items() if kk[:2] == k})
            elif r["record_source"] == "main_test_same_usd":
                c1[k] = st1[k]
                cj[k] = st1_jobs[k]
                c2j += [j for j in st2_jobs if (j["method"], j["source_id"]) == k]
                c2.update({kk: v for kk, v in st2.items() if kk[:2] == k})
                cp1 |= {k} & st1_tuning
                cp2 |= {k} & st2_tuning
        r1n = SUM1.reference_metric(c1, cj, inputs, nt, cr, a.photo_labels, jid_t1m, a.catalog, cp1)
        ns.joint_ids = jid_t1m
        ns.methods = ["affordcraft"]
        r2n = SUM2.reference(ns, cr, c2, c2j, c1, cj, cp2)
        ref[T1M] = {"stage1": r1n.get("affordcraft"), "stage2": r2n.get("affordcraft")}
        summ["reference_metrics"] = ref
        os.remove(jid_test)
        os.remove(jid_t1m)
    json.dump(
        summ,
        open(os.path.join(a.out, "table1_actuation_summary.json"), "w", encoding="utf-8"),
        ensure_ascii=False,
        indent=1,
    )
    show = {
        k: summ[k]
        for k in (
            "deliveries",
            "sources",
            "problems",
            "stage2_rule",
            "table1_run",
            "added_test",
            "table1_deliveries",
            "ours_reference_joints",
            "gif_for_ours_reference_joints",
        )
    }
    print(json.dumps(show, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
