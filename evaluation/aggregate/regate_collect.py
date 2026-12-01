#!/usr/bin/env python3
"""Verdicts of the external methods gated with their native up axis and with infrastructure failures run again.

Reads the per-case records written by evaluation/gate/regate_upright.py and the submitted verdicts. Per method and
condition, over all inputs of the submitted verdicts (2,000; Articulate-Anything 200):
  updated      every input with its counted verdict (below; counting_rules.md)
  without      the inputs affected by infrastructure failures (--affected) left out of numerator and denominator
  submitted    the submitted verdicts
  bound        updated, with the generation runs that ended without an asset for reasons other than the method's output
               (--generation-failures) counted as passes
  articulated  the same four for the passes whose asset has a movable joint (Table 1 Artic.: the native condition where
               the method has one)
and per output tree the change from the submitted verdicts, the agreement of the trees gated with the up axis as read,
and the rebuild check of a sample of construction failures. Reads only; writes <out>/collect.json, collect_cases.jsonl
(one row per record), collect_inputs.jsonl (one row per column and input) and collect.md.

Counted verdict of an input (track upright, trees whose source is one of --sources):
  - with a record: the record's verdict. A build that exhausted its decomposition budget (construction_failed) or ran
    past the build time limit (timeout) is a failure of the method at any number of concurrent builds; a build killed by
    the memory limit and any other infrastructure failure give no verdict (open; never a pass). A record whose reason
    looks like a host problem, or that came back implausibly fast, is listed under "suspect" and the submitted verdict
    counts instead. An input whose stored export differs from the file the submission gated (--stored-export-differs)
    passes if either the submitted or the new verdict passes.
  - without a record, and a unit of the rebuild sample whose submitted failure was not a resource end: the submitted
    verdict.
A track that adds a condition (pc_merged: PartCrafter's parts merged into one rigid body) has no submitted verdict: an
input without a record has no pass.

usage: regate_collect.py --results DIR [DIR ...] --submitted SUBMITTED.jsonl --out DIR [--sources campaign genfix]
           [--rebuild-sample JSON] [--stored-export-differs JSON] [--affected JSONL] [--generation-failures JSONL]
           [--baseline]
  --results       directories holding the output trees DIR/<method>__<condition>__<track>__<source>/cases/<input>/
                  (case_result.json, up_rule.json, adapted/adapted_asset_manifest.json)
  --submitted     one JSON line per source of exports, method and input: src (campaign: the exports of the submission,
                  whose verdicts are the submitted verdicts; another label: other exports of the same inputs, e.g. native
                  manifests built again), method (pact, trellis2, partcrafter, physx-anything, physx-omni,
                  articulate-anything), sid, subset (bool), movable_joints, native and adapted
                  ({status, pass, reasons, case_reason})
  --sources       source labels whose records count for the verdicts (default: campaign and genfix, native manifests
                  built again from stored exports); records of other sources are reported per tree only
  --rebuild-sample         {"units": [{"method", "sid"}]}: construction failures of the submission gated again (adapted)
  --stored-export-differs  {"entries": [{"method", "cond", "sid"}]}
  --affected               JSON lines {"method", "sid", "conditions": [...], "track" (default upright), "kind"}
  --generation-failures    JSON lines {"method" (key or method id), "sid", "kind"}
  --baseline      every new verdict replaced by the submitted verdict: reproduces the submitted numbers
"""
import argparse, collections, glob, json, math, os, re
from pathlib import Path

KEY2MID = {
    "pact": "pact-v0.1",
    "trellis2": "trellis2-4b-v0.1",
    "partcrafter": "partcrafter-v0.1",
    "physx-anything": "physx-anything-v0.1",
    "physx-omni": "physx-omni-v0.1",
    "articulate-anything": "articulate-anything-v0.1",
    "gpt6-astra-agent": "gpt6-astra-agent-v0.1",
}
MID2KEY = {v: k for k, v in KEY2MID.items()}
YUP = ("pact", "trellis2", "partcrafter")
# the conditions with a value in Table 1 (the others have no density or mass in the export, or no native export)
CONDS = {
    "pact": ("native", "adapted"),
    "trellis2": ("adapted",),
    "partcrafter": ("adapted",),
    "physx-anything": ("native", "adapted"),
    "physx-omni": ("adapted",),
    "articulate-anything": ("adapted",),
}
ADDED = {"pc_merged": "one_rigid_body"}  # tracks that add a condition of their own
SUBMITTED_SOURCE = "campaign"
# submitted adapted failures that are resource ends, not geometric verdicts: a rebuild-sample unit of this kind counts
# with its new verdict like any other record
SUBMITTED_RESOURCE_END = (
    "decomposition_cascade_budget_exhausted",
    "materialize_exit_-9",
    "materialize_process_",
    "timeout_",
    "TimeoutExpired",
)
TIME_LIMIT = re.compile(r"timeout_1500s|TimeoutExpired|materialize_process_timeout")
MEMORY_KILL = re.compile(r"materialize_process_-9|materialize_exit_-9")
GEOMETRIC = (
    "decomposition_closes_source_accessible_space",
    "collision_decomposition_invalid",
    "invalid_collision_volume",
)
# a new verdict that may be a host problem rather than the method's (a missing OBJ comes back as
# native_export_not_loadable in 0 s); it counts only after a look: until then the submitted verdict stands in
SUSPECT = (
    "native_export_not_loadable",
    "method_exported_no_asset",
    "FileNotFoundError",
    "No such file",
    "not a file",
    "Errno",
    "PermissionError",
    "MemoryError",
    "usd_post_edit_failed",
)
OPEN = ("infra", "none", "dry")


def jload(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def cls(v):
    """class of one condition: pass, fail, not_built, time_limit, capacity, blocked, infra, not_run, not_applicable, dry,
    none"""
    if v is None:
        return "none"
    st, ok = v.get("status"), v.get("pass")
    if ok is True:
        return "pass"
    if v.get("time_limit"):
        return "time_limit"
    if st == "evaluated":
        return "fail"
    return {
        "construction_failed": "not_built",
        "capacity_exhausted": "capacity",
        "blocked": "blocked",
        "infrastructure_blocked": "infra",
        "not_run": "not_run",
        "not_applicable": "not_applicable",
        "dry_run": "dry",
    }.get(st, str(st))


def submitted_v(r, cond):
    v = r[cond]
    return {
        "status": v.get("status"),
        "pass": v.get("pass"),
        "reasons": v.get("reasons"),
        "reason": v.get("case_reason"),
    }


def new_v(cr, cond):
    c = (cr or {}).get(cond) or {}
    st = c.get("status")
    if st == "infrastructure_blocked" and c.get("error") == "dry_run_not_simulated":
        st = "dry_run"
    ok = (
        c.get("physical_pass")
        if st == "evaluated"
        else (False if st in ("construction_failed", "blocked", "not_run") else None)
    )
    reasons = (
        c.get("failure_reasons") if st == "evaluated" else ([str(c.get("reason"))[:200]] if c.get("reason") else None)
    )
    return {
        "status": st,
        "pass": ok,
        "reasons": reasons,
        "gate_seconds": c.get("gate_seconds"),
        "materialize_seconds": (cr or {}).get("adapted_materialize_seconds"),
    }


def counted(cr, cond, slots):
    """the record's verdict under the counting rules: a build past its time limit is the method's failure at any number of
    builder slots; a build killed by the memory limit stays open"""
    n = new_v(cr, cond)
    if cond == "adapted" and n.get("status") == "infrastructure_blocked":
        why = str(n.get("reasons"))
        if TIME_LIMIT.search(why):
            n = dict(n, time_limit=True, slots=slots, **{"pass": False})
        elif MEMORY_KILL.search(why):
            n = dict(n, memory_kill=True, slots=slots)
    return n


def suspect(cr, s, n):
    """the reasons a new verdict needs a look before it counts (empty: none)"""
    why = []
    rs = str(n.get("reasons"))
    if n.get("status") in ("blocked", "not_run") and (
        n.get("status") != s.get("status") or any(t in rs for t in SUSPECT)
    ):
        why.append(f"{n.get('status')} (submitted {s.get('status')})")
    elif any(t in rs for t in SUSPECT):
        why.append("host-like reason")
    if n.get("status") == "evaluated" and n.get("gate_seconds") is not None and n["gate_seconds"] < 0.5:
        why.append(f"evaluated in {n['gate_seconds']:.2f} s")
    sec = (cr or {}).get("seconds") or 0
    if n.get("status") not in ("evaluated", "dry_run", "infrastructure_blocked", None) and sec < 1:
        why.append(f"case {sec:.2f} s")
    return why


def wilson(k, n, z=1.9599639845):
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 2), round(100 * (c + h), 2)]


def pct(k, n):
    return round(100 * k / n, 2) if n else None


def rate(k, n):
    return dict(passes=k, n=n, pct=pct(k, n), wilson95=wilson(k, n))


def load_records(dirs):
    """one record per case directory of every output tree <method>__<condition>__<track>__<source>"""
    recs = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*", "cases", "*", "case_result.json"))):
            p = Path(f)
            try:
                k, cond, track, src = p.parents[2].name.split("__")
            except ValueError:
                continue
            cr = jload(f)
            if not cr:
                continue
            am = jload(p.parent / "adapted" / "adapted_asset_manifest.json") or {}
            recs.append(
                dict(
                    method=k,
                    cond=cond,
                    track=track,
                    src=src,
                    sid=cr.get("source_id"),
                    cr=cr,
                    up_rule=jload(p.parent / "up_rule.json"),
                    slots=(am.get("materialize_slot") or {}).get("slots"),
                )
            )
    return recs


def side_files(a):
    sample = (jload(a.rebuild_sample) or {"units": []})["units"] if a.rebuild_sample else []
    differs = collections.defaultdict(set)
    for e in (jload(a.stored_export_differs) or {}).get("entries", []) if a.stored_export_differs else []:
        differs[(e["method"], e["cond"])].add(e["sid"])
    affected = collections.defaultdict(set)
    for e in jsonl(a.affected) if a.affected else []:
        for c in e["conditions"]:
            affected[(e["method"], c, e.get("track") or "upright")].add(e["sid"])
    gen = collections.defaultdict(set)
    for e in jsonl(a.generation_failures) if a.generation_failures else []:
        gen[MID2KEY.get(e["method"], e["method"])].add(e["sid"])
    return sample, differs, affected, gen


def collect(
    records, inv, sources=(SUBMITTED_SOURCE, "genfix"), sample=(), differs=None, affected=None, gen=None, baseline=False
):
    """records: load_records(); inv: {(src, method, sid): row of SUBMITTED.jsonl}. Returns (summary, case rows, input rows)."""
    differs, affected, gen = differs or {}, affected or {}, gen or {}
    chk = {(u["method"], u["sid"]) for u in sample}
    res = {}
    for x in records:  # a case found twice: the later record stands
        res[(x["method"], x["cond"], x["track"], x["src"], x["sid"])] = x
    C = {
        "baseline": baseline,
        "sources": list(sources),
        "cases_found": len(res),
        "up_rule_missing": sum(1 for v in res.values() if not v["up_rule"]),
        "up_rule_bad": sum(
            1 for v in res.values() if v["up_rule"] and set(v["up_rule"]) != {"rule_sha256", "method_id", "rotation"}
        ),
        "groups": {},
        "columns": {},
    }
    rows_by_group = collections.defaultdict(list)
    case_rows = []
    for (k, cond, track, src, sid), v in sorted(res.items()):
        r = inv.get((src, k, sid))
        if r is None:
            continue
        s = submitted_v(r, cond)
        n = s if baseline else counted(v["cr"], cond, v.get("slots"))
        in_sample = (k, sid) in chk and cond == "adapted" and track == "upright" and src == SUBMITTED_SOURCE
        row = dict(
            method=k,
            cond=cond,
            track=track,
            src=src,
            sid=sid,
            subset=r.get("subset"),
            sample=in_sample,
            sample_unit=in_sample and not any(t in json.dumps(s) for t in SUBMITTED_RESOURCE_END),
            submitted=s,
            regated=n,
            submitted_class=cls(s),
            regated_class=cls(n),
            changed=cls(s) != cls(n),
            up_rule=v["up_rule"],
            suspect=[] if baseline else suspect(v["cr"], s, n),
        )
        rows_by_group[(k, cond, track, src)].append(row)
        case_rows.append(row)
    for (k, cond, track, src), rows in sorted(rows_by_group.items()):
        tr = collections.Counter(f"{x['submitted_class']}->{x['regated_class']}" for x in rows)
        g = dict(
            cases=len(rows),
            transitions=dict(tr),
            changed=sum(x["changed"] for x in rows),
            gained=[x["sid"] for x in rows if x["regated_class"] == "pass" and x["submitted_class"] != "pass"][:80],
            lost=[x["sid"] for x in rows if x["submitted_class"] == "pass" and x["regated_class"] != "pass"][:80],
            regated_pass=sum(1 for x in rows if x["regated_class"] == "pass"),
            submitted_pass=sum(1 for x in rows if x["submitted_class"] == "pass"),
            open=sum(1 for x in rows if x["regated_class"] in OPEN),
            time_limit=[
                dict(sid=x["sid"], slots=x["regated"].get("slots"), reasons=x["regated"].get("reasons"))
                for x in rows
                if x["regated_class"] == "time_limit"
            ],
            suspect=[dict(sid=x["sid"], why=x["suspect"], regated=x["regated"]) for x in rows if x["suspect"]][:60],
            n_suspect=sum(1 for x in rows if x["suspect"]),
        )
        if track == "as_read":
            eq = [
                x
                for x in rows
                if x["submitted"]["status"] == x["regated"]["status"]
                and x["submitted"]["pass"] == x["regated"]["pass"]
                and (
                    x["regated"]["status"] != "evaluated"
                    or sorted(x["submitted"]["reasons"] or []) == sorted(x["regated"]["reasons"] or [])
                )
            ]
            g["as_read_equal"] = len(eq)
            g["as_read_same_pass"] = sum(
                1 for x in rows if (x["submitted_class"] == "pass") == (x["regated_class"] == "pass")
            )
            g["as_read_unequal"] = [
                dict(sid=x["sid"], submitted=x["submitted"], regated=x["regated"]) for x in rows if x not in eq
            ][:40]
        ck = [x for x in rows if x["sample"]]
        if ck:
            geo = [
                x
                for x in ck
                if any(t in str(x["submitted"].get("reasons") or x["submitted"].get("reason")) for t in GEOMETRIC)
            ]
            cu = [x for x in ck if x["sample_unit"]]
            g["rebuild_check"] = dict(
                units=len(ck),
                still_not_built=sum(1 for x in ck if x["regated_class"] == "not_built"),
                geometric=len(geo),
                geometric_still_not_built=sum(1 for x in geo if x["regated_class"] == "not_built"),
                kept_submitted=len(cu),
                kept_submitted_still_not_built=sum(1 for x in cu if x["regated_class"] == "not_built"),
                changed=[
                    dict(
                        sid=x["sid"],
                        submitted=x["submitted"].get("reasons") or x["submitted"].get("reason"),
                        regated=x["regated"],
                    )
                    for x in ck
                    if x["regated_class"] != "not_built"
                ][:30],
            )
        C["groups"][f"{k}__{cond}__{track}__{src}"] = g
    # ---- per method and condition over all inputs
    input_rows = []
    for k in sorted({kk for (src, kk, sid) in inv if src == SUBMITTED_SOURCE}):
        for cond in CONDS.get(k, ()):
            camp = {
                sid: submitted_v(r, cond) for (src, kk, sid), r in inv.items() if src == SUBMITTED_SOURCE and kk == k
            }
            N = len(camp)
            got, src_of = {}, {}
            for (kk, cc, track, src), rows in sorted(rows_by_group.items()):
                if kk == k and cc == cond and track == "upright" and src in sources:
                    for x in rows:
                        if not x["sample_unit"]:
                            got[x["sid"]] = x["regated"] if not x["suspect"] else dict(camp[x["sid"]], kept="suspect")
                            src_of[x["sid"]] = src
            for sid in differs.get((k, cond), ()):
                if sid in got and not got[sid].get("kept") and sid in camp:
                    if got[sid].get("pass") is not True and camp[sid].get("pass") is True:
                        got[sid] = dict(camp[sid], better_of="submitted", upright=got[sid])
                    else:
                        got[sid] = dict(got[sid], better_of="upright" if got[sid].get("pass") is True else "both_fail")
            for sid in camp:
                if sid not in got:
                    if (k, sid) in chk and cond == "adapted":
                        why = "rebuild_sample"
                    elif k not in YUP:
                        why = "up_axis_read_correctly"
                    else:
                        why = "no_record"
                    got[sid] = dict(camp[sid], kept=why)
            if baseline:
                got, src_of = dict(camp), {}

            def mov(sid, src=None):
                r = inv.get((src or src_of.get(sid, SUBMITTED_SOURCE), k, sid)) or inv[(SUBMITTED_SOURCE, k, sid)]
                return r.get("movable_joints") or 0

            passes = {sid for sid, v in got.items() if v.get("pass") is True}
            sub_passes = {sid for sid, v in camp.items() if v.get("pass") is True}
            col = column(k, cond, "upright", N, passes, {s for s in passes if mov(s) > 0}, affected, gen, camp)
            col["submitted"] = rate(len(sub_passes), N)
            col["articulated"]["submitted"] = rate(sum(1 for s in sub_passes if mov(s, SUBMITTED_SOURCE) > 0), N)
            col.update(
                regated=sum(1 for v in got.values() if not v.get("kept")),
                kept=dict(collections.Counter(v["kept"] for v in got.values() if v.get("kept"))),
                better_of=dict(collections.Counter(v["better_of"] for v in got.values() if v.get("better_of"))),
                open=sum(1 for v in got.values() if cls(v) in OPEN),
                time_limit=sorted(sid for sid, v in got.items() if v.get("time_limit")),
                subset=dict(
                    n=sum(1 for s in camp if inv[(SUBMITTED_SOURCE, k, s)].get("subset")),
                    updated_passes=sum(1 for s in passes if inv[(SUBMITTED_SOURCE, k, s)].get("subset")),
                    submitted_passes=sum(1 for s in sub_passes if inv[(SUBMITTED_SOURCE, k, s)].get("subset")),
                ),
            )
            C["columns"][f"{k}:{cond}"] = col
            for sid in sorted(got):
                v = got[sid]
                input_rows.append(
                    dict(
                        column=f"{k}:{cond}",
                        sid=sid,
                        passed=sid in passes,
                        cls=cls(v),
                        counted_from=(
                            "submitted" if v.get("kept") else ("better_of" if v.get("better_of") else "record")
                        ),
                        kept=v.get("kept"),
                        better_of=v.get("better_of"),
                        src=src_of.get(sid),
                        submitted_pass=sid in sub_passes,
                        submitted_status=camp[sid].get("status"),
                        movable_joints=mov(sid),
                        subset=bool(inv[(SUBMITTED_SOURCE, k, sid)].get("subset")),
                    )
                )
            for t, name in ADDED.items():  # conditions of their own: no submitted verdict, no record = no pass
                got = {}
                for (kk, cc, track, src), rows in sorted(rows_by_group.items()):
                    if kk == k and cc == cond and track == t and src in sources:
                        for x in rows:
                            if not x["suspect"]:
                                got[x["sid"]] = x["regated"]
                if not got:
                    continue
                passes = {sid for sid, v in got.items() if v.get("pass") is True and sid in camp}
                col = column(k, cond, t, N, passes, None, affected, gen, camp)
                col.update(
                    records=len(got),
                    without_record=sorted(set(camp) - set(got)),
                    classes=dict(collections.Counter(cls(v) for v in got.values())),
                    open=sum(1 for v in got.values() if cls(v) in OPEN),
                )
                C["columns"][f"{k}:{cond}:{name}"] = col
                for sid in sorted(camp):
                    v = got.get(sid)
                    input_rows.append(
                        dict(
                            column=f"{k}:{cond}:{name}",
                            sid=sid,
                            passed=sid in passes,
                            cls=cls(v),
                            counted_from="record" if v else None,
                        )
                    )
    return C, case_rows, input_rows


def column(k, cond, track, N, passes, art, affected, gen, camp):
    R = affected.get((k, cond, track), set()) & set(camp)
    G = {s for s in gen.get(k, ()) if s in camp and s not in passes}
    col = dict(method=k, method_id=KEY2MID.get(k), condition=cond, track=track, n=N, updated=rate(len(passes), N))
    col["without"] = dict(rate(len(passes - R), N - len(R)), removed=len(R)) if R else None
    col["bound"] = dict(rate(len(passes) + len(G), N), added=len(G)) if G else None
    if art is not None:
        col["articulated"] = dict(
            updated=rate(len(art), N),
            without=rate(len(art - R), N - len(R)) if R else None,
            bound=rate(len(art) + len(G), N) if G else None,
        )
    return col


def write_md(C, path):
    M = [
        "# Verdicts with the native up axis" + (" (baseline: submitted verdicts only)" if C["baseline"] else ""),
        "",
        f"Cases found {C['cases_found']}, without up_rule.json {C['up_rule_missing']}, with other keys {C['up_rule_bad']}. "
        "Per case: `collect_cases.jsonl`; per input: `collect_inputs.jsonl`.",
        "",
        "| Method | Condition | Updated | Without | Submitted | Bound | Kept submitted | Open |",
        "|---|---|---|---|---|---|---|---|",
    ]
    f = lambda r: "--" if not r else f"{r['pct']:.2f} ({r['passes']}/{r['n']})"  # noqa: E731
    for key, c in C["columns"].items():
        name = c["condition"] + ("" if c["track"] == "upright" else f", {ADDED[c['track']].replace('_', ' ')}")
        M.append(
            f"| {c['method']} | {name} | {f(c['updated'])} | {f(c['without'])} | {f(c.get('submitted'))} | {f(c['bound'])} "
            f"| {sum((c.get('kept') or {}).values())} | {c.get('open', 0)} |"
        )
        if c.get("articulated"):
            a = c["articulated"]
            M.append(
                f"| {c['method']} | {name}, articulated | {f(a['updated'])} | {f(a['without'])} | {f(a.get('submitted'))} "
                f"| {f(a['bound'])} | | |"
            )
    M += [
        "",
        "| Tree | Cases | Submitted pass | New pass | Changed | Open | Suspect | Transitions |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, g in C["groups"].items():
        M.append(
            f"| {name} | {g['cases']} | {g['submitted_pass']} | {g['regated_pass']} | {g['changed']} | {g['open']} "
            f"| {g['n_suspect']} | {', '.join(f'{k} {v}' for k, v in sorted(g['transitions'].items()))} |"
        )
    for name, g in C["groups"].items():
        for x in g["suspect"]:
            M.append(
                f"- suspect {name} `{x['sid']}`: {'; '.join(x['why'])}; {x['regated'].get('status')} {str(x['regated'].get('reasons'))[:160]}"
            )
        if "as_read_equal" in g:
            M.append(
                f"- {name}: same verdict as submitted {g['as_read_equal']}/{g['cases']}, "
                f"same pass or failure {g['as_read_same_pass']}/{g['cases']}"
            )
        if "rebuild_check" in g:
            rc = g["rebuild_check"]
            M.append(
                f"- {name}: rebuild sample {rc['units']} units, still not built {rc['still_not_built']}; "
                f"submitted failure not a resource end {rc['kept_submitted']}, still not built {rc['kept_submitted_still_not_built']}"
            )
    Path(path).write_text("\n".join(M) + "\n", encoding="utf-8")


def main():
    A = argparse.ArgumentParser()
    A.add_argument("--results", nargs="+", required=True)
    A.add_argument("--submitted", required=True)
    A.add_argument("--out", required=True)
    A.add_argument("--sources", nargs="+", default=[SUBMITTED_SOURCE, "genfix"])
    A.add_argument("--rebuild-sample")
    A.add_argument("--stored-export-differs")
    A.add_argument("--affected")
    A.add_argument("--generation-failures")
    A.add_argument("--baseline", action="store_true")
    a = A.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    inv = {(r["src"], r["method"], r["sid"]): r for r in jsonl(a.submitted)}
    sample, differs, affected, gen = side_files(a)
    C, case_rows, input_rows = collect(
        load_records(a.results), inv, tuple(a.sources), sample, differs, affected, gen, a.baseline
    )
    C["results"] = a.results
    with open(out / "collect.json", "w") as f:
        json.dump(C, f, indent=1, default=str)
    with open(out / "collect_cases.jsonl", "w") as f:
        for x in case_rows:
            f.write(json.dumps(x, default=str) + "\n")
    with open(out / "collect_inputs.jsonl", "w") as f:
        for x in input_rows:
            f.write(json.dumps(x) + "\n")
    write_md(C, out / "collect.md")
    print(out / "collect.md")


if __name__ == "__main__":
    main()
