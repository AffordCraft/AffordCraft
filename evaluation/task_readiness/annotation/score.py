#!/usr/bin/env python3
"""Scoring of the human annotation of task readiness: annotator agreement, task correctness per reading, Table 1 Corr. and
Ready, the columns of the task-readiness table, re-asked (anchor) items, pairwise preference and source guess. Standard
library only. Input formats: README.md in this folder; the annotation protocol: protocol.md.

  score.py agreement --merged <stage>_merged.json --out DIR
      -> <stage>_agreement.json: agreement of the two annotators of each item before adjudication, per question: Cohen's
         kappa for two annotators; with three annotators (two per item) Fleiss' kappa pooled over all items and Cohen's
         kappa per pair of annotators. "all" counts every answer, "manual" leaves out the pairs in which either answer was
         filled in automatically (na: the question did not apply; skip: skipped after an earlier answer). Also derived
         agreements, status counts and the re-asked items.
  score.py report --master DIR --photo photo_merged.json --asset asset_merged.json [--range range_merged.json]
      [--pair pair_merged.json] [--guess guess_merged.json] [--default-reading JSON] [--labels final|<annotator>]
      [--actuation ACTUATION.jsonl] [--table1-method ID] --out DIR
      -> report.json, report.md: task correctness per method, scope and reading; Table 1 Ready (photo reading, 200-input
         subset); paired comparisons by input (exact McNemar test, Newcombe interval); re-asked items; pairwise
         preference; source guess
  score.py ready --master DIR --photo ... --asset ... --range ... --actuation ACTUATION.jsonl [--no-gif JSONL]
      [--no-gif-as-insufficient] [--table1-method ID] [--methods ID ...] --out ready.json
      -> per method on the 200-input subset, photo reading: Corr. over all inputs, over the inputs whose photograph needs a
         movable part and over the delivered assets; Part and Joint; Range; Ready, with range checks that are still open
         given as bounds; ready shares; paired comparisons with the other methods
  score.py per-input (same options as ready) --out per_input.jsonl
      -> one line per method and input of the 200-input subset: accepted, task-correct, task-ready (null where the
         actuation test leaves the input out), with the method ids of the Table 1 generator

Readings (which part an input needs):
  photo        the merged photograph label (target visible and of the category; the part the robot must move; its motion)
  default      a category default reading (one entry per category, written before any label existed, never shown to the
               annotators); a second criterion only
  instruction  the part a part-specified instruction names (deliveries that carry an instruction part only)
Task-correct under a reading: asset category = yes and, when the reading needs a part, the annotators identified a coloured
part for it whose joint type is one of the reading's motions (a photograph whose motion is "unsure" accepts either type).
Strict adds: the identified part moves plausibly (axis, direction), its measured range suffices (range stage) and the
structure is the same or similar.
Ready (Table 1, photo reading): task-correct and, when the photograph needs a part, a sufficient measured range, a joint of
the part that moves in the first stage of the actuation test and, for doors, drawers, lids, screens and sashes, a joint of
the part that the arm opens and closes in its second stage.
"""
import argparse, itertools, json, math, os, sys
from argparse import Namespace
from collections import Counter, defaultdict
from hashlib import sha256

NONE_VALUES = ("na", "skip")
# PAct, TRELLIS.2 and PartCrafter export Y-up. Their deliveries count only from the gate runs with the native up axis
# (evaluation/gate/regate_upright.py), whose records carry the sha256 of the up-axis rule: the rule file of the evaluated
# runs, or evaluation/gate/upaxis_rule.json of this repository (the same rule).
UP_RULE_SHA = {"90d7f91d575957b43ec722343dbf4f00478b5b3ff29027160f5ccefe051c0ef2"}
_RULE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "gate", "upaxis_rule.json"
)
if os.path.isfile(_RULE):
    UP_RULE_SHA.add(sha256(open(_RULE, "rb").read()).hexdigest())
Y_UP = ("pact", "trellis2", "partcrafter")
# method ids of the label data (deliveries "method"): AffordCraft's run of the submission, and the full method and the
# variant without the selector of the module study (Table 2). AffordCraft's run of Table 1: --table1-method.
SUBMITTED_RUN = "affordcraft"
MODULE_FULL, MODULE_NO_SELECTOR = "affordcraft-abl-full", "affordcraft-abl-no-selector"
TABLE1_EXTERNAL = [
    "physx-anything",
    "physx-omni",
    "pact",
    "partcrafter",
    "trellis2",
    "articulate-anything",
    "gpt6-astra-agent",
]


def load_deliveries(master):
    dl = [json.loads(l) for l in open(os.path.join(master, "deliveries.jsonl"), encoding="utf-8") if l.strip()]
    return [
        d
        for d in dl
        if not d.get("provisional") and (d["method"] not in Y_UP or d.get("up_rule_sha256") in UP_RULE_SHA)
    ]


def jl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


# ---------------------------------------------------------------- statistics
def kappa(pairs):
    """Cohen's kappa for a list of (a, b) labels."""
    n = len(pairs)
    if n == 0:
        return {"n": 0, "agree": None, "kappa": None}
    po = sum(1 for a, b in pairs if a == b) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    k = 1.0 if pe >= 1 and po >= 1 else ((po - pe) / (1 - pe) if pe < 1 else 0.0)
    return {"n": n, "agree": round(po, 4), "kappa": round(k, 4)}


def fleiss2(pairs):
    """Fleiss' kappa for items labelled by two people each, who may differ between items."""
    n = len(pairs)
    if n == 0:
        return {"n": 0, "agree": None, "kappa": None, "kind": "fleiss"}
    po = sum(1 for a, b in pairs if a == b) / n
    c = Counter(v for pr in pairs for v in pr)
    pe = sum((x / (2.0 * n)) ** 2 for x in c.values())
    k = 1.0 if pe >= 1 and po >= 1 else ((po - pe) / (1 - pe) if pe < 1 else 0.0)
    return {"n": n, "agree": round(po, 4), "kappa": round(k, 4), "kind": "fleiss"}


def binom_two_sided(k, n):
    """Exact two-sided binomial test against p = 0.5 (exact McNemar test on the discordant pairs; sign test)."""
    if n == 0:
        return None
    pk = [math.comb(n, i) / 2**n for i in range(n + 1)]
    return round(min(1.0, sum(p for p in pk if p <= pk[k] * (1 + 1e-9))), 6)


def mcnemar_exact(k1, k2):
    """Exact two-sided McNemar test from the two discordant counts, not rounded."""
    return (
        min(1.0, 2 * sum(math.comb(k1 + k2, j) for j in range(min(k1, k2) + 1)) / 2 ** (k1 + k2)) if k1 + k2 else None
    )


Z95 = 1.959963984540054


def wilson(k, n, z=Z95):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    e = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - e), 4), round(min(1.0, c + e), 4)]


def newcombe_paired(a, b, c, d, z=Z95):
    """95% interval for p1 - p2 from paired binary outcomes (Newcombe 1998, method 10, continuity-corrected phi).
    a = both 1, b = first only, c = second only, d = both 0."""
    n = a + b + c + d
    if n == 0:
        return None
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n, z)
    l2, u2 = wilson(a + c, n, z)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    num = a * d - b * c
    if num > 0:
        num = max(num - n / 2, 0)
    phi = num / math.sqrt(den) if den > 0 else 0.0
    dl = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    du = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    t = p1 - p2
    return [round(max(-1.0, t - dl), 4), round(min(1.0, t + du), 4)]


def pct(k, n):
    return round(100.0 * k / n, 2) if n else None


def fmt(x):
    return "-" if x is None else "%s%%" % x


def fci(ci):
    return "-" if not ci else "%.1f-%.1f%%" % (100 * ci[0], 100 * ci[1])


def norm_text(s):
    return "".join(c for c in (s or "").strip().lower() if c.isalnum())


def comparison(p):
    """One pairwise comparison: two assets on one input under one task, whichever conditions delivered them."""
    return (
        p["input_id"],
        tuple(sorted((p["a"]["render_key"], p["b"]["render_key"]))),
        (p.get("instruction_part") or {}).get("phrase"),
    )


def family(f):
    return "part" if f.startswith("part_") else "motion" if f.startswith("motion_") else f


def joint_type(v, legend):
    """the joint type of the coloured part an asset answer names ("L<i>": legend entry i), or the answer itself"""
    return legend[int(v[1:])]["type"] if isinstance(v, str) and v.startswith("L") else v


# ---------------------------------------------------------------- agreement
def agreement(st, names, items):
    """Agreement of the merged labels of one stage (the answers before adjudication). Re-asked items (key anchor_of) are
    left out of the inter-annotator agreement and compared with the same annotator's earlier answers instead."""
    anchor = lambda iid: bool((items[iid].get("key") or {}).get("anchor_of"))
    pair_of = lambda r: r.get("pair") or (names if len(names) == 2 else None)
    both = [
        r
        for iid, r in items.items()
        if not anchor(iid) and pair_of(r) and r.get(pair_of(r)[0]) and r.get(pair_of(r)[1])
    ]
    two = lambda r: (r[pair_of(r)[0]], r[pair_of(r)[1]])
    K = kappa if len(names) == 2 else fleiss2  # three annotators: Fleiss' kappa over all items, Cohen's per pair below
    agr = {"annotators": names, "items_both": len(both), "fields": {}}

    def families(rs):
        fam = defaultdict(list)
        for r in rs:
            x, y = two(r)
            for f in sorted((set(x) | set(y)) - {"part_text"}):
                fam[family(f)].append((x.get(f), y.get(f)))
        return fam

    fam = families(both)
    for f, prs in sorted(fam.items()):
        agr["fields"][f] = {
            "all": K(prs),
            "manual": K([(x, y) for x, y in prs if x not in NONE_VALUES and y not in NONE_VALUES]),
        }
    if len(names) > 2:
        agr["pooled"] = "fleiss"
        agr["pairs"] = {}
        for p_, q_ in itertools.combinations(names, 2):
            rs = [r for r in both if pair_of(r) == [p_, q_]]
            agr["pairs"]["%s|%s" % (p_, q_)] = {
                "items_both": len(rs),
                "fields": {
                    f: {
                        "all": kappa(prs),
                        "manual": kappa([(x, y) for x, y in prs if x not in NONE_VALUES and y not in NONE_VALUES]),
                    }
                    for f, prs in sorted(families(rs).items())
                },
            }
    if st == "photo":
        need = lambda x: x.get("target") == "ok" and x.get("part") not in ("none", "na", None)
        bp = [two(r) for r in both]
        agr["derived"] = {
            "determinable": K([(x.get("target") == "ok", y.get("target") == "ok") for x, y in bp]),
            "needs_movable_part": K([(need(x), need(y)) for x, y in bp]),
            "other_text_equal_when_both_other": K(
                [
                    (norm_text(x.get("part_text")), norm_text(y.get("part_text")))
                    for x, y in bp
                    if x.get("part") == "other" and y.get("part") == "other"
                ]
            ),
        }
    if st == "asset":
        found = lambda v: "found" if isinstance(v, str) and v.startswith("L") else v
        prs = fam.get("part", [])
        typed = []  # the joint type of the coloured part each annotator chose (other answers as they are)
        for r in both:
            x, y = two(r)
            lg = (r.get("key") or {}).get("legend") or []
            for f in sorted((set(x) | set(y)) - {"part_text"}):
                if family(f) == "part":
                    typed.append((joint_type(x.get(f), lg), joint_type(y.get(f), lg)))
        agr["derived"] = {
            "part_found_or_not": K(
                [(found(x), found(y)) for x, y in prs if x not in NONE_VALUES and y not in NONE_VALUES]
            ),
            "same_colour_when_both_found": K([(x, y) for x, y in prs if found(x) == "found" and found(y) == "found"]),
            "joint_type_of_chosen_part": K(typed),
            "joint_type_of_chosen_part_manual": K(
                [(x, y) for x, y in typed if x not in NONE_VALUES and y not in NONE_VALUES]
            ),
        }
    if st == "range":
        suff = lambda rs: K([(x.get("range") == "yes", y.get("range") == "yes") for x, y in map(two, rs)])
        agr["derived"] = {"sufficient_vs_rest": suff(both)}
        byp = defaultdict(list)
        for r in both:
            byp[(r.get("key") or {}).get("package_id")].append(r)
        agr["by_package"] = {
            str(p): {
                "items_both": len(rs),
                "range": K([(x.get("range"), y.get("range")) for x, y in map(two, rs)]),
                "sufficient_vs_rest": suff(rs),
            }
            for p, rs in sorted(byp.items(), key=lambda kv: str(kv[0]))
        }
    if st == "pair":  # the same agreement per comparison (key pair_source), e.g. the module study's pairs alone
        bys = defaultdict(dict)
        for iid, r in items.items():
            bys[(r.get("key") or {}).get("pair_source")][iid] = r
        agr["by_pair_source"] = {
            str(s): agreement("pair_source", names, sub) for s, sub in sorted(bys.items(), key=lambda kv: str(kv[0]))
        }
    agr["status"] = dict(Counter(r["status"] for r in items.values()))
    if any(anchor(i) for i in items):
        agr["anchors"] = anchor_fields(items, names)
    return agr


def cmd_agreement(a):
    m = json.load(open(a.merged, encoding="utf-8"))
    st = m["stage"]
    agr = agreement(st, m["annotators"], m["items"])
    os.makedirs(a.out, exist_ok=True)
    json.dump(
        agr, open(os.path.join(a.out, st + "_agreement.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1
    )
    print(
        json.dumps(
            {
                "stage": st,
                "status": agr["status"],
                "kappa_all": {f: v["all"]["kappa"] for f, v in agr["fields"].items()},
                "to_adjudicate": sum(1 for r in m["items"].values() if r["status"] == "disagree"),
            },
            ensure_ascii=False,
        )
    )


# ---------------------------------------------------------------- anchors (re-asked items)
YES = {
    "category": lambda v: v == "yes",
    "part": lambda v: isinstance(v, str) and v.startswith("L"),
    "motion": lambda v: v == "yes",
    "structure": lambda v: v in ("same", "similar"),
}
FAM_EN = {
    "category": "category (yes)",
    "part": "part (found)",
    "motion": "moves plausibly (yes)",
    "structure": "structure (same or similar)",
}


def rate_change(prs, yes=None):
    """kappa of (earlier, later) answer pairs and, when yes is given, the share of yes both times and the change in points."""
    n = len(prs)
    out = {"n": n, "kappa": kappa(prs)["kappa"]}
    if yes:
        y0, y1 = sum(1 for v, _ in prs if yes(v)), sum(1 for _, v in prs if yes(v))
        out.update(
            yes_earlier_pct=pct(y0, n),
            yes_later_pct=pct(y1, n),
            change_pp=round(100.0 * (y1 - y0) / n, 2) if n else None,
        )
    return out


def anchor_fields(items, names):
    """Per labelling round (package) and annotator: the re-asked item's answers against the same annotator's earlier answers
    on the same item, per question family (part and motion pooled over the parts checked)."""
    acc = {}
    for iid, r in sorted(items.items()):
        k = r.get("key") or {}
        if not k.get("anchor_of"):
            continue
        b = acc.setdefault(
            k.get("package_id"),
            {"anchors": 0, "earlier_missing": 0, "from": set(), "pairs": {nm: defaultdict(list) for nm in names}},
        )
        b["anchors"] += 1
        b["from"].add(k.get("anchor_from"))
        o = items.get(k["anchor_of"])
        if not o:
            b["earlier_missing"] += 1
            continue
        for nm in names:
            x0, x1 = o.get(nm), r.get(nm)
            if not (x0 and x1):
                continue
            for f in sorted((set(x0) | set(x1)) - {"part_text"}):
                b["pairs"][nm][family(f)].append((x0.get(f), x1.get(f)))
    return {
        pkg: {
            "anchors": b["anchors"],
            "earlier_missing": b["earlier_missing"],
            "earlier_packages": sorted(x for x in b["from"] if x),
            "by_annotator": {
                nm: {f: rate_change(prs, YES.get(f)) for f, prs in sorted(fam.items())}
                for nm, fam in b["pairs"].items()
            },
        }
        for pkg, b in sorted(acc.items())
    }


def anchor_report(a, inputs, default, am):
    """anchor_fields plus task-correct under each reading (each annotator's earlier and later asset answers, final photo
    labels for both) and the methods whose items were labelled in each round."""
    if not any((r.get("key") or {}).get("anchor_of") for r in am["items"].values()):
        return {}
    F = Labels(a, "final")
    names = am["annotators"]
    res = anchor_fields(am["items"], names)
    readings = ["photo"] + (["default"] if default else []) + ["instruction"]
    for pkg, blk in res.items():
        tc = {nm: defaultdict(list) for nm in names}
        for r in am["items"].values():
            k = r.get("key") or {}
            if not k.get("anchor_of") or k.get("package_id") != pkg or k["anchor_of"] not in am["items"]:
                continue
            o = am["items"][k["anchor_of"]]
            i = k["input_id"]
            noun = inputs[i]["target_noun"]
            instr = any(ref["source"] == "instruction" for c in k["checks"] for ref in c["refs"])
            for nm in names:
                x0, x1 = o.get(nm), r.get(nm)
                if not (x0 and x1):
                    continue
                for rd in readings:
                    if (rd == "instruction" and not instr) or (rd != "instruction" and i not in F.photo):
                        continue
                    tc[nm][rd].append(
                        (
                            bool(verdict(x0, o["key"], F, default, rd, noun).get("core")),
                            bool(verdict(x1, k, F, default, rd, noun).get("core")),
                        )
                    )
        for nm in names:
            blk["by_annotator"][nm]["task_correct"] = {rd: rate_change(prs, bool) for rd, prs in tc[nm].items()}
        blk["methods_labelled_here"] = sorted(
            {
                d["method"]
                for r in am["items"].values()
                if (r.get("key") or {}).get("package_id") == pkg and not r["key"].get("anchor_of")
                for d in r["key"].get("deliveries") or []
            }
        )
    return res


def anchor_brief(anchors, pkgs, names):
    return [
        {
            "package": p,
            "anchors": anchors[p]["anchors"],
            "task_correct_photo": {
                nm: anchors[p]["by_annotator"].get(nm, {}).get("task_correct", {}).get("photo") for nm in names
            },
        }
        for p in pkgs
    ]


def anchor_md(chk):
    if not chk:
        return "-"
    out = []
    for c in chk:
        per = [
            "%s kappa %s, %s points"
            % (
                nm,
                "-" if not y or y["kappa"] is None else "%.2f" % y["kappa"],
                "-" if not y or y.get("change_pp") is None else "%+.1f" % y["change_pp"],
            )
            for nm, y in sorted(c["task_correct_photo"].items())
        ]
        out.append("%s (%d items): %s" % (c["package"], c["anchors"], "; ".join(per)))
    return "<br>".join(out)


# ---------------------------------------------------------------- per-delivery judgements
class Labels:
    """Photo, asset and range labels of one label set (final = agreed or adjudicated, or one annotator's answers)."""

    def __init__(self, a, use):
        self.use = use
        pm = json.load(open(a.photo, encoding="utf-8"))
        am = json.load(open(a.asset, encoding="utf-8"))
        self.photo_status = dict(Counter(r["status"] for r in pm["items"].values()))
        self.asset_status = dict(Counter(r["status"] for r in am["items"].values()))
        pick = lambda r: r.get("final") if use == "final" else r.get(use)
        self.photo = {}
        for iid, r in pm["items"].items():
            x = pick(r)
            if x:
                self.photo[(r.get("key") or {}).get("input_id", iid)] = x
        self.asset, self.asset_key, self.asset_id = {}, {}, {}
        gone = {
            (r.get("key") or {}).get("replaces") for r in am["items"].values()
        }  # asked again in a later round with more parts
        for iid, r in am["items"].items():
            k = r.get("key") or {}
            if iid in gone or k.get("anchor_of"):
                continue  # re-asked items are compared with the earlier label, never used as labels
            ik = (k.get("input_id"), k.get("render_key"))
            self.asset_key[ik] = k
            self.asset_id[ik] = iid
            x = pick(r)
            if x:
                self.asset[ik] = x
        self.asset_merged = am
        self.range = {}
        if getattr(a, "range", ""):
            rm = json.load(open(a.range, encoding="utf-8"))
            for iid, r in rm["items"].items():
                k = r.get("key") or {}
                x = pick(r)
                if x:
                    self.range[(k.get("input_id"), k.get("render_key"), k.get("check_key"))] = x.get("range")
        self.has_range = bool(getattr(a, "range", ""))

    def det(self, i):
        return i in self.photo and self.photo[i].get("target") == "ok"


def ref_result(x, key, c, ref, labels):
    """(found, type_ok, plausible, range_ok) of one reference part on one asset label."""
    v = x.get("part_" + c["k"])
    if not (isinstance(v, str) and v.startswith("L")):
        return (False, False, False, False if labels.has_range else None)
    li = int(v[1:])
    typ = key["legend"][li]["type"]
    type_ok = typ in ref["motions"]
    rng = labels.range.get((key["input_id"], key["render_key"], c["key"])) if labels.has_range else None
    return (True, type_ok, x.get("motion_" + c["k"]) == "yes", (rng == "yes") if labels.has_range else None)


def judge(d, labels, default, reading):
    """Verdict of one delivery under one reading: dict(verdict, core, strict, need, ...)."""
    i = d["input_id"]
    ik = (i, d["render_key"])
    if reading == "instruction" and not d.get("instruction_part"):
        return None
    if reading != "instruction" and i not in labels.photo:
        return {"verdict": "no_photo_label"}
    x, key = labels.asset.get(ik), labels.asset_key.get(ik)
    if x is None or key is None:
        return {"verdict": "no_asset_label"}
    return verdict(x, key, labels, default, reading, key.get("target_noun") or d.get("target_noun"))


def verdict(x, key, labels, default, reading, noun):
    """Verdict of one asset label (answers x, item key) under one reading, with the photo labels of labels."""
    i = key["input_id"]
    det = labels.det(i)
    if reading != "instruction" and not det:
        return {"verdict": "not_determinable", "core": False, "strict": False, "need": False}
    if reading == "photo":
        need = labels.photo[i].get("part") not in ("none", "na", None)
    elif reading == "default":
        need = bool(default["categories"][noun]["options"]) if default else None
    else:
        need = True
    cat = x.get("category") == "yes"
    if not need:
        return {"verdict": "correct" if cat else "wrong", "core": cat, "strict": cat, "need": False}
    src = {"photo": "photo", "default": "default", "instruction": "instruction"}[reading]
    res = [ref_result(x, key, c, ref, labels) for c in key["checks"] for ref in c["refs"] if ref["source"] == src]
    if not res:
        return {"verdict": "no_check", "core": False, "strict": False, "need": True}
    found = any(r[0] for r in res)
    core = cat and any(r[0] and r[1] for r in res)
    if labels.has_range:
        strict = cat and any(r[0] and r[1] and r[2] and r[3] for r in res) and x.get("structure") in ("same", "similar")
    else:
        strict = None
    return {
        "verdict": "correct" if core else "wrong",
        "core": core,
        "strict": strict,
        "need": True,
        "part_found": found,
        "part_ok": found,
        "motion_ok": any(r[0] and r[1] for r in res),
        "plausible": any(r[0] and r[1] and r[2] for r in res),
        "range_ok": (any(r[0] and r[1] and r[3] for r in res) if labels.has_range else None),
    }


OPEN_CLOSE = {
    "door",
    "drawer",
    "lid",
    "screen",
    "sash",
}  # parts the second stage of the actuation test opens and closes
# second-stage outcomes that are not counted: an infrastructure failure, and a joint whose stroke from its start position
# is below 20 deg / 5 cm
B2_NOT_COUNTED = ("infrastructure", "not_tested_stroke")


def photo_joint_ids(x, key):
    """(joint ids, part key, answer) of the photo-reading part on one asset label: the USD joints of the chosen colour, []
    for "none" or a skipped part, None when not determinable (unsure) or when the item has no photo-reading part."""
    cs = [c for c in key["checks"] if any(ref["source"] == "photo" for ref in c["refs"])]
    if not cs:
        return None, None, None
    v = x.get("part_" + cs[0]["k"])
    if v in ("none", "skip"):
        return [], cs[0]["key"], v
    if isinstance(v, str) and v.startswith("L"):
        return key["legend_joints"][int(v[1:])], cs[0]["key"], v
    return None, cs[0]["key"], v


def actuation_verdict(m, b, part, ext_ids):
    """The actuation test on one input that needs a part, by the reference-part rules of the test: stage1 = a joint of
    the part moves in the first stage, stage2 = the arm opens and closes one in the second stage (doors, drawers, lids,
    screens, sashes only). AffordCraft's assets: the joints whose moving link carries the matching PartNet part label
    (ours_ref_joints of the actuation rows); external methods: the joints of the colour the annotators chose. True /
    False with the reason, or None when the test leaves the input out."""
    out = {"stage1": None, "stage1_why": None, "stage2": None, "stage2_why": None, "stage2_applies": part in OPEN_CLOSE}
    if not b or not b.get("stage1_record"):
        out.update(stage1=False, stage1_why="no_articulated_asset")
        if out["stage2_applies"]:
            out.update(stage2=False, stage2_why="no_articulated_asset")
        return out
    refs = b.get("ours_ref_joints") if m.startswith("affordcraft") else ext_ids
    js = b.get("joints") or {}
    moves = refs is not None and any(js[n]["moves"] for n in refs if n in js)
    if b.get("stage1_infrastructure"):
        out["stage1_why"] = "left_out_infrastructure"
    elif refs is None:
        out["stage1_why"] = "left_out_joint_id_not_labelled"
    elif not refs:
        out.update(stage1=False, stage1_why="part_missing")
    elif moves:
        out["stage1"] = True
    else:
        out.update(stage1=False, stage1_why="part_does_not_move")
    if out["stage2_applies"]:
        tested = set(b.get("stage2_tested") or [])
        res = b.get("stage2") or {}
        tr = [n for n in refs or [] if n in tested]
        done = [n for n in tr if n in res and res[n] not in B2_NOT_COUNTED]
        if refs is None:
            out["stage2_why"] = "left_out_joint_id_not_labelled"
        elif not refs:
            out.update(stage2=False, stage2_why="part_missing")
        elif not moves:
            out.update(stage2=False, stage2_why="part_does_not_move_in_stage1")
        elif not tr:
            out.update(stage2=False, stage2_why="stroke_below_20deg_5cm_or_beyond_cap")
        elif not done and any(res.get(n) == "not_tested_stroke" for n in tr):
            out.update(stage2=False, stage2_why="stroke_below_20deg_5cm_in_stage2")
        elif not done:
            out["stage2_why"] = "left_out_not_run_or_infrastructure"
        elif any(res[n] == "success" for n in done):
            out["stage2"] = True
        else:
            out.update(stage2=False, stage2_why="stage2_failed")
    return out


def table1_ready(m, ids, dd, v, L, bres):
    """Table 1 Ready on the 200-input subset, photo reading. Ready = task-correct and, when the photograph needs a part, a
    sufficient measured range (range stage), the first stage and, for the parts the second stage checks, the second stage.
    Inputs the actuation test leaves out are out of the Ready denominator too. The actuation verdicts are also counted as
    the test's own summaries count them (inputs that need a part), with and without the assets the second stage was tuned
    on. Ready is None until there are range labels; 'diagnostic_ignoring_range' is not a result."""
    k = {t: [0, 0] for t in ("stage1", "stage1_nt", "stage2", "stage2_nt")}
    why = {"stage1": Counter(), "stage2": Counter()}
    ready = ready_nt = n_nt = left = no_range = diag = 0
    for i in ids:
        d = dd.get(i)
        x = v.get(i) or {}
        core = bool(x.get("core"))
        b = bres.get((m, i)) if d else None
        if b and b.get("record_source") == "not_tested":
            left += 1  # the asset was not available to the actuation test: out of numerator and denominator
            continue
        need = L.det(i) and L.photo[i].get("part") not in ("none", "na", None)
        bv, ok = None, core
        if need:
            ext = None
            if d and not m.startswith("affordcraft"):
                ik = (i, d["render_key"])
                key, ans = L.asset_key.get(ik), L.asset.get(ik)
                ext = photo_joint_ids(ans, key)[0] if key and ans else None
            bv = actuation_verdict(m, b, L.photo[i].get("part"), ext)
            p1, p2 = bool(b and b.get("tuning_stage1")), bool(b and b.get("tuning_stage2"))
            for t, val, tun in (("stage1", bv["stage1"], p1), ("stage2", bv["stage2"], p2)):
                if t == "stage2" and not bv["stage2_applies"]:
                    continue
                why[t][bv[t + "_why"] or "ok"] += 1
                if val is None:
                    continue
                for tt in (t,) if tun else (t, t + "_nt"):
                    k[tt][1] += 1
                    k[tt][0] += bool(val)
            if bv["stage1"] is None or (bv["stage2_applies"] and bv["stage2"] is None):
                left += 1
                continue
            b_ok = bv["stage1"] and (bv["stage2"] if bv["stage2_applies"] else True)
            diag += core and b_ok
            if L.has_range and core and not x.get("range_ok"):
                no_range += 1
            ok = core and b_ok and bool(x.get("range_ok"))
        ready += ok
        if not (b and b.get("tuning_stage2")):
            n_nt += 1
            ready_nt += ok
    n = len(ids) - left
    rate = lambda kk, nn: {"k": kk, "n": nn, "pct": pct(kk, nn), "wilson95": wilson(kk, nn)}
    return {
        "inputs": len(ids),
        "left_out": left,
        "ready": rate(ready, n) if L.has_range else None,
        "ready_without_stage2_tuning_set": rate(ready_nt, n_nt) if L.has_range else None,
        "range_not_sufficient_or_not_asked": no_range if L.has_range else None,
        "diagnostic_ignoring_range": diag,
        "stage1_moves": rate(*k["stage1"]),
        "stage1_moves_without_tuning_set": rate(*k["stage1_nt"]),
        "stage2_opens": rate(*k["stage2"]),
        "stage2_opens_without_tuning_set": rate(*k["stage2_nt"]),
        "stage1_why": dict(why["stage1"]),
        "stage2_why": dict(why["stage2"]),
    }


SCOPES = {"full2000": ["full2000", "subset200"], "subset200": ["subset200"], "pi118": ["pi118"]}


def scope_ids(inputs, scope):
    return [
        i
        for i, r in inputs.items()
        if scope == "full2000" or (scope == "subset200" and r["subset200"]) or (scope == "pi118" and r.get("pi118"))
    ]


# ---------------------------------------------------------------- report
def cmd_report(a):
    inputs = {
        r["input_id"]: r for r in json.load(open(os.path.join(a.master, "inputs.json"), encoding="utf-8"))["inputs"]
    }
    dl = [dict(d, target_noun=inputs[d["input_id"]]["target_noun"]) for d in load_deliveries(a.master)]
    default = json.load(open(a.default_reading, encoding="utf-8")) if a.default_reading else None
    L = Labels(a, a.labels)
    readings = ["photo"] + (["default"] if default else []) + ["instruction"]
    bres = {}
    if getattr(a, "actuation", ""):  # actuation test per delivery (README "Actuation rows")
        for l in open(a.actuation, encoding="utf-8"):
            if l.strip():
                x = json.loads(l)
                bres[(x["method"], x["input_id"])] = x
    by_m = defaultdict(list)
    for d in dl:
        by_m[d["method"]].append(d)
    rows, outcome = [], {}
    for m, ds in sorted(by_m.items()):
        for scope in SCOPES[ds[0]["track"]]:
            ids = scope_ids(inputs, scope)
            ids_s = set(ids)
            dd = {d["input_id"]: d for d in ds if d["input_id"] in ids_s}
            for rd in readings:
                v = {i: judge(d, L, default, rd) for i, d in dd.items()}
                if rd == "instruction" and not any(v.values()):
                    continue
                unl = sum(1 for x in v.values() if x and x["verdict"] in ("no_photo_label", "no_asset_label"))
                N = len(ids)
                if rd == "instruction":
                    nd, nn = N, N
                else:
                    nd = sum(1 for i in ids if L.det(i))
                    nn = sum(
                        1
                        for i in ids
                        if L.det(i)
                        and (
                            L.photo[i].get("part") not in ("none", "na", None)
                            if rd == "photo"
                            else bool(default["categories"][inputs[i]["target_noun"]]["options"])
                        )
                    )
                core = sum(1 for x in v.values() if x and x.get("core"))
                core_need = sum(1 for x in v.values() if x and x.get("core") and x.get("need"))
                strict = sum(1 for x in v.values() if x and x.get("strict")) if L.has_range else None
                photo_unl = sum(1 for i in ids if i not in L.photo) if rd != "instruction" else 0
                complete = unl == 0 and photo_unl == 0
                rows.append(
                    {
                        "method": m,
                        "scope": scope,
                        "reading": rd,
                        "inputs": N,
                        "passed": len(dd),
                        "determinable_inputs": nd,
                        "needs_part_inputs": nn,
                        "complete": complete,
                        "unlabelled_deliveries": unl,
                        "inputs_without_photo_label": photo_unl,
                        "task_correct": core,
                        "rate_all_pct": pct(core, N),
                        "wilson95_all": wilson(core, N),
                        "rate_determinable_pct": pct(core, nd),
                        "task_correct_needs_part": core_need,
                        "rate_needs_part_pct": pct(core_need, nn),
                        "wilson95_needs_part": wilson(core_need, nn),
                        "share_of_passed_pct": pct(core, len(dd)),
                        "strict": strict,
                        "strict_rate_all_pct": pct(strict, N) if strict is not None else None,
                        "verdicts": dict(Counter(x["verdict"] for x in v.values() if x)),
                    }
                )
                if bres and scope == "subset200" and rd == "photo":
                    rows[-1]["table1_ready"] = table1_ready(m, ids, dd, v, L, bres)
                outcome[(m, scope, rd)] = ({i: bool(v.get(i) and v[i].get("core")) for i in ids}, complete)

    # paired comparisons by input: outcome = delivered and task-correct
    def paired(ma, mb, scope, rd, role):
        A, B = outcome.get((ma, scope, rd)), outcome.get((mb, scope, rd))
        if not A or not B:
            return None
        ids = sorted(set(A[0]) & set(B[0]))
        n11 = sum(1 for i in ids if A[0][i] and B[0][i])
        n10 = sum(1 for i in ids if A[0][i] and not B[0][i])
        n01 = sum(1 for i in ids if B[0][i] and not A[0][i])
        n00 = len(ids) - n11 - n10 - n01
        return {
            "a": ma,
            "b": mb,
            "scope": scope,
            "reading": rd,
            "role": role,
            "complete": A[1] and B[1],
            "n": len(ids),
            "a_rate_pct": pct(n11 + n10, len(ids)),
            "b_rate_pct": pct(n11 + n01, len(ids)),
            "both": n11,
            "a_only": n10,
            "b_only": n01,
            "neither": n00,
            "diff_pct": pct(n10 - n01, len(ids)),
            "diff_ci95_newcombe": newcombe_paired(n11, n10, n01, n00),
            "mcnemar_exact_p": binom_two_sided(min(n10, n01), n10 + n01),
        }

    comps = []
    for rd in readings[:2]:
        p = paired(MODULE_FULL, MODULE_NO_SELECTOR, "subset200", rd, "module_study_full_vs_no_selector")
        if p:
            comps.append(p)
        for m, ds in sorted(by_m.items()):
            if m.startswith("affordcraft"):
                continue
            for scope in SCOPES[ds[0]["track"]]:
                p = paired(SUBMITTED_RUN, m, scope, rd, "submitted_run_vs_external")
                if p:
                    comps.append(p)
        # AffordCraft's run of Table 1: on the 200-input subset against every external method and against the submitted run
        if a.table1_method in by_m:
            for m in sorted(by_m):
                if m.startswith("affordcraft"):
                    continue
                p = paired(a.table1_method, m, "subset200", rd, "table1_run_vs_external")
                if p:
                    comps.append(p)
            p = paired(a.table1_method, SUBMITTED_RUN, "subset200", rd, "table1_run_vs_submitted_run")
            if p:
                comps.append(p)
    # re-asked items next to every row and comparison with items labelled in a later round
    anchors = anchor_report(a, inputs, default, L.asset_merged)
    names = L.asset_merged["annotators"]
    later = defaultdict(list)
    for pkg, blk in anchors.items():
        for m in blk["methods_labelled_here"]:
            later[m].append(pkg)
    for r in rows:
        if later.get(r["method"]):
            r["anchor_check"] = anchor_brief(anchors, later[r["method"]], names)
    for p in comps:
        pk = sorted(set(later.get(p["a"], [])) | set(later.get(p["b"], [])))
        if pk:
            p["anchor_check"] = anchor_brief(anchors, pk, names)
    sp = os.path.join(a.master, "summary.json")
    # Y-up methods: no gate run with the native up axis yet (pending), gated on the 200-input subset only, or on all 2,000
    up_scope = {
        m: (
            "pending"
            if not by_m.get(m)
            else "full2000" if any(d["track"] == "full2000" for d in by_m[m]) else "subset200"
        )
        for m in Y_UP
    }
    out = {
        "labels_used": a.labels,
        "photo_status": L.photo_status,
        "asset_status": L.asset_status,
        "range_labels": L.has_range,
        **({"actuation_results": a.actuation} if bres else {}),
        "default_reading": a.default_reading and {"path": a.default_reading},
        "up_axis": json.load(open(sp, encoding="utf-8")).get("up_axis") if os.path.exists(sp) else None,
        "up_axis_scope": up_scope,
        "methods": rows,
        "paired": comps,
        "anchors": anchors,
    }
    if a.pair:  # one block per pair source; four outcomes, each annotator and the merged labels
        gm = json.load(open(a.pair, encoding="utf-8"))
        names = gm["annotators"]
        # a comparison (two assets, one input, one task) is shown once; its label counts in every source that lists it, by asset
        shown = {comparison(r["key"]): r for r in gm["items"].values()}
        by_src = defaultdict(list)
        used = set()
        gp = os.path.join(a.master, "g_pairs.jsonl")
        for l in open(gp, encoding="utf-8") if os.path.exists(gp) else []:
            p = json.loads(l) if l.strip() else None
            if not p or p.get("provisional"):
                continue
            c = comparison(p)
            by_src[p["pair_source"]].append((p, shown.get(c)))
            used.add(c)
        # a shown comparison the master no longer lists (its deliveries were dropped, e.g. by the up-axis rule) counts in no source
        out["g_unlisted"] = sorted(
            (
                {
                    "input_id": r["key"]["input_id"],
                    "shown_as": r["key"]["pair_source"],
                    "labelled": bool(r.get("final")),
                }
                for c, r in shown.items()
                if c not in used
            ),
            key=lambda x: (x["shown_as"], x["input_id"]),
        )
        g = {}
        for src, its in sorted(by_src.items()):
            k0 = its[0][0]
            blk = {}
            for lab in ["final"] + list(names):
                cnt = Counter()
                for p, r in its:
                    x = r and (r.get("final") if lab == "final" else r.get(lab))
                    if not x:
                        cnt["unlabelled"] += 1
                        continue
                    v = x["pref"]
                    side = next((r["key"][s] for s in "ab" if v == r["key"][s]["condition"]), None)
                    cnt[v if side is None else "a" if side["render_key"] == p["a"]["render_key"] else "b"] += 1
                nl = len(its) - cnt["unlabelled"]
                blk[lab] = {
                    "pairs": len(its),
                    "labelled": nl,
                    "a_preferred": cnt["a"],
                    "b_preferred": cnt["b"],
                    "both_good": cnt["both"],
                    "neither": cnt["neither"],
                    "unlabelled": cnt["unlabelled"],
                    "wilson95": {o: wilson(cnt[o], nl) for o in ("a", "b", "both", "neither")},
                    "binomial_p_a_vs_b": binom_two_sided(min(cnt["a"], cnt["b"]), cnt["a"] + cnt["b"]),
                }
            g[src] = {"a_condition": k0["a"]["condition"], "b_condition": k0["b"]["condition"], "labels": blk}
        out["g_preference"] = g
    if a.guess:  # source guess: each annotator separately
        sm = json.load(open(a.guess, encoding="utf-8"))
        gs = {}
        for nm in sm["annotators"]:
            cnt = Counter()
            conf = Counter()
            for r in sm["items"].values():
                x = r.get(nm)
                k = r["key"]
                if not x:
                    continue
                ours = all(m.startswith("affordcraft") for m in k["methods"])
                truth = "library" if ours else "generated"
                cnt["n"] += 1
                cnt["hit"] += x["guess"] == truth
                cnt["unsure"] += x["guess"] == "unsure"
                conf[(("ours" if ours else "external"), x["guess"])] += 1
            gs[nm] = {
                "n": cnt["n"],
                "hits": cnt["hit"],
                "hit_rate_pct": pct(cnt["hit"], cnt["n"]),
                "wilson95": wilson(cnt["hit"], cnt["n"]),
                "unsure": cnt["unsure"],
                "confusion": {"%s->%s" % kk: v for kk, v in sorted(conf.items())},
            }
        out["source_guess"] = gs
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_md(out, a)
    print("wrote", os.path.join(a.out, "report.md"))


RD_EN = {
    "photo": "photo reading (annotators)",
    "default": "default reading (category table)",
    "instruction": "instruction reading",
}


def write_md(out, a):
    md = [
        "# Task readiness by human labels (labels: %s)"
        % ("agreed or adjudicated" if out["labels_used"] == "final" else "only " + out["labels_used"]),
        "",
        "Photographs: %s; assets: %s; range labels: %s."
        % (out["photo_status"], out["asset_status"], "yes" if out["range_labels"] else "none (strict not computed)"),
        "",
        '"Task-correct": the asset has the requested category; where the reading needs a movable part, the annotators found '
        "that part on the asset and its joint type is the one the reading requires. "
        '"Strict" also requires that the part moves plausibly, its measured range suffices and the structure is the same '
        'or similar. Rows with unlabelled deliveries are marked "incomplete"; their rates show progress only.',
        "",
    ]
    md += [
        "Scope: the human labels cover the 200-input subset and every asset delivered for it. Rows with scope full2000 have "
        'no labels on the other 1,800 inputs and stay "incomplete"; read the subset200 and pi118 rows.',
        "",
    ]
    us = out.get("up_axis_scope") or {}
    pend, sub = sorted(m for m, s in us.items() if s == "pending"), sorted(m for m, s in us.items() if s == "subset200")
    if pend:
        md += [
            "Up axis: %s have no deliveries gated with the native up axis yet and therefore no rows." % ", ".join(pend),
            "",
        ]
    if sub:
        md += [
            "Up axis: %s were gated with the native up axis on the 200-input subset only and have subset rows only."
            % ", ".join(sub),
            "",
        ]
    if out.get("anchors"):
        md += [
            '"Re-asked" column: some items of this row were labelled in a later round; for that round, each annotator\'s '
            'kappa between the two answers and the change in the share of "yes" for task-correct under the photo reading. '
            "Details at the end.",
            "",
        ]
    for rd in ("photo", "default", "instruction"):
        rs = [r for r in out["methods"] if r["reading"] == rd]
        if not rs:
            continue
        md += [
            "## %s" % RD_EN[rd].capitalize(),
            "",
            "| Method | Scope | Inputs | Physical pass | Task-correct | Share of all inputs (95% CI) | Inputs needing a part | "
            "Of them task-correct | Task-correct among passed assets | Strict | Status | Re-asked |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in rs:
            md.append(
                "| %s | %s | %d | %d | %d | %s (%s) | %d | %d (%s) | %s | %s | %s | %s |"
                % (
                    r["method"],
                    r["scope"],
                    r["inputs"],
                    r["passed"],
                    r["task_correct"],
                    fmt(r["rate_all_pct"]),
                    fci(r["wilson95_all"]),
                    r["needs_part_inputs"],
                    r["task_correct_needs_part"],
                    fmt(r["rate_needs_part_pct"]),
                    fmt(r["share_of_passed_pct"]),
                    "-" if r["strict"] is None else r["strict"],
                    (
                        "complete"
                        if r["complete"]
                        else "incomplete (%d unlabelled deliveries, %d photographs)"
                        % (r["unlabelled_deliveries"], r["inputs_without_photo_label"])
                    ),
                    anchor_md(r.get("anchor_check")),
                )
            )
        md.append("")
    t1 = [r for r in out["methods"] if r.get("table1_ready")]
    if t1:
        md += [
            "## Table 1: Corr. and Ready (200 inputs, photo reading)",
            "",
            "Ready: task-correct; where the photograph needs a movable part, also a sufficient measured range (range stage), "
            "a joint of the part that moves in the first stage of the actuation test and, for doors, drawers, lids, screens "
            "and sashes, a joint of the part that the arm opens and closes in the second stage. Joints of the part: "
            "AffordCraft's assets by their PartNet part labels, external assets by the colour the annotators chose. Inputs the "
            "actuation test leaves out (not tested, infrastructure failure, joint not identified) are out of the denominator. "
            "The two stage columns count as the test's own summaries do: the denominator is the inputs that need a part.",
            "",
            "| Method | Corr. | Ready | Left out | Stage 1 moves | Stage 1 (without tuning set) | Stage 2 opens | Stage 2 (without tuning set) | Status |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        kn = lambda y: "%d/%d" % (y["k"], y["n"]) if y else "-"
        for r in t1:
            x = r["table1_ready"]
            md.append(
                "| %s | %d/%d | %s | %d | %s | %s | %s | %s | %s |"
                % (
                    r["method"],
                    r["task_correct"],
                    r["inputs"],
                    kn(x["ready"]) if x["ready"] else "needs range labels",
                    x["left_out"],
                    kn(x["stage1_moves"]),
                    kn(x["stage1_moves_without_tuning_set"]),
                    kn(x["stage2_opens"]),
                    kn(x["stage2_opens_without_tuning_set"]),
                    "complete" if r["complete"] else "incomplete",
                )
            )
        md.append("")
    if out["paired"]:
        md += [
            "## Paired by input (outcome = delivered and task-correct)",
            "",
            "| a | b | Scope | Reading | Inputs | Rate a | Rate b | Both | Only a | Only b | Neither | Difference (a - b) | "
            "95% CI (Newcombe) | Exact McNemar p | Status | Re-asked |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for p in out["paired"]:
            ci = p["diff_ci95_newcombe"]
            md.append(
                "| %s | %s | %s | %s | %d | %s | %s | %d | %d | %d | %d | %s | %s | %s | %s | %s |"
                % (
                    p["a"],
                    p["b"],
                    p["scope"],
                    RD_EN[p["reading"]],
                    p["n"],
                    fmt(p["a_rate_pct"]),
                    fmt(p["b_rate_pct"]),
                    p["both"],
                    p["a_only"],
                    p["b_only"],
                    p["neither"],
                    fmt(p["diff_pct"]),
                    "-" if not ci else "%.1f to %.1f points" % (100 * ci[0], 100 * ci[1]),
                    p["mcnemar_exact_p"],
                    "complete" if p["complete"] else "incomplete",
                    anchor_md(p.get("anchor_check")),
                )
            )
        md.append("")
    if "g_preference" in out:
        md += [
            "## Pairwise preference where two conditions deliver different entries (source hidden)",
            "",
            "All four outcomes; the binomial test compares only a preferred and b preferred. One pair of assets on one input "
            "is labelled once and counts, by asset, in every source that lists it.",
            "",
        ]
        if out.get("g_unlisted"):
            md += [
                "%d shown comparisons are no longer listed in `g_pairs.jsonl` (their deliveries were dropped) and count in no source: %s."
                % (
                    len(out["g_unlisted"]),
                    "; ".join("%s (shown as %s)" % (x["input_id"], x["shown_as"]) for x in out["g_unlisted"]),
                ),
                "",
            ]
        for src, x in out["g_preference"].items():
            md += [
                "%s: a = %s, b = %s." % (src, x["a_condition"], x["b_condition"]),
                "",
                "| Labels | Pairs | a preferred | b preferred | Both good | Neither | Unlabelled | Binomial p (a vs b) |",
                "|---|---|---|---|---|---|---|---|",
            ]
            for lab, y in x["labels"].items():
                w = y["wilson95"]
                md.append(
                    "| %s | %d | %d (%s) | %d (%s) | %d (%s) | %d (%s) | %d | %s |"
                    % (
                        "agreed or adjudicated" if lab == "final" else lab,
                        y["pairs"],
                        y["a_preferred"],
                        fci(w["a"]),
                        y["b_preferred"],
                        fci(w["b"]),
                        y["both_good"],
                        fci(w["both"]),
                        y["neither"],
                        fci(w["neither"]),
                        y["unlabelled"],
                        y["binomial_p_a_vs_b"],
                    )
                )
            md.append("")
    if "source_guess" in out:
        md += [
            '## Source guess ("library model" is right for AffordCraft\'s assets, "generated" for the external methods\'; '
            '"cannot tell" counts as a miss)',
            "",
            "| Annotator | Items | Right | Rate (95% CI) | Cannot tell | Detail |",
            "|---|---|---|---|---|---|",
        ]
        for nm, y in out["source_guess"].items():
            md.append(
                "| %s | %d | %d | %s (%s) | %d | %s |"
                % (nm, y["n"], y["hits"], fmt(y["hit_rate_pct"]), fci(y["wilson95"]), y["unsure"], y["confusion"])
            )
    if out.get("anchors"):
        md += [
            "## Re-asked items: earlier items asked again in a later round",
            "",
            'Same annotator, same item, same questions, earlier against later answer. "Yes": category yes, part found, moves '
            "plausibly, structure same or similar, task-correct (both times with the final photograph labels). Re-asked "
            "answers never replace the earlier labels and are not adjudicated.",
            "",
        ]
        for pkg, b in out["anchors"].items():
            md += [
                "%s: %d re-asked items (earlier label missing for %d), from %s; methods labelled in this round: %s."
                % (
                    pkg,
                    b["anchors"],
                    b["earlier_missing"],
                    ", ".join(b["earlier_packages"]) or "-",
                    ", ".join(b.get("methods_labelled_here", [])) or "-",
                ),
                "",
                '| Annotator | Question | Pairs | kappa | "Yes" earlier | "Yes" later | Change (points) |',
                "|---|---|---|---|---|---|---|",
            ]
            for nm, fam in b["by_annotator"].items():
                lines = [(FAM_EN.get(f, f), y) for f, y in fam.items() if f != "task_correct"]
                lines += [("task-correct (%s)" % RD_EN[rd], y) for rd, y in (fam.get("task_correct") or {}).items()]
                for lab, y in lines:
                    md.append(
                        "| %s | %s | %d | %s | %s | %s | %s |"
                        % (
                            nm,
                            lab,
                            y["n"],
                            "-" if y["kappa"] is None else "%.2f" % y["kappa"],
                            fmt(y.get("yes_earlier_pct")),
                            fmt(y.get("yes_later_pct")),
                            "-" if y.get("change_pp") is None else "%+.1f" % y["change_pp"],
                        )
                    )
            md.append("")
    open(os.path.join(a.out, "report.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")


# ---------------------------------------------------------------- ready: Table 1 and the task-readiness table
def ready_tables(a):
    """Corr., Part, Joint, Range, Ready and ready shares on the 200-input subset (photo reading). Coverage rule of the range:
    a range check that no range stage asked (no measured motion, or not in a package) or whose answers still disagree is
    open; open checks are listed and counted, never taken as insufficient, and the numbers they touch are given as lower and
    upper bound (open as insufficient, open as sufficient). States of a range check: yes / no (final answer; "unsure" counts
    as no), unresolved (asked, answers still disagree), not_asked, no_gif (--no-gif: the part has no measured motion, e.g. a
    button whose joint limits span under 0.5 deg / 0.5 mm; with --no-gif-as-insufficient such a part counts as insufficient,
    state no_deg), stale (the range item was asked for another colour than the final asset label picks: not used).
    Returns the content of ready.json and, per method, the outcome of every input: (input, accepted, task-correct, ready
    as [lower, upper] bound, or None where the actuation test leaves the input out)."""
    L = Labels(Namespace(photo=a.photo, asset=a.asset, range=a.range), "final")
    status, li_of = {}, {}
    for r in json.load(open(a.range, encoding="utf-8"))["items"].values():
        k = r.get("key") or {}
        kk = (k.get("input_id"), k.get("render_key"), k.get("check_key"))
        status[kk] = r.get("status")
        li_of[kk] = k.get("legend_index")
    nogif = {(g["input_id"], g["render_key"], g["check_key"]) for g in jl(a.no_gif)} if a.no_gif else set()

    def state(i, rk, ck, li):
        kk = (i, rk, ck)
        if kk in status and li is not None and li_of.get(kk) is not None and li_of[kk] != li:
            return "stale"
        v = L.range.get(kk)
        if v is not None:
            return "yes" if v == "yes" else "no"  # 'no' or 'unsure' (final): insufficient
        if kk in status:
            return "unresolved"
        if kk in nogif:
            return "no_deg" if a.no_gif_as_insufficient else "no_gif"
        return "not_asked"

    def checks(i, rk, src):
        """[(check key, state)] over the reference parts of reading src found on the asset with the right joint type."""
        x, key = L.asset.get((i, rk)), L.asset_key.get((i, rk))
        out = []
        for c in key["checks"]:
            for ref in c["refs"]:
                if ref["source"] != src:
                    continue
                v = x.get("part_" + c["k"])
                if isinstance(v, str) and v.startswith("L") and key["legend"][int(v[1:])]["type"] in ref["motions"]:
                    out.append((c["key"], state(i, rk, c["key"], int(v[1:]))))
        return out

    def combine(sts):
        if any(s == "yes" for _, s in sts):
            return "yes"
        if all(s in ("no", "no_deg") for _, s in sts):
            return "no"
        return "open"

    inputs = {
        r["input_id"]: r for r in json.load(open(os.path.join(a.master, "inputs.json"), encoding="utf-8"))["inputs"]
    }
    ids = sorted(i for i, r in inputs.items() if r["subset200"])
    assert len(ids) == 200
    dl = load_deliveries(a.master)
    bres = {(x["method"], x["input_id"]): x for x in jl(a.actuation)}
    need = {i: L.det(i) and L.photo[i].get("part") not in ("none", "na", None) for i in ids}
    NN = sum(need.values())
    methods = a.methods or [a.table1_method] + TABLE1_EXTERNAL
    lab = lambda x: x is not None and x.get("verdict") not in ("no_photo_label", "no_asset_label")
    res, opened, core_sets, per_input = {}, [], {}, {}
    for m in methods:
        dd = {d["input_id"]: d for d in dl if d["method"] == m and d["input_id"] in need}
        k, col, why_open = Counter(), Counter(), Counter()
        n_nt = left = 0
        pin = per_input[m] = []
        for i in ids:
            d = dd.get(i)
            x = judge(d, L, None, "photo") if d else None
            core = bool(x and x.get("core"))
            st = None
            if d and need[i]:
                col["N"] += 1
                if core:
                    sts = checks(i, d["render_key"], "photo")
                    st = combine(sts)
                    col[st] += 1
                    if st == "no" and any(s == "no_deg" for _, s in sts):
                        col["degenerate"] += 1
                    if st == "open":
                        opened.append(
                            dict(table="table1", method=m, input_id=i, render_key=d["render_key"], checks=sts)
                        )
                        why_open.update(s for _, s in sts if s not in ("yes", "no", "no_deg"))
            b = bres.get((m, i)) if d else None
            if b and b.get("record_source") == "not_tested":
                left += 1
                pin.append((i, d is not None, core, None))
                continue
            lo = hi = core
            if need[i]:
                ext = None
                if d and not m.startswith("affordcraft"):
                    ik = (i, d["render_key"])
                    key, ans = L.asset_key.get(ik), L.asset.get(ik)
                    ext = photo_joint_ids(ans, key)[0] if key and ans else None
                bv = actuation_verdict(m, b, L.photo[i].get("part"), ext)
                if bv["stage1"] is None or (bv["stage2_applies"] and bv["stage2"] is None):
                    left += 1
                    pin.append((i, d is not None, core, None))
                    continue
                b_ok = bool(bv["stage1"] and (bv["stage2"] if bv["stage2_applies"] else True))
                lo = core and b_ok and st == "yes"
                hi = core and b_ok and st in ("yes", "open")
                k["open_ready"] += core and b_ok and st == "open"
            pin.append((i, d is not None, core, [lo, hi]))
            k["lo"] += lo
            k["hi"] += hi
            if not (b and b.get("tuning_stage2")):
                n_nt += 1
                k["lo_nt"] += lo
                k["hi_nt"] += hi
        n = len(ids) - left
        passed = len(dd)
        # Ready as the report computes it (open range checks taken as insufficient) must equal the lower bound
        v = {i: judge(d, L, None, "photo") for i, d in dd.items()}
        t = table1_ready(m, ids, dd, v, L, bres)
        same = (t["ready"]["k"], t["ready"]["n"]) == (k["lo"], n) and (
            t["ready_without_stage2_tuning_set"]["k"],
            t["ready_without_stage2_tuning_set"]["n"],
        ) == (
            k["lo_nt"],
            n_nt,
        )
        if why_open.get("stale"):
            same = "not comparable: stale range answers (the report uses them)"
        # Corr. over three denominators; Part and Joint over the delivered assets on inputs that need a part and over the
        # inputs that need a part
        core_s = {i for i, x in v.items() if lab(x) and x.get("core")}
        mov = [i for i in dd if need[i]]
        part = {i for i in mov if lab(v[i]) and v[i].get("part_found")}
        joint = {i for i in mov if lab(v[i]) and v[i].get("motion_ok")}
        core_n = len(core_s & {i for i in ids if need[i]})
        core_sets[m] = core_s
        res[m] = dict(
            delivered=passed,
            delivered_on_needs_part_inputs=len(mov),
            unlabelled=sum(1 for x in v.values() if not lab(x)),
            corr_all=[len(core_s), len(ids), pct(len(core_s), len(ids))],
            corr_movable=[core_n, NN, pct(core_n, NN)],
            corr_per_delivered=[len(core_s), len(dd), pct(len(core_s), len(dd))],
            part_per_delivered=[len(part), len(mov), pct(len(part), len(mov))],
            part_per_needs_part_inputs=[len(part), NN, pct(len(part), NN)],
            joint_per_delivered=[len(joint), len(mov), pct(len(joint), len(mov))],
            joint_per_needs_part_inputs=[len(joint), NN, pct(len(joint), NN)],
            wilson95_corr_all=wilson(len(core_s), len(ids)),
            wilson95_corr_movable=wilson(core_n, NN),
            n=n,
            left_out=left,
            passed=passed,
            passed_counted=passed - left,
            ready=[k["lo"], k["hi"]],
            ready_pct=[pct(k["lo"], n), pct(k["hi"], n)],
            ready_without_stage2_tuning_set=[k["lo_nt"], k["hi_nt"]],
            n_without_stage2_tuning_set=n_nt,
            ready_open_inputs=k["open_ready"],
            open_by_state=dict(why_open),
            range_column=dict(
                N=col["N"],
                sufficient=col["yes"],
                open=col["open"],
                insufficient_among_core=col["no"],
                of_them_degenerate=col["degenerate"],
                pct=[pct(col["yes"], col["N"]), pct(col["yes"] + col["open"], col["N"])],
            ),
            ready_share_per_input=dict(k=[k["lo"], k["hi"]], n=n, pct=[pct(k["lo"], n), pct(k["hi"], n)]),
            ready_share_per_accepted_asset=dict(
                k=[k["lo"], k["hi"]], n=passed - left, pct=[pct(k["lo"], passed - left), pct(k["hi"], passed - left)]
            ),
            report_ready_equals_lower_bound=same,
        )

    def paired(A, Bs, pool):
        a_ = sum(1 for i in pool if i in A and i in Bs)
        b_ = sum(1 for i in pool if i in A and i not in Bs)
        c_ = sum(1 for i in pool if i not in A and i in Bs)
        d_ = len(pool) - a_ - b_ - c_
        ci = newcombe_paired(a_, b_, c_, d_)
        return {
            "n": len(pool),
            "both": a_,
            "ours_only": b_,
            "other_only": c_,
            "neither": d_,
            "diff_pp": round(100.0 * (b_ - c_) / len(pool), 2),
            "newcombe95_pp": [round(100 * ci[0], 1), round(100 * ci[1], 1)],
            "mcnemar_exact_p": float("%.3g" % mcnemar_exact(b_, c_)),
            "mcnemar_exact_p_rounded": binom_two_sided(min(b_, c_), b_ + c_),
        }

    ours, ext = methods[0], methods[1:]
    out = dict(
        range_file=a.range,
        range_items=len(status),
        range_resolved=len(L.range),
        inputs=len(ids),
        needs_part_inputs=NN,
        methods=res,
        ours=ours,
        open_checks=opened,
    )
    if ext:
        best_all = max(ext, key=lambda m: res[m]["corr_all"][0])
        best_mov = max(ext, key=lambda m: res[m]["corr_movable"][0])
        movable = [i for i in ids if need[i]]
        out.update(
            best_external_all=best_all,
            paired_all=paired(core_sets[ours], core_sets[best_all], ids),
            best_external_movable=best_mov,
            paired_movable=paired(core_sets[ours], core_sets[best_mov], movable),
            paired_all_every_external={m: paired(core_sets[ours], core_sets[m], ids) for m in ext},
        )
    return out, per_input


def cmd_ready(a):
    out, _ = ready_tables(a)
    res = out["methods"]
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(
        "range items %d, resolved %d; inputs that need a part %d"
        % (out["range_items"], out["range_resolved"], out["needs_part_inputs"])
    )
    f = lambda v: "%d" % v[0] if v[0] == v[1] else "%d..%d" % tuple(v)
    for m, r in res.items():
        print(
            "%-20s Corr %d/%d | movable %d/%d | N %d Part %d Joint %d | Range %s/%d | Ready %s/%d (without the tuning set %s/%d) | "
            "ready per accepted asset %s/%d | open range checks %d %s | report Ready = lower bound: %s"
            % (
                m,
                r["corr_all"][0],
                r["corr_all"][1],
                r["corr_movable"][0],
                r["corr_movable"][1],
                r["delivered_on_needs_part_inputs"],
                r["part_per_delivered"][0],
                r["joint_per_delivered"][0],
                f([r["range_column"]["sufficient"], r["range_column"]["sufficient"] + r["range_column"]["open"]]),
                r["range_column"]["N"],
                f(r["ready"]),
                r["n"],
                f(r["ready_without_stage2_tuning_set"]),
                r["n_without_stage2_tuning_set"],
                f(r["ready_share_per_accepted_asset"]["k"]),
                r["ready_share_per_accepted_asset"]["n"],
                r["range_column"]["open"],
                r["open_by_state"],
                r["report_ready_equals_lower_bound"],
            )
        )
    print(
        "parts without a measured motion counted as an insufficient range:",
        {m: r["range_column"]["of_them_degenerate"] for m, r in res.items() if r["range_column"]["of_them_degenerate"]},
    )
    assert all(
        r["report_ready_equals_lower_bound"] is not False for r in res.values()
    ), "the report's Ready differs from the lower bound"


# method ids of the Table 1 generator (analysis/tables/tables_main.py); the Table 1 run (--table1-method) is "affordcraft"
TABLE_IDS = {
    "physx-anything": "physx-anything-v0.1",
    "physx-omni": "physx-omni-v0.1",
    "pact": "pact-v0.1",
    "partcrafter": "partcrafter-v0.1",
    "trellis2": "trellis2-4b-v0.1",
    "articulate-anything": "articulate-anything-v0.1",
    "gpt6-astra-agent": "gpt6-astra-agent-v0.1",
}


def cmd_per_input(a):
    """One line per method and input of the 200-input subset: accepted (the method delivered an accepted asset),
    task_correct, task_ready (null where the actuation test leaves the input out; open range checks count as insufficient,
    as for Ready). Method ids of the Table 1 generator."""
    out, per_input = ready_tables(a)
    assert all(
        r["report_ready_equals_lower_bound"] is not False for r in out["methods"].values()
    ), "the report's Ready differs from the lower bound"
    n = 0
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for m, rows in per_input.items():
            mid = "affordcraft" if m == a.table1_method else TABLE_IDS.get(m, m)
            for i, acc, core, rd in rows:
                if rd is not None and rd[0] != rd[1]:
                    print("open range check, written as not ready:", m, i)
                x = {"method": mid, "input_id": i, "accepted": acc, "task_correct": core}
                x["task_ready"] = None if rd is None else bool(rd[0])
                f.write(json.dumps(x) + "\n")
                n += 1
    print("wrote %d lines to %s" % (n, a.out))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("agreement")
    g.add_argument("--merged", required=True, help="<stage>_merged.json (README)")
    g.add_argument("--out", required=True)
    for name in ("report", "ready", "per-input"):
        r = sp.add_parser(name)
        r.add_argument("--master", required=True, help="directory with inputs.json and deliveries.jsonl (README)")
        r.add_argument("--photo", required=True)
        r.add_argument("--asset", required=True)
        r.add_argument("--range", default="" if name == "report" else None, required=name != "report")
        r.add_argument(
            "--table1-method",
            default="affordcraft-table1",
            help="method id of AffordCraft's run of Table 1 in the deliveries",
        )
        r.add_argument("--out", required=True)
        if name == "report":
            r.add_argument("--default-reading", default="")
            r.add_argument("--pair", default="")
            r.add_argument("--guess", default="")
            r.add_argument("--labels", default="final", help="final, or one annotator id")
            r.add_argument("--actuation", default="", help="actuation rows (README) for the Table 1 Ready column")
        else:
            r.add_argument("--actuation", required=True, help="actuation rows (README)")
            r.add_argument("--no-gif", default="", help="parts without a measured motion (README)")
            r.add_argument("--no-gif-as-insufficient", action="store_true", help="count those as an insufficient range")
            r.add_argument(
                "--methods",
                nargs="*",
                default=[],
                help="default: --table1-method, then the external methods of Table 1",
            )
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    {"agreement": cmd_agreement, "report": cmd_report, "ready": cmd_ready, "per-input": cmd_per_input}[a.cmd](a)


if __name__ == "__main__":
    main()
