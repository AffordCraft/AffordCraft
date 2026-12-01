"""Analysis of the structure comparison: per object the selector's first choice and retrieval order's first choice,
their structure against the object's own, exact McNemar tests paired by object, secondary metrics and descriptions.

First choices. Category-only instructions: S = first_construction of the search (the first candidate in batch order
that passes the selector's eligibility); T = first entry of the retrieval pool. Part-named instructions, both with task
verification: Sv = first_construction of the run with variant full; Tv = first pooled entry meeting the requirement
(retrieval order + verification). Both without verification: Su = first attempt that passes the selector's eligibility
(the first attempt the selector did not reject, or, where the full run found no pooled entry with the named part, the
first_construction of the run without verification); Tu = first pooled entry. Reworded part instructions (variant full;
task verification reads nothing from them, asserted): S = first attempt not rejected by the selector (asserted equal to
first_construction), T = first pooled entry.
A missing first choice (grounding failed, the selector accepted no candidate, nothing meets the requirement) never
matches and never has the named part.
Metrics. Primary: the {door, drawer, lid} x {revolute, prismatic} counts of the first choice equal the object's
(ddl_exact) with category-only instructions; the full signature with 'other' parts (buttons, knobs, wheels ...) is
secondary (exact); has_named_part: the first choice has a part of the named class with the object's joint type for it
(main-part count >= 1).
Modes
  rows: per-object rows (analysis/results/structure_study/first_choice.jsonl) from the run folders of
    select_first_choice.py (--category, --part, --part-unverified) and the catalog.
  reworded-rows: per-object rows (first_choice_reworded.jsonl) from the run folders or record files of the reworded
    inputs (--runs, comma-separated) and the catalog.
  summary: every comparison from the two row files and the object list; no catalog is needed, since each row carries the
    catalog category and structure signature of its first choices ('entries'). Prints the table of the paper and writes
    the full results with --out.
usage: analyze.py rows --category DIR --part DIR --part-unverified DIR --out first_choice.jsonl [--objects O] [--catalog C]
       analyze.py reworded-rows --runs DIR[,DIR..] --out first_choice_reworded.jsonl [--objects O] [--rewordings R]
           [--catalog C]
       analyze.py summary [--rows F] [--reworded-rows F] [--objects O] [--rewordings R] [--out results.json]"""

import argparse, collections, json, math, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
sys.path.insert(0, str(HERE))
from structure import KEYS, ddl, signature  # noqa: E402

STOP = "stopped_at_first_construction"
NO_POOLED_PART = "required_mechanism_not_in_candidate_pool"
INPUT_PREFIX = "object_"
REWORDED_PREFIX = "reworded_"
RESULTS = REPOSITORY / "analysis" / "results" / "structure_study"
INPUTS = REPOSITORY / "data" / "inputs"
DDL_KEYS = [k for k in KEYS if not k.startswith("other:")]
CATALOG = {}  # catalog entries by id (rows modes)
SIG = {}  # structure signature by entry id: from the catalog (rows modes) or from the rows' entries (summary)
CATEGORY = {}  # catalog category by entry id, likewise


# ---------------------------------------------------------------- statistics
def mcnemar(x, y):
    """exact two-sided McNemar on paired booleans: (b = x only, c = y only, p)"""
    b = sum(1 for u, v in zip(x, y) if u and not v)
    c = sum(1 for u, v in zip(x, y) if v and not u)
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return b, c, p


def sign_test(d):
    """exact two-sided sign test on paired differences (ties dropped): (n negative, n positive, p)"""
    neg = sum(1 for v in d if v < 0)
    pos = sum(1 for v in d if v > 0)
    n = neg + pos
    if n == 0:
        return neg, pos, 1.0
    k = min(neg, pos)
    return neg, pos, min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


# ---------------------------------------------------------------- entries
def sig(c):
    if c not in SIG:
        SIG[c] = signature(CATALOG[c])
    return SIG[c]


def category(c):
    if c not in CATEGORY:
        CATEGORY[c] = CATALOG[c].get("category")
    return CATEGORY[c]


def entries_of(row, keys):
    """catalog category and structure signature of every first choice named in the row"""
    picks = dict.fromkeys(row.get(k) for k in keys)
    return {c: dict(category=category(c), signature=sig(c)) for c in picks if c is not None}


def register(rows):
    for r in rows:
        for c, e in (r.get("entries") or {}).items():
            assert SIG.setdefault(c, e["signature"]) == e["signature"], ("signature differs between rows", c)
            assert CATEGORY.setdefault(c, e["category"]) == e["category"], ("category differs between rows", c)


def vec(s):
    return [s.get(k, 0) for k in KEYS]


def l1(c, g):
    return None if c is None else sum(abs(u - v) for u, v in zip(vec(sig(c)), vec(g)))


def l1_ddl(c, g):
    return None if c is None else sum(abs(sig(c).get(k, 0) - g.get(k, 0)) for k in DDL_KEYS)


def exact(c, g):
    return c is not None and sig(c) == g


def ddl_exact(c, g):
    return c is not None and ddl(sig(c)) == ddl(g)


def set_match(c, g):
    return c is not None and set(sig(c)) == set(g)


def has_part(c, key):
    return c is not None and sig(c).get(key, 0) >= 1


# ---------------------------------------------------------------- records -> rows
def pool(r):
    return [c["candidate_id"] for c in (r or {}).get("ordered_candidate_pool") or []]


def first_construction(r):
    return (r or {}).get("first_construction") if (r or {}).get("failure_reason") == STOP else None


def first_eligible(r):
    for x in (r or {}).get("attempts") or []:
        if x.get("status") != "semantic_rejection":
            return x["candidate_id"]
    return None


def load_run(folder):
    """records of one run folder by input id ({} when the folder has none)"""
    p = Path(folder) / "per_input.jsonl" if folder else None
    return {json.loads(l)["input_id"]: json.loads(l) for l in open(p)} if p and p.exists() else {}


def load_records(paths):
    """records of several run folders or record files by input id; an input may appear only once"""
    d = {}
    for p in paths:
        p = Path(p)
        if p.is_dir():
            p = p / "per_input.jsonl"
        for l in open(p):
            r = json.loads(l)
            assert r["input_id"] not in d, ("duplicate record", r["input_id"])
            d[r["input_id"]] = r
    return d


def object_rows(O, CAT, PF, PW, policy):
    """rows of the category-only and part-named instructions: CAT = category-only records (variant full), PF = part
    records (variant full), PW = part records without task verification"""
    from affordcraft.mechanism import satisfies

    rows = []
    for o in O:
        i = INPUT_PREFIX + o["cid"]
        g = o["signature"]
        rc, rp = CAT.get(i), PF.get(i)
        mp = o["main_part"]
        key = f"{mp['part_class']}:{mp['motion']}"
        row = dict(
            cid=o["cid"],
            category=o["category"],
            gt_signature=g,
            main_part=key,
            done_cat=rc is not None,
            done_part=rp is not None,
        )
        if rc is not None:
            P = pool(rc)
            row.update(
                S=first_construction(rc),
                T=P[0] if P else None,
                cat_reason=rc.get("failure_reason"),
                cat_pool=len(P),
                cat_ceiling=any(sig(c) == g for c in P),
                cat_ceiling_ddl=any(ddl(sig(c)) == ddl(g) for c in P),
                S_rank=(P.index(first_construction(rc)) + 1) if first_construction(rc) in P else None,
            )
        if rp is not None:
            P = pool(rp)
            req = rp.get("task_requirement")
            Tv = None
            for c in P:
                if req is None or satisfies(CATALOG[c], req, policy)[0]:
                    Tv = c
                    break
            Su = first_eligible(rp) if rp.get("failure_reason") != NO_POOLED_PART else first_construction(PW.get(i))
            row.update(
                Sv=first_construction(rp),
                Tv=Tv,
                Su=Su,
                Tu=P[0] if P else None,
                part_reason=rp.get("failure_reason"),
                part_pool=len(P),
                wtv_used=rp.get("failure_reason") == NO_POOLED_PART,
                wtv_present=i in PW,
            )
        row["entries"] = entries_of(row, ("S", "T", "Sv", "Tv", "Su", "Tu"))
        rows.append(row)
    return rows


def reworded_rows(O, REC, assign):
    """rows of the reworded part instructions (records of variant full; assign = rows of the rewordings file)"""
    from affordcraft.mechanism import words

    checks = collections.Counter()
    rows = []
    for o in O:
        i = REWORDED_PREFIX + o["cid"]
        r = REC.get(i)
        mp = o["main_part"]
        key = f"{mp['part_class']}:{mp['motion']}"
        g = o["signature"]
        row = dict(cid=o["cid"], category=o["category"], gt_signature=g, main_part=key, done=r is not None)
        if r is not None:
            P = pool(r)
            gr = r.get("grounding") or {}
            loc = bool(gr.get("localized"))
            S = first_eligible(r)
            if loc:
                assert r.get("task_requirement") is None, ("task requirement read", i, r.get("task_requirement"))
                checks["task_requirement_none"] += 1
            assert S == first_construction(r), ("first eligible != first construction", i, S, first_construction(r))
            checks["first_eligible_is_first_construction"] += 1
            op = str(gr.get("operated_part") or "")
            rank_calls = sum(
                1
                for t in r.get("phase_timings") or []
                if t.get("phase") == "multimodal_ranking" and t.get("timing_status") == "measured_runtime"
            )
            row.update(
                S=S,
                T=P[0] if P else None,
                reason=r.get("failure_reason"),
                pool=len(P),
                localized=loc,
                S_rank=(P.index(S) + 1) if S in P else None,
                operated_part=gr.get("operated_part"),
                op_names_class=mp["part_class"] in set(words(op)),
                rank_calls=rank_calls,
                normalized=bool(r.get("selector_normalizations")),
                template=assign.get(o["cid"], {}).get("template"),
                seconds=r.get("total_wall_seconds"),
            )
        row["entries"] = entries_of(row, ("S", "T"))
        rows.append(row)
    return rows, dict(checks)


# ---------------------------------------------------------------- comparisons
def block(rows, s, t, label, part=False):
    """paired comparison of the first choices s and t over the rows that have both"""
    R_ = [r for r in rows if (s in r and t in r)]
    G = [r["gt_signature"] for r in R_]
    S = [r[s] for r in R_]
    T = [r[t] for r in R_]
    K = [r["main_part"] for r in R_]
    res = dict(label=label, n=len(R_), missing_S=sum(x is None for x in S), missing_T=sum(x is None for x in T))
    if part:
        xs = [has_part(c, k) for c, k in zip(S, K)]
        ys = [has_part(c, k) for c, k in zip(T, K)]
        b, c, p = mcnemar(xs, ys)
        res["has_named_part"] = dict(
            S=sum(xs), T=sum(ys), S_only=b, T_only=c, p=p, S_ci=wilson(sum(xs), len(R_)), T_ci=wilson(sum(ys), len(R_))
        )
    for name, f in (("ddl_exact", ddl_exact), ("exact", exact), ("class_set", set_match)):
        xs = [f(c, g) for c, g in zip(S, G)]
        ys = [f(c, g) for c, g in zip(T, G)]
        b, c, p = mcnemar(xs, ys)
        res[name] = dict(S=sum(xs), T=sum(ys), S_only=b, T_only=c, p=p)
    for name, dist in (("l1_ddl", l1_ddl), ("l1", l1)):
        d = [(dist(cs, g) - dist(ct, g)) for cs, ct, g in zip(S, T, G) if cs is not None and ct is not None]
        neg, pos, p = sign_test(d)
        LS = [dist(c, g) for c, g in zip(S, G) if c is not None]
        LT = [dist(c, g) for c, g in zip(T, G) if c is not None]
        res[name] = dict(
            mean_S=round(sum(LS) / len(LS), 3) if LS else None,
            mean_T=round(sum(LT) / len(LT), 3) if LT else None,
            pairs=len(d),
            S_closer=neg,
            T_closer=pos,
            ties=len(d) - neg - pos,
            p=p,
        )
    same = sum(1 for x, y in zip(S, T) if x is not None and x == y)
    res["same_entry"] = dict(n=same, of=len(R_), rate=round(same / len(R_), 4) if R_ else None)
    metrics = [("ddl_exact", lambda c, g, k: ddl_exact(c, g)), ("exact", lambda c, g, k: exact(c, g))]
    if part:
        metrics.append(("has_named_part", lambda c, g, k: has_part(c, k)))
    # objects whose two first choices are different entries (both present): which of the two is right
    diff = [(cs, ct, g, k) for cs, ct, g, k in zip(S, T, G, K) if cs is not None and ct is not None and cs != ct]
    res["differ"] = dict(
        n=len(diff),
        one_missing=sum(1 for cs, ct in zip(S, T) if (cs is None) != (ct is None)),
        **{
            name: dict(
                both=sum(1 for cs, ct, g, k in diff if f(cs, g, k) and f(ct, g, k)),
                S_only=sum(1 for cs, ct, g, k in diff if f(cs, g, k) and not f(ct, g, k)),
                T_only=sum(1 for cs, ct, g, k in diff if f(ct, g, k) and not f(cs, g, k)),
                neither=sum(1 for cs, ct, g, k in diff if not f(cs, g, k) and not f(ct, g, k)),
            )
            for name, f in metrics
        },
    )
    # sensitivity: objects where both first choices exist
    both = [(cs, ct, g, k) for cs, ct, g, k in zip(S, T, G, K) if cs is not None and ct is not None]
    for name, f in metrics:
        xs = [f(cs, g, k) for cs, ct, g, k in both]
        ys = [f(ct, g, k) for cs, ct, g, k in both]
        b, c, p = mcnemar(xs, ys)
        res[name + "_both_picks"] = dict(n=len(both), S=sum(xs), T=sum(ys), S_only=b, T_only=c, p=p)
    return res


def desc(R_, s, t):
    """named-part comparison of a subset"""
    h = block(R_, s, t, "", part=True)["has_named_part"]
    return dict(n=len(R_), S=h["S"], T=h["T"], S_only=h["S_only"], T_only=h["T_only"], p=h["p"])


def discordant_by_category(rows, s, t):
    """objects where exactly one first choice matches the object's door/drawer/lid structure, by category"""

    def ok(r, k):
        return ddl_exact(r.get(k), r["gt_signature"])

    so = collections.Counter(r["category"] for r in rows if s in r and ok(r, s) and not ok(r, t))
    to = collections.Counter(r["category"] for r in rows if s in r and ok(r, t) and not ok(r, s))
    return dict(selector_only=dict(so.most_common()), retrieval_only=dict(to.most_common()))


def named_part_discordant(rows, s, t):
    """objects where exactly one of the two first choices (both present) has the named part: per main part the side
    without it, how many of those first choices have the named class with the other joint type, their categories, and
    the objects"""
    out = {}
    listing = []
    for r in rows:
        cs, ct = r.get(s), r.get(t)
        if cs is None or ct is None:
            continue
        hs, ht = has_part(cs, r["main_part"]), has_part(ct, r["main_part"])
        if hs == ht:
            continue
        side, lacking = ("retrieval", ct) if hs else ("selector", cs)
        cls, motion = r["main_part"].split(":")
        other = f"{cls}:{'prismatic' if motion == 'revolute' else 'revolute'}"
        k = out.setdefault(
            r["main_part"],
            dict(
                selector_without=0,
                retrieval_without=0,
                without_has_other_joint_type=0,
                selector_without_categories=collections.Counter(),
                retrieval_without_categories=collections.Counter(),
            ),
        )
        k[side + "_without"] += 1
        k[side + "_without_categories"][r["category"]] += 1
        k["without_has_other_joint_type"] += sig(lacking).get(other, 0) >= 1
        listing.append(
            dict(
                cid=r["cid"],
                category=r["category"],
                main_part=r["main_part"],
                gt_signature=r["gt_signature"],
                selector=dict(entry=cs, signature=sig(cs)),
                retrieval=dict(entry=ct, signature=sig(ct)),
            )
        )
    return dict(by_main_part=dict(sorted(out.items())), objects=listing)


PART_CONDITIONS = (
    ("part_named_unverified", "Su", "Tu"),
    ("part_named_verified", "Sv", "Tv"),
    ("part_reworded", "S", "T"),
)


def summarize(rows, rw_rows, O, RW):
    """all comparisons; rows / rw_rows may be empty"""
    register(rows)
    register(rw_rows)
    OB = {o["cid"]: o for o in O}
    res = dict(objects=len(O))
    subsets = {}
    if rows:
        cat_rows = [r for r in rows if r["done_cat"]]
        part_rows = [r for r in rows if r["done_part"]]
        subsets.update(part_named_unverified=part_rows, part_named_verified=part_rows)
        res.update(
            done_category=len(cat_rows),
            done_part=len(part_rows),
            category_only=block(cat_rows, "S", "T", "category-only instruction: selector first vs retrieval first"),
            part_named_unverified=block(
                part_rows, "Su", "Tu", "part instruction, both without task verification", True
            ),
            part_named_verified=block(part_rows, "Sv", "Tv", "part instruction, both with task verification", True),
        )
        by = collections.defaultdict(list)
        for r in cat_rows:
            by[r["category"]].append(r)

        def lib_rate(v, key):
            return round(sum(OB[r["cid"]][key] / OB[r["cid"]]["category_left"] for r in v) / len(v), 4)

        res["per_category"] = {
            k: dict(
                n=len(v),
                S_ddl=sum(ddl_exact(r["S"], r["gt_signature"]) for r in v),
                T_ddl=sum(ddl_exact(r["T"], r["gt_signature"]) for r in v),
                S_exact=sum(exact(r["S"], r["gt_signature"]) for r in v),
                T_exact=sum(exact(r["T"], r["gt_signature"]) for r in v),
                same_entry=sum(1 for r in v if r["S"] is not None and r["S"] == r["T"]),
                # category ceilings: share of the category library left after the removal with the object's structure
                # (mean over the objects), and objects whose 20-candidate pool holds such an entry
                library_share_ddl=lib_rate(v, "same_ddl_left"),
                library_share_full=lib_rate(v, "same_signature_left"),
                pool_has_ddl=sum(r["cat_ceiling_ddl"] for r in v if "cat_ceiling_ddl" in r),
                pool_has_full=sum(r["cat_ceiling"] for r in v if "cat_ceiling" in r),
            )
            for k, v in sorted(by.items())
        }
        ranks = [r.get("S_rank") for r in cat_rows if r.get("S_rank") is not None]
        res["describe"] = dict(
            cat_reasons=collections.Counter(r["cat_reason"] for r in cat_rows),
            part_reasons=collections.Counter(r["part_reason"] for r in part_rows),
            S_rank=collections.Counter(r.get("S_rank") for r in cat_rows),
            S_within_first_five=dict(n=sum(x <= 5 for x in ranks), of=len(ranks)),
            S_outside_category=sum(1 for r in cat_rows if r["S"] and category(r["S"]) != r["category"]),
            T_outside_category=sum(1 for r in cat_rows if r["T"] and category(r["T"]) != r["category"]),
            ceiling_exact=sum(r.get("cat_ceiling", False) for r in cat_rows),
            ceiling_ddl=sum(r.get("cat_ceiling_ddl", False) for r in cat_rows),
            wtv_needed=sum(r.get("wtv_used", False) for r in part_rows),
            wtv_missing=sum(1 for r in part_rows if r.get("wtv_used") and not r.get("wtv_present")),
        )
        res["discordant_by_category"] = {
            "category_only": discordant_by_category(cat_rows, "S", "T"),
            "part_named_unverified": discordant_by_category(part_rows, "Su", "Tu"),
            "part_named_verified": discordant_by_category(part_rows, "Sv", "Tv"),
        }
    if rw_rows:
        done = [r for r in rw_rows if r["done"]]
        subsets["part_reworded"] = done
        res.update(
            done_reworded=len(done),
            part_reworded=block(done, "S", "T", "reworded part instruction, both without task verification", True),
            part_reworded_without_door_category=block(
                [r for r in done if r["category"] != "Door"],
                "S",
                "T",
                "reworded, objects outside the Door category",
                True,
            ),
        )
        if RW.get("templates"):
            res["by_rewording"] = {
                f"{k} #{j}": dict(
                    phrase=RW["templates"][k]["phrases"][j],
                    **desc([r for r in done if r["main_part"] == k and r["template"] == j], "S", "T"),
                )
                for k, j in sorted({(r["main_part"], r["template"]) for r in done})
            }
        loc = [r for r in done if r.get("localized")]
        res["part_reworded_grounding"] = dict(
            localized=len(loc),
            not_localized=len(done) - len(loc),
            op_names_class=sum(r["op_names_class"] for r in loc),
            op_names_class_by_key={
                k: [
                    sum(r["op_names_class"] for r in loc if r["main_part"] == k),
                    sum(1 for r in loc if r["main_part"] == k),
                ]
                for k in sorted({r["main_part"] for r in loc})
            },
            primary_when_op_names_class=desc([r for r in loc if r["op_names_class"]], "S", "T"),
            primary_when_not=desc([r for r in loc if not r["op_names_class"]], "S", "T"),
        )
        res["part_reworded_selector"] = dict(
            rank_calls_per_localized=round(sum(r["rank_calls"] for r in loc) / len(loc), 3) if loc else None,
            rank_calls_max=max((r["rank_calls"] for r in loc), default=None),
            reasons=collections.Counter(r["reason"] for r in done),
            S_rank=collections.Counter(r.get("S_rank") for r in done),
            normalized=sum(r.get("normalized", False) for r in done),
            S_outside_category=sum(1 for r in done if r.get("S") and category(r["S"]) != r["category"]),
            T_outside_category=sum(1 for r in done if r.get("T") and category(r["T"]) != r["category"]),
            seconds_mean=round(sum(r["seconds"] or 0 for r in done) / len(done), 1) if done else None,
        )
    res["by_main_part"] = {
        name: {
            k: desc([r for r in subsets[name] if r["main_part"] == k], s, t)
            for k in sorted({r["main_part"] for r in subsets[name]})
        }
        for name, s, t in PART_CONDITIONS
        if name in subsets
    }
    res["named_part_discordant"] = {
        name: named_part_discordant(subsets[name], s, t) for name, s, t in PART_CONDITIONS if name in subsets
    }
    # expected structure match of a random entry of the object's category after the removal (mean over the objects)
    sh = [o["same_ddl_left"] / o["category_left"] for o in O]
    sf = [o["same_signature_left"] / o["category_left"] for o in O]
    res["library_share"] = dict(
        structure=round(sum(sh) / len(sh), 4) if O else None,
        full_signature=round(sum(sf) / len(sf), 4) if O else None,
        objects=len(sh),
    )
    res["named_part_class"] = dict(collections.Counter(o["main_part"]["part_class"] for o in O))
    return res


def fmt_p(p):
    if p < 0.001:
        return "<0.001"
    s = f"{p:.2g}"
    return s if "." in s or "e" in s else s + ".0"


def table(res):
    """the table of the paper (structure = door/drawer/lid counts with joint types) and the numbers of its text"""

    def pct(x, n):
        return f"{x} ({100 * x / n:.1f} %)" if n else "-"

    L = [
        f"{'Instructions':<33}{'Same':>6}  {'Structure: selector':>21} {'retrieval':>15} {'p':>7}  "
        f"{'Named part: selector':>22} {'retrieval':>15} {'p':>7}   missing first choices"
    ]
    for key, label in (
        ("category_only", "Category only"),
        ("part_named_unverified", "Part named, verification off"),
        ("part_named_verified", "Part named, verification on"),
        ("part_reworded", "Part reworded, verification off"),
    ):
        if key not in res:
            continue
        b = res[key]
        n = b["n"]
        st = b["ddl_exact"]
        h = b.get("has_named_part")
        named = (
            f"{pct(h['S'], n):>22} {pct(h['T'], n):>15} {fmt_p(h['p']):>7}" if h else f"{'--':>22} {'--':>15} {'--':>7}"
        )
        L.append(
            f"{label:<33}{b['same_entry']['n']:>6}  {pct(st['S'], n):>21} {pct(st['T'], n):>15} {fmt_p(st['p']):>7}  "
            f"{named}   {b['missing_S']} / {b['missing_T']} of {n}"
        )
    for key in ("category_only", "part_named_unverified", "part_named_verified", "part_reworded"):
        if key in res:
            b = res[key]
            line = f"{key}: structure discordant {b['ddl_exact']['S_only']} vs {b['ddl_exact']['T_only']}"
            if "has_named_part" in b:
                line += f"; named part discordant {b['has_named_part']['S_only']} vs {b['has_named_part']['T_only']}"
            L.append(line + f"; same entry {pct(b['same_entry']['n'], b['same_entry']['of'])}")
    if "describe" in res:
        w = res["describe"]["S_within_first_five"]
        L.append(
            f"category only: the selector's first choice is among the first five retrieved for {w['n']} of {w['of']}"
        )
    if "part_reworded_without_door_category" in res:
        a, b = res["part_reworded"]["has_named_part"], res["part_reworded_without_door_category"]["has_named_part"]
        L.append(
            f"part reworded: named-part discordant objects in the Door category: "
            f"{a['S_only'] + a['T_only'] - b['S_only'] - b['T_only']} of {a['S_only'] + a['T_only']}"
        )
    for name, d in res.get("named_part_discordant", {}).items():
        for k, v in d["by_main_part"].items():
            L.append(
                f"{name}, {k}: selector without the named part {v['selector_without']} "
                f"{dict(v['selector_without_categories'])}, retrieval without it {v['retrieval_without']}; "
                f"of these, with the other joint type {v['without_has_other_joint_type']}"
            )
    ls = res["library_share"]
    if ls["structure"] is not None:
        L.append(
            f"random entry of the object's category after the removal has its structure: {100 * ls['structure']:.1f} % "
            f"(full signature {100 * ls['full_signature']:.1f} %), mean over {ls['objects']} objects"
        )
    L.append(f"named part classes: {res['named_part_class']}")
    return "\n".join(L)


def read_rows(p):
    return [json.loads(l) for l in open(p)] if p else []


def write_rows(p, rows, **kw):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes("".join(json.dumps(r, **kw) + "\n" for r in rows).encode())


def main():
    A = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = A.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("rows")
    r.add_argument("--category", required=True, help="run folder of the category-only inputs (variant full)")
    r.add_argument("--part", required=True, help="run folder of the part inputs (variant full)")
    r.add_argument("--part-unverified", default="", help="run folder of variant without_task_verification")
    r.add_argument("--objects", default=str(INPUTS / "structure_objects_565.json"))
    r.add_argument("--catalog", default=None)
    r.add_argument("--out", required=True)
    w = sub.add_parser("reworded-rows")
    w.add_argument("--runs", required=True, help="comma-separated run folders or per_input.jsonl files")
    w.add_argument("--objects", default=str(INPUTS / "structure_objects_565.json"))
    w.add_argument("--rewordings", default=str(INPUTS / "structure_rewordings.json"))
    w.add_argument("--catalog", default=None)
    w.add_argument("--out", required=True)
    s = sub.add_parser("summary")
    s.add_argument("--rows", default=str(RESULTS / "first_choice.jsonl"), help="'' to leave out")
    s.add_argument("--reworded-rows", default=str(RESULTS / "first_choice_reworded.jsonl"), help="'' to leave out")
    s.add_argument("--objects", default=str(INPUTS / "structure_objects_565.json"))
    s.add_argument("--rewordings", default=str(INPUTS / "structure_rewordings.json"))
    s.add_argument("--out", default="", help="full results (JSON)")
    a = A.parse_args()
    O = json.load(open(a.objects))["objects"]
    if a.mode in ("rows", "reworded-rows"):
        sys.path.insert(0, str(REPOSITORY))
        from affordcraft import paths
        from affordcraft.contracts import ConstructionPolicy

        CATALOG.update(
            {str(e["candidate_id"]): e for e in json.load(open(a.catalog or paths.catalog_path()))["entries"]}
        )
        if a.mode == "rows":
            CAT, PF, PW = load_run(a.category), load_run(a.part), load_run(a.part_unverified)
            rows = object_rows(O, CAT, PF, PW, ConstructionPolicy(selection_checks=True))
            write_rows(a.out, rows)
            info = dict(category=len(CAT), part=len(PF), part_unverified=len(PW))
        else:
            assign = {x["cid"]: x for x in json.load(open(a.rewordings)).get("rows", [])}
            REC = load_records(a.runs.split(","))
            rows, checks = reworded_rows(O, REC, assign)
            write_rows(a.out, rows, default=str)
            info = dict(records=len(REC), checks=checks)
        print(json.dumps(dict(objects=len(O), rows=len(rows), **info)))
        return
    rows, rw = read_rows(a.rows), read_rows(a.reworded_rows)
    RW = json.load(open(a.rewordings)) if a.rewordings else {}
    res = summarize(rows, rw, O, RW)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(table(res))


if __name__ == "__main__":
    main()
