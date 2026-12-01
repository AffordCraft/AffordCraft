"""Held-out-object study, CPU part: choose the held-out objects, build them at a metric size, and build the random
same-category library entries.

Held-out objects: PartNet-Mobility entries with a door or drawer, outside the development entries and outside every library entry
the method delivered in any campaign (the pool of pass_assets.json), in hash order sha256('L-gt:'+cid) within a category quota.
Metric size of an object: the median over the main campaign of the selector's confident (>=0.65) size estimates for that
category, times a fixed log-uniform factor in [0.8,1.25] drawn from sha256('L-size:'+cid). An object is kept when the part rule
of task_rules.py finds a task on it (door: vertical hinge; drawer: horizontal slide); the object fixes the workcell scale f for
every source of that object.
Random entries: per object, two entries of the same catalog category that carry the same mechanism (PartNet door or drawer
semantics), outside the object's near-duplicates (retrieval-index preview similarity > 0.9, the set the method's library also
loses) and same-mesh entries, sha256('L-rand:'+gt+':'+cid) order, built at the category median size; the first one also at the
library's default units (what an ordinary import gives; the library has no metric size). gt.json records each object's
near-duplicates at 0.9 and 0.8.
All builds use the method's builder (scripts/materialize_asset.py) with the same request fields as RuntimeBackend.build; no
physics gate here. Builds run through builder_runs.py: a build waits until the machine is calm; --retry-overloaded random|all
builds again every failed random-entry build (random) or every failed build including the object candidates (all) whose failure
does not count (a missing source mesh always counts), so the selection and the draws follow the same rules with failures that
are properties of the entry only; with all, every such candidate is built again first, whether or not the selection reaches it.
The size prior comes from <out_dir>/gt.json when it exists, else from --campaign-records. Re-entrant: finished builds are reused.
Second set (--candidate-list from second_set_candidates.py): the objects come from that list (in sha256('L-gt:'+cid) order,
without the entries the first set tried and the near-duplicates and same-mesh entries of its objects); quota, set size and size
prior from the list. First pass: per category, in list order, until the quota, 3 x quota tried, or the list ends. Then, while
fewer than the set size: the shortfall is added to the quotas one unit at a time, StorageFurniture, Table, Refrigerator in a
continuing cycle (a category whose list has ended is skipped), and those three categories continue where they stopped, with
3 x the new quota as the limit; never more than the set size. gt.json records the rounds (key second_set).
usage (runtime python): select_objects.py <out_dir> [--quota StorageFurniture:7,...] [--workers 2] [--retry-overloaded none|random|all]
       [--candidate-list list.json] [--campaign-records per_case.jsonl] [--serial-first-pass]"""

import argparse, hashlib, json, math, os, statistics, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "unseen_assets")]
from study_paths import REPO, ROOT, PROJECT_ROOT, CATALOG, PARTNET as D, RUNTIME_PYTHON as PYV

PROJECT = str(PROJECT_ROOT)
sys.path.insert(0, str(REPO))
A = argparse.ArgumentParser()
A.add_argument("out")
A.add_argument("--quota", default="StorageFurniture:7,Table:3,Refrigerator:2,Microwave:3,WashingMachine:1")
A.add_argument("--pool", default=str(ROOT / "pools/pass_assets.json"))
A.add_argument("--gt-candidates", default=str(ROOT / "pools/gt_candidates.json"))
A.add_argument("--workers", type=int, default=2)
A.add_argument("--spare", type=int, default=3)
A.add_argument("--random-draws", type=int, default=2)
A.add_argument("--budget-seconds", type=float, default=2000.0)
A.add_argument("--retry-overloaded", default="none", choices=["none", "random", "all"])
A.add_argument("--candidate-list", default="", help="second set: the candidate list of second_set_candidates.py")
A.add_argument(
    "--campaign-records",
    default="",
    help="per-case records of the main campaign (size prior when out_dir/gt.json has none)",
)
A.add_argument(
    "--serial-first-pass", action="store_true", help="fill the categories of the first pass one after another"
)
a = A.parse_args()
out = Path(a.out).resolve()
out.mkdir(parents=True, exist_ok=True)
from task_rules import DEV, articulated_task, C, E
from near_duplicates import near_dups, sim, mesh_dups
import builder_runs as builds
from usd_describe import describe
from affordcraft.build import source_installation_evidence, parser
from affordcraft.contracts import SupportContract


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def unit(s):
    return int(h(s)[:12], 16) / 16**12


catalog = {str(e["candidate_id"]): e for e in json.load(open(CATALOG))["entries"]}
pool = set(json.load(open(a.pool)))
gtc = json.load(open(a.gt_candidates))
quota = {k: int(v) for k, v in (x.split(":") for x in a.quota.split(","))}
CL = json.load(open(a.candidate_list)) if a.candidate_list else None
if CL:
    quota = {k: int(v) for k, v in CL["quota"].items()}
    NSET = int(CL["n_new_gts"])  # candidate list: quota of the first pass
old = json.loads((out / "gt.json").read_text()) if (out / "gt.json").exists() else {}
if CL:
    median = {
        k: float(v) for k, v in CL["size_prior"].items() if k in quota
    }  # the prior of the first set (its gt.json)
    print(
        json.dumps(dict(size_prior_from=a.candidate_list, median={k: round(v, 3) for k, v in median.items()})),
        flush=True,
    )
elif old.get("size_prior"):
    # the prior of the first selection: same numbers wherever this runs
    median = {k: float(v) for k, v in old["size_prior"].items() if k in quota}
    print(
        json.dumps(dict(size_prior_from=str(out / "gt.json"), median={k: round(v, 3) for k, v in median.items()})),
        flush=True,
    )
else:
    # category size prior: the selector's confident size estimates in the main campaign
    sizes = {}
    for l in open(a.campaign_records):
        r = json.loads(l)
        g = r.get("grounding") or {}
        s = g.get("size_m")
        c = g.get("size_confidence")
        if (
            isinstance(s, list)
            and len(s) == 3
            and isinstance(c, (int, float))
            and c >= 0.65
            and all(isinstance(v, (int, float)) and 0.01 <= v <= 20 for v in s)
        ):
            sizes.setdefault(g.get("category_for_retrieval"), []).append(max(s))
    median = {k: statistics.median(sizes[k]) for k in quota if len(sizes.get(k, [])) >= 3}
    print(
        json.dumps(
            dict(
                size_prior={
                    k: dict(median=round(median.get(k, float("nan")), 3), n=len(sizes.get(k, []))) for k in quota
                }
            )
        ),
        flush=True,
    )
missing = [k for k in quota if k not in median]
if missing:
    raise SystemExit("no size prior for " + ",".join(missing))
_parser = parser(PROJECT)[0]


def request(name, cid, max_dim):
    cand = dict(catalog[cid], retrieval_score=None)
    metadata = {}
    declared = {}
    ev = source_installation_evidence(Path(PROJECT), cand, _parser)
    if ev is not None:
        declared.update(role="mounted", evidence=[ev])
        metadata["affordcraft_support"] = declared
    meta = SupportContract.from_task_metadata(metadata).task_metadata()
    cat = catalog[cid].get("category")
    g = (
        dict(
            category=cat,
            category_for_retrieval=cat,
            size_m=[max_dim] * 3,
            size_confidence=1.0,
            size_source="heldout_fixed_metric_size",
        )
        if max_dim
        else dict(
            category=cat,
            category_for_retrieval=cat,
            size_m=None,
            size_confidence=0.0,
            size_source="library_default_units",
        )
    )
    return dict(project=PROJECT, input_id=name, candidate=cand, grounding=g, task_metadata=meta, variant="full")


def build(name, cid, max_dim):
    folder = out / "builds" / name
    res = folder / "build_result.json"
    retry = a.retry_overloaded == "all" or (a.retry_overloaded == "random" and not name.startswith("gt_"))
    while True:
        # a failure that does not count (builder_runs.py) is set aside and built again, at most 3 times over every call
        # (builds.again); so is a folder an interrupted run left behind, a memory kill included. A build left without a counted
        # outcome stops the selection (builds.settle): a later candidate is decided only after every earlier one has one
        if builds.again(folder, retry):
            builds.set_aside(folder)
        if folder.exists():
            break
        req = out / "build_requests" / (name + ".json")
        req.parent.mkdir(parents=True, exist_ok=True)
        req.write_text(json.dumps(request(name, cid, max_dim)))
        log = out / "builds" / (name + ".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        # longer decomposition budget than the method's 500 s: GT and library-entry builds are references, not method outputs
        builds.wait_calm(lambda m: print(json.dumps(dict(build=name, wait=m)), flush=True))
        builds.run(req, folder, out / "geometry_cache", a.budget_seconds, log)
        if not builds.again(folder, retry):
            break
    builds.settle(folder, retry)
    r = json.loads(res.read_text()) if res.exists() else dict(exported=False, status="builder_process_failed")
    return dict(
        r,
        wall_s=(builds.record(folder) or {}).get("wall_s"),
        counts=builds.counts(folder),
        overloaded=builds.history(folder),
    )


def inventory(cid, usd):
    r = describe(usd)
    p = D / cid / "semantics.txt"
    r["semantics"] = [l.split() for l in p.read_text().strip().splitlines()] if p.exists() else None
    r["catalog_category"] = catalog[cid].get("category")
    return r


def task_of(cid, r, kinds, fixed=None):
    for kind in kinds:
        t, why = articulated_task(cid, r, kind, fixed_scale=fixed)
        if t is not None:
            return kind, t
    return None, None


PREF = {"Table": ["close_drawer", "close_door"], "StorageFurniture": None}
gts = []
log = []
cands = {}
for cat, n in quota.items():
    ids = [
        c
        for c, v in gtc.items()
        if v["category"] == cat
        and c not in DEV
        and c not in pool
        and c in catalog
        and (v["door_links"] or v["drawer_links"])
    ]
    cands[cat] = sorted(ids, key=lambda c: h("L-gt:" + c))[: n * a.spare]
    if (
        CL
    ):  # the candidate list: same filter, minus the tried entries and the near-duplicates / same-mesh entries of the first set
        cands[cat] = [x["cid"] for x in CL["candidates"][cat]]
        bad = [c for c in cands[cat] if c not in ids]
        if bad or cands[cat] != sorted(cands[cat], key=lambda c: h("L-gt:" + c)):
            raise SystemExit(f"candidate list of {cat} does not follow the rule: {bad[:5]}")
    print(json.dumps(dict(category=cat, eligible=len(ids), building=len(cands[cat]))), flush=True)


def size_of(cid, cat):
    return median[cat] * math.exp(math.log(0.8) + unit("L-size:" + cid) * (math.log(1.25) - math.log(0.8)))


if a.retry_overloaded == "all":
    # every candidate whose earlier build failed without counting is built again before the selection, whether or not the
    # selection reaches it, so that each one's earlier and new result can be reported
    redo = [
        (c, cat)
        for cat in quota
        for c in cands[cat]
        if (out / "builds" / ("gt_" + c)).exists() and not builds.counts(out / "builds" / ("gt_" + c))
    ]
    print(json.dumps(dict(gt_rebuild=[c for c, _ in redo])), flush=True)
    if redo:
        with ThreadPoolExecutor(min(a.workers, len(redo))) as ex:
            res = list(ex.map(lambda j: build("gt_" + j[0], j[0], size_of(j[0], j[1])), redo))
        for (c, cat), b in zip(redo, res):
            print(
                json.dumps(
                    dict(
                        gt_rebuilt=c,
                        category=cat,
                        exported=bool(b.get("exported")),
                        reason=None if b.get("exported") else str(b.get("reason") or b.get("status"))[:100],
                        counts=b.get("counts"),
                        wall_s=b.get("wall_s"),
                    )
                ),
                flush=True,
            )
ST = {cat: dict(i=0, turn=0, q=n) for cat, n in quota.items()}
RND = [0]
ilock = threading.Lock()


def fill(cat, G=None, L=None):
    # candidates in hash order; builds in batches of at most `workers`, never more than still needed; the first n usable are kept
    # (candidate list: at most 3 x the current quota tried, never more than NSET objects in all). G, L: the lists this call adds
    # objects and rejections to, gts and log unless given (the parallel first pass fills each category into its own lists)
    G = gts if G is None else G
    L = log if L is None else L
    own = 0 if G is gts else len(G)
    s = ST[cat]
    ids = cands[cat]
    n = s["q"]
    top = min(len(ids), 3 * n) if CL else len(ids)
    while sum(g["category"] == cat for g in G) < n and s["i"] < top and (not CL or len(gts) + own < NSET):
        need = n - sum(g["category"] == cat for g in G)
        if CL:
            need = min(need, NSET - len(gts) - own, top - s["i"])
        batch = ids[s["i"] : s["i"] + min(a.workers, need)]
        s["i"] += len(batch)
        turn = s["turn"]
        with ThreadPoolExecutor(len(batch)) as ex:
            res = list(ex.map(lambda c: build("gt_" + c, c, size_of(c, cat)), batch))
        for cid, b in zip(batch, res):
            if sum(g["category"] == cat for g in G) >= n:
                break
            size = size_of(cid, cat)
            if not b.get("exported"):
                L.append(
                    dict(
                        cid=cid,
                        category=cat,
                        rejected="build_failed",
                        reason=str(b.get("reason") or b.get("status"))[:160],
                        counts=b.get("counts"),
                        overloaded=b.get("overloaded"),
                    )
                )
                continue
            kinds = (
                PREF[cat]
                if PREF.get(cat)
                else (
                    ["close_door", "close_drawer"]
                    if (cat != "StorageFurniture" or turn % 2 == 0)
                    else ["close_drawer", "close_door"]
                )
            )
            with ilock:
                r = inventory(cid, b["usd"])
                kind, t = task_of(cid, r, kinds)
            if kind is None:
                L.append(dict(cid=cid, category=cat, rejected="no_task_under_part_rule"))
                continue
            p = t["part"]
            G.append(
                dict(
                    cid=cid,
                    category=cat,
                    fill_round=RND[0] if CL else None,
                    kind=kind,
                    max_dim_m=round(size, 4),
                    size_factor=round(size / median[cat], 4),
                    usd=b["usd"],
                    build_s=b.get("wall_s"),
                    uniform_scale=b.get("uniform_scale"),
                    overloaded=b.get("overloaded"),
                    f_workcell=round(t["scale"], 4),
                    joint=p["joint"],
                    part_width_m=round(p["width"], 4),
                    part_height_m=round(p["height"], 4),
                    front=[float(x) for x in p["front"]],
                    ext_m=[round(float(x), 4) for x in E(r["bounds_collision"])],
                )
            )
            (out / "inventory").mkdir(exist_ok=True)
            (out / "inventory" / f"gt_{cid}.json").write_text(json.dumps(r))
            turn += 1
            s["turn"] = turn
            own = 0 if G is gts else len(G)
            print(
                json.dumps(dict(gt=cid, category=cat, kind=kind, f=round(t["scale"], 3), build_s=b.get("wall_s"))),
                flush=True,
            )


CLREC = None
if CL and not a.serial_first_pass and sum(quota.values()) == NSET:
    # the first pass builds the categories at once. Each category tries its own list and keeps its own objects and rejections;
    # the cap of NSET cannot act in the first pass (the quotas sum to NSET and no category takes more than its quota), so no
    # category depends on another; the lists are joined in quota order, as the serial pass leaves them
    part = {cat: ([], []) for cat in quota}
    with ThreadPoolExecutor(len(quota)) as ex:
        list(ex.map(lambda c: fill(c, *part[c]), quota))
    for cat in quota:
        gts.extend(part[cat][0])
        log.extend(part[cat][1])
else:
    for cat in quota:
        fill(cat)
if CL:
    # shortfall: one unit at a time to StorageFurniture, Table, Refrigerator in a continuing cycle (lists that ended skipped)
    cyc = [c for c in ("StorageFurniture", "Table", "Refrigerator") if c in quota]
    ci = 0
    rounds = []

    def left(c):
        return ST[c]["i"] < len(cands[c])

    while len(gts) < NSET and any(left(c) for c in cyc):
        d = NSET - len(gts)
        add = {}
        while d > 0 and any(left(c) for c in cyc):
            c = cyc[ci % len(cyc)]
            ci += 1
            if not left(c):
                continue
            ST[c]["q"] += 1
            add[c] = add.get(c, 0) + 1
            d -= 1
        RND[0] += 1
        rounds.append(dict(round=RND[0], selected_before=len(gts), added=add, quota={c: ST[c]["q"] for c in quota}))
        for c in cyc:
            fill(c)
        rounds[-1]["selected_after"] = len(gts)
    CLREC = dict(
        list=a.candidate_list,
        list_sha256=hashlib.sha256(open(a.candidate_list, "rb").read()).hexdigest(),
        n=NSET,
        first_quota=quota,
        final_quota={c: ST[c]["q"] for c in quota},
        tried={c: ST[c]["i"] for c in quota},
        selected={c: sum(g["category"] == c for g in gts) for c in quota},
        rounds=rounds,
    )
    print(json.dumps(dict(candidate_list_selection=CLREC)), flush=True)
print(
    json.dumps(
        dict(
            selected=len(gts),
            by_kind={kk: sum(g["kind"] == kk for g in gts) for kk in ("close_door", "close_drawer")},
            rejected=log,
        )
    ),
    flush=True,
)
# random same-category entries with the same mechanism, at the category median size: the first --random-draws entries in
# sha256('L-rand:<gt>:<cid>') order, outside the object's near-duplicates and same-mesh entries, whose build succeeds; an
# entry whose build fails where the failure counts (builder_runs.py; e.g. a missing source mesh) is not a usable library entry and
# the next one is drawn, as for object candidates and control candidates; the skipped entries are listed in random_skipped;
# a failure that does not count and may not be retried (--retry-overloaded none) keeps its draw
order = {}
pos = {}
for g in gts:
    key = "door_links" if g["kind"] == "close_door" else "drawer_links"
    g["near_dup_090"] = near_dups(g["cid"], 0.9)
    g["near_dup_080"] = near_dups(g["cid"], 0.8)
    g["mesh_dups"] = mesh_dups(g["cid"])
    nd = set(g["near_dup_090"]) | set(g["mesh_dups"])
    ids = [
        c
        for c, v in gtc.items()
        if v["category"] == g["category"] and v[key] and c != g["cid"] and c not in nd and c not in DEV and c in catalog
    ]
    order[g["cid"]] = sorted(ids, key=lambda c: h(f"L-rand:{g['cid']}:{c}"))
    pos[g["cid"]] = 0
    g["random_pool"] = len(ids)
    g["random"] = []
    g["random_skipped"] = []
    g["random_builds"] = []


def rec(name, c, size, b):
    return dict(
        name=name,
        cid=c,
        size="category_median" if size else "library_default",
        exported=bool(b.get("exported")),
        usd=b.get("usd"),
        uniform_scale=b.get("uniform_scale"),
        reason=None if b.get("exported") else str(b.get("reason") or b.get("status"))[:160],
        build_s=b.get("wall_s"),
        counts=b.get("counts"),
        overloaded=b.get("overloaded"),
    )


while True:
    jobs = []
    for g in gts:
        for _ in range(a.random_draws - len(g["random"])):
            if pos[g["cid"]] >= len(order[g["cid"]]):
                break
            jobs.append((g, order[g["cid"]][pos[g["cid"]]]))
            pos[g["cid"]] += 1
    if not jobs:
        break
    with ThreadPoolExecutor(a.workers) as ex:
        built = list(ex.map(lambda j: build(f"rand_{j[0]['cid']}_{j[1]}", j[1], median[j[0]["category"]]), jobs))
    for (g, c), b in zip(jobs, built):
        r = rec(f"rand_{g['cid']}_{c}", c, median[g["category"]], b)
        if b.get("exported"):
            g["random"].append(c)
            g["random_builds"].append(r)
            (out / "inventory" / f"{r['name']}.json").write_text(json.dumps(inventory(c, b["usd"])))
        elif b.get("counts"):
            g["random_skipped"].append(r)
        else:
            g["random"].append(c)
            g["random_builds"].append(r)  # failure that does not count (no retry allowed): the draw stays, failed


def build_def(g):  # first draw also at the library's default units (what an ordinary import gives); all objects at once
    if not g["random"]:
        return None
    c = g["random"][0]
    name = f"randdef_{g['cid']}_{c}"
    return c, name, build(name, c, None)


with ThreadPoolExecutor(max(1, a.workers)) as ex:
    dres = list(ex.map(build_def, gts))
for g, x in zip(gts, dres):
    g["random_sim"] = [sim(g["cid"], c) for c in g["random"]]
    if x:
        c, name, b = x
        r = rec(name, c, None, b)
        g["random_builds"].append(r)
        if b.get("exported"):
            (out / "inventory" / f"{name}.json").write_text(json.dumps(inventory(c, b["usd"])))
(out / "gt.json").write_text(
    json.dumps(
        dict(
            gts=gts,
            rejected=log,
            size_prior={k: median[k] for k in quota},
            quota=quota,
            **({"second_set": CLREC} if CL else {}),
        ),
        indent=1,
    )
)
print("DONE", len(gts), flush=True)
