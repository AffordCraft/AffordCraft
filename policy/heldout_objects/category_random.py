"""Category-random control of the held-out-object study: one random entry per object drawn by category only.
Pool of an object (first set, second set): the catalog entries of the object's category (PartNet-Mobility and Objaverse), minus
the object, its near-duplicates (gt.json near_dup_090), its same-mesh entries (near_duplicates.mesh_dups) and the development
entries (task_rules.DEV): the main control's pool (select_objects.py) without the mechanism condition. Order:
sha256('L-randcat:<gt>:<cid>') ascending. The first entry whose build succeeds is taken: a failure that counts
(builder_runs.py) skips to the next entry (randcat_skipped); one that does not count is built again, at most 3 times over every
call; memory kills neither count nor use a rebuild; an entry left without a counted outcome stops the draw (builder_runs.Unsettled).
Size: as rand1est, the method's estimate in the category-only run (control_entries.py: max(size_m) when size_confidence >= 0.65,
else library units); request fields as control_entries.py. Builder: materialize_longer_caps.py (the method's builder with the
five level caps of the decomposition cascade x1.25: 90 -> 112.5, 120 -> 150, 170 -> 212.5 s) with a 2,500 s budget (x1.25),
for this control only; every build records the builder and the budget it ran with (randcat.json).
Commands:
  pools <out.json> --first DIR --second DIR   (read only; DIR = the root of a set): per object the pool in draw order with the
        mechanism flag (gt_candidates.json, the main control's condition) and the missing-mesh flag (category_share.py), the size
        estimate (checked against controls.json), and every source of the object with a task of its own: entry and collision
        extent to the mm (the same_as signature of source_tables.py; build sources from their inventory rows, the method's
        assets by describe(), checked on the build sources);
  build <root> --set first|second [--workers N]: the draw; writes <root>/randcat.json, builds/, inventory/;
  tasks <root> --set first|second: the part rule (the object's kind) on the drawn entry, the object's workcell scale f, the
        instruction noun of the object's category (source_tables.py); identical to a source of the object with a task of its
        own (same entry, same extent to the mm) -> same_as that source, no task of its own; writes <root>/tasks/.
build and tasks read the pools file (--pools, default $POLICY_STUDIES_ROOT/heldout/category_random/pools.json).
usage (runtime python): category_random.py pools|build|tasks ..."""

import argparse, hashlib, json, math, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "unseen_assets")]
from study_paths import REPO, ROOT, PROJECT_ROOT, CATALOG, PARTNET as D, RUNTIME_PYTHON as PYV, RESCALE_USDA as RESCALE

PROJECT = str(PROJECT_ROOT)
ATT = ROOT / "heldout/category_random/pools.json"  # written by the pools command (--pools overrides)
BUILDER = HERE / "materialize_longer_caps.py"  # the builder with the level caps x1.25
BUDGET = 2500.0  # the budget x1.25 (2,000 s for the other builds)
NOUN = {
    "StorageFurniture": "Cabinet",
    "Table": "Table",
    "Refrigerator": "Refrigerator",
    "Microwave": "Microwave",
    "Safe": "Safe",
    "WashingMachine": "Washing machine",
}  # source_tables.py
from task_rules import DEV, analyze_articulated, choose_part, articulated_scene, yaw_for, E


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


_cat = None


def catalog():
    global _cat
    if _cat is None:
        _cat = {str(e["candidate_id"]): e for e in json.load(open(CATALOG))["entries"]}
    return _cat


def order_of(gt, category, nd):
    """the draw order of a GT: catalog entries of its category without the GT, nd (near-duplicates, same-mesh) and DEV"""
    ids = [
        c for c, e in catalog().items() if e.get("category") == category and c != gt and c not in nd and c not in DEV
    ]
    return sorted(ids, key=lambda c: h(f"L-randcat:{gt}:{c}"))


def estimate(rec):  # control_entries.py
    g = (rec or {}).get("grounding") or {}
    s = g.get("size_m")
    c = g.get("size_confidence")
    ok = (
        isinstance(s, list)
        and len(s) == 3
        and all(isinstance(v, (int, float)) and 0.01 <= v <= 20 for v in s)
        and isinstance(c, (int, float))
        and c >= 0.65
    )
    return dict(max_dim=float(max(s)) if ok else None, size_m=s, size_confidence=c)


def missing_mesh(c):  # category_share.py: left out of its shares
    e = catalog()[c]
    if e.get("missing_mesh_paths"):
        return True
    v = e.get("visual")
    if isinstance(v, dict) and v.get("path"):
        p = Path(v["path"])
        p = p if p.is_absolute() else Path(PROJECT) / p
        return not p.exists()
    return False


def ext_mm(r):
    return [float(x) for x in np.round(E(r["bounds_collision"]), 3).tolist()]  # source_tables.py same_as signature


# ---------------------------------------------------------------- pools
def pools(a):
    sys.path.insert(0, str(REPO))
    from near_duplicates import mesh_dups
    from usd_describe import describe

    gtc = json.load(open(ROOT / "pools/gt_candidates.json"))
    out = dict(
        analysis="category_random",
        catalog=str(CATALOG),
        catalog_sha256=sha(CATALOG),
        gt_candidates_sha256=sha(ROOT / "pools/gt_candidates.json"),
        key="sha256('L-randcat:<gt>:<cid>') ascending",
        dev=sorted(DEV),
        sets={},
    )
    checks = dict(remap_checked=0, remap_differs=[])
    for v, src in (("first", Path(a.first)), ("second", Path(a.second))):

        def remap(p):
            return p  # source paths of the task table are read where they were written

        G = json.load(open(src / "gt.json"))["gts"]
        meta = json.load(open(src / "tasks/task_meta.json"))
        ctl = json.load(open(src / "controls.json"))
        recs = {}
        for l in open(src / "affordcraft_run/per_input.jsonl"):
            r = json.loads(l)
            recs[r["input_id"][2:]] = r
        rows = []
        for g in G:
            c = g["cid"]
            key = "door_links" if g["kind"] == "close_door" else "drawer_links"
            nd = set(g["near_dup_090"]) | set(g["mesh_dups"] if "mesh_dups" in g else mesh_dups(c))
            order = order_of(c, g["category"], nd)
            mech = [bool((gtc.get(x) or {}).get(key)) for x in order]
            if sum(mech) != g["random_pool"]:
                raise SystemExit(
                    f'{v} {c}: {sum(mech)} entries with the mechanism, the main control drew from {g["random_pool"]}'
                )
            if c not in recs:
                raise SystemExit(f"{v} {c}: no record of the category run")
            e = estimate(recs[c])
            r1 = [p for p in ctl.get(c, []) if p["source"] == "rand1est"]
            if len(r1) != 1 or r1[0]["max_dim"] != e["max_dim"]:
                raise SystemExit(f'{v} {c}: the estimate {e["max_dim"]} differs from rand1est in controls.json {r1}')
            # sources of this object with a task of their own (source_tables.py tasks: has_task, no same_as), in source order;
            # inventory rows as source_tables.py sources() reads them (gt_<cid>, rand_*, randdef_*, the control's build name)
            k = 0
            names = {}
            for b in g.get("random_builds", []):
                if b["name"].startswith("randdef_"):
                    names["rand1def"] = b["name"]
                else:
                    k += 1
                    names[f"rand{k}"] = b["name"]
            for p in ctl.get(c, []):
                names[p["source"]] = p["name"]
            names["gt"] = f"gt_{c}"
            ex = []
            for t, m in meta.items():
                if m["gt"] != c or not m.get("has_task"):
                    continue
                f = src / "inventory" / f"{names.get(m['source'],'-')}.json"
                if f.exists():
                    row = json.load(open(f))
                    how = "inventory"
                else:
                    row = describe(remap(m["src"]))
                    how = "describe"
                if how == "inventory" and checks["remap_checked"] < 40:  # describe() gives the stored row's extent
                    d = ext_mm(describe(remap(m["src"])))
                    checks["remap_checked"] += 1
                    if d != ext_mm(row):
                        checks["remap_differs"].append(dict(task=t, stored=ext_mm(row), described=d))
                ex.append(dict(task=t, source=m["source"], cid=str(m["cid"]), ext_mm=ext_mm(row), row_from=how))
            rows.append(
                dict(
                    gt=c,
                    category=g["category"],
                    kind=g["kind"],
                    f_workcell=g["f_workcell"],
                    noun=NOUN.get(g["category"], g["category"]),
                    max_dim=e["max_dim"],
                    estimate=e,
                    pool=len(order),
                    with_mechanism=sum(mech),
                    random_pool=g["random_pool"],
                    missing_mesh=sum(missing_mesh(x) for x in order),
                    order=[[x, int(m_), int(missing_mesh(x))] for x, m_ in zip(order, mech)],
                    existing=ex,
                )
            )
        out["sets"][v] = dict(root=str(src), gts=rows)
    if checks["remap_differs"]:
        raise SystemExit(f"describe() differs from stored rows: {checks['remap_differs'][:3]}")
    out["checks"] = checks
    Path(a.out).write_text(json.dumps(out))
    print(
        json.dumps(
            dict(out=a.out, sha256=sha(a.out), **{v: len(x["gts"]) for v, x in out["sets"].items()}, checks=checks)
        )
    )


def att():
    return json.load(open(ATT))


# ---------------------------------------------------------------- build
_req = None


def request(name, cid, max_dim):  # control_entries.py request(), same fields
    global _req
    if _req is None:
        sys.path.insert(0, str(REPO))
        from affordcraft.build import source_installation_evidence, parser
        from affordcraft.contracts import SupportContract

        _req = (source_installation_evidence, parser(PROJECT)[0], SupportContract)
    sie, _parser, SC = _req
    cand = dict(catalog()[cid], retrieval_score=None)
    metadata = {}
    declared = {}
    ev = sie(Path(PROJECT), cand, _parser)
    if ev is not None:
        declared.update(role="mounted", evidence=[ev])
        metadata["affordcraft_support"] = declared
    meta = SC.from_task_metadata(metadata).task_metadata()
    cat = catalog()[cid].get("category")
    g = (
        dict(
            category=cat,
            category_for_retrieval=cat,
            size_m=[max_dim] * 3,
            size_confidence=1.0,
            size_source="heldout_photo_size_estimate",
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


def build_one(
    root, name, cid, max_dim
):  # control_entries.py build(); builder_runs runs BUILDER (longer level caps), budget BUDGET
    import builder_runs as builds

    builds.BUILDER = BUILDER
    folder = root / "builds" / name
    res = folder / "build_result.json"
    while True:
        if builds.again(folder):
            builds.set_aside(folder)
        if folder.exists():
            break
        req = root / "build_requests" / (name + ".json")
        req.parent.mkdir(parents=True, exist_ok=True)
        req.write_text(json.dumps(request(name, cid, max_dim)))
        log = root / "builds" / (name + ".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        builds.wait_calm(lambda m: print(json.dumps(dict(build=name, wait=m)), flush=True))
        builds.run(req, folder, root / "geometry_cache", BUDGET, log)
        if not builds.again(folder):
            break
    builds.settle(folder)
    r = json.loads(res.read_text()) if res.exists() else dict(exported=False, status="builder_process_failed")
    return dict(
        r,
        wall_s=(builds.record(folder) or {}).get("wall_s"),
        counts=builds.counts(folder),
        overloaded=builds.history(folder),
        builder=str(builds.BUILDER),
        budget_s=BUDGET,
    )


def inventory(cid, usd):  # control_entries.py / select_objects.py
    from usd_describe import describe

    r = describe(usd)
    sp = D / cid / "semantics.txt"
    r["semantics"] = [l.split() for l in sp.read_text().strip().splitlines()] if sp.exists() else None
    r["catalog_category"] = catalog()[cid].get("category")
    return r


def build(a, builder=None, inv=None):
    sys.path.insert(0, str(REPO))
    builder = builder or build_one
    inv = inv or inventory
    root = Path(a.root).resolve()
    P = att()["sets"][a.set]["gts"]
    st = {g["gt"]: dict(pos=0, taken=None, skipped=[]) for g in P}
    (root / "inventory").mkdir(parents=True, exist_ok=True)

    def rec(g, c, b):
        return dict(
            name=f"randcat_{g['gt']}_{c}",
            cid=c,
            size="photo_estimate" if g["max_dim"] else "library_default",
            max_dim=g["max_dim"],
            exported=bool(b.get("exported")),
            usd=b.get("usd"),
            uniform_scale=b.get("uniform_scale"),
            reason=None if b.get("exported") else str(b.get("reason") or b.get("status"))[:160],
            build_s=b.get("wall_s"),
            counts=b.get("counts"),
            overloaded=b.get("overloaded"),
            builder=b.get("builder"),
            budget_s=b.get("budget_s"),
        )

    while True:
        jobs = [
            (g, g["order"][st[g["gt"]]["pos"]][0])
            for g in P
            if st[g["gt"]]["taken"] is None and st[g["gt"]]["pos"] < len(g["order"])
        ]
        if not jobs:
            break
        for g, c in jobs:
            st[g["gt"]]["pos"] += 1
        with ThreadPoolExecutor(max(1, min(a.workers, len(jobs)))) as ex:
            built = list(ex.map(lambda j: builder(root, f"randcat_{j[0]['gt']}_{j[1]}", j[1], j[0]["max_dim"]), jobs))
        for (g, c), b in zip(jobs, built):
            r = rec(g, c, b)
            if b.get("exported"):
                st[g["gt"]]["taken"] = r
                f = root / "inventory" / f"{r['name']}.json"
                if not f.exists():
                    f.write_text(json.dumps(inv(c, b["usd"])))
            elif b.get("counts"):
                st[g["gt"]]["skipped"].append(r)
            else:
                raise SystemExit(
                    f"{r['name']}: a failure without a counted outcome came back (builds.settle should have stopped)"
                )
            print(
                json.dumps(
                    dict(
                        gt=g["gt"],
                        cid=c,
                        exported=r["exported"],
                        counts=r["counts"],
                        reason=r["reason"],
                        build_s=r["build_s"],
                    )
                ),
                flush=True,
            )
    out = {}
    for g in P:
        s = st[g["gt"]]
        t = s["taken"]
        mech = {x: m for x, m, _ in g["order"]}
        out[g["gt"]] = dict(
            set=a.set,
            category=g["category"],
            kind=g["kind"],
            pool=g["pool"],
            draws=s["pos"],
            cid=t["cid"] if t else None,
            has_mechanism=bool(mech.get(t["cid"])) if t else None,
            taken=t,
            randcat_skipped=s["skipped"],
            outcome="built" if t else "pool_exhausted",
        )
    (root / "randcat.json").write_text(json.dumps(out, indent=1))
    print(
        json.dumps(
            dict(
                set=a.set,
                gts=len(out),
                built=sum(x["taken"] is not None for x in out.values()),
                skipped=sum(len(x["randcat_skipped"]) for x in out.values()),
                with_mechanism=sum(bool(x["has_mechanism"]) for x in out.values()),
            )
        )
    )


# ---------------------------------------------------------------- tasks
def tasks(a, bake=True):
    root = Path(a.root).resolve()
    P = att()["sets"][a.set]["gts"]
    rc = json.load(open(root / "randcat.json"))
    out = root / "tasks"
    (out / "baked").mkdir(parents=True, exist_ok=True)
    scenes = {}
    art = {}
    meta = {}
    for g in P:
        tid = f"L{g['gt']}_randcat"
        x = rc.get(g["gt"]) or {}
        t = x.get("taken")
        meta[tid] = dict(
            gt=g["gt"],
            source="randcat",
            cid=t["cid"] if t else None,
            kind=g["kind"],
            f=g["f_workcell"],
            note=None if t else "build_failed: pool_exhausted",
            has_task=False,
        )
        if not t:
            continue
        r = json.load(open(root / "inventory" / f"{t['name']}.json"))
        p = choose_part(analyze_articulated(r, g["kind"]), g["kind"])
        if p is None:
            continue
        sig = (t["cid"], ext_mm(r))
        same = next((s["task"] for s in g["existing"] if (s["cid"], s["ext_mm"]) == sig), None)
        if same:
            meta[tid].update(same_as=same)
            continue
        dst = out / "baked" / (tid + ".usda")
        scenes[tid], art[tid] = articulated_scene(
            tid, g["kind"], t["cid"], r, p, g["f_workcell"], yaw_for(p["front"]), g["noun"], str(dst)
        )
        meta[tid].update(has_task=True, joint=p["joint"], src=t["usd"])
        if bake and not dst.exists():
            q = subprocess.run([PYV, RESCALE, t["usd"], str(g["f_workcell"]), str(dst)], capture_output=True, text=True)
            if q.returncode:
                raise SystemExit(f"bake failed {tid}: {q.stderr[-300:]}")
    (out / "tasks.json").write_text(json.dumps(dict(scenes=scenes, articulated=art, rigid={}), indent=0))
    (out / "task_meta.json").write_text(json.dumps(meta, indent=1))
    print(
        json.dumps(
            dict(
                set=a.set,
                tasks=len(scenes),
                same_as={t: m["same_as"] for t, m in meta.items() if m.get("same_as")},
                without_task=[t for t, m in meta.items() if not m["has_task"] and not m.get("same_as")],
            )
        )
    )


if __name__ == "__main__":
    A = argparse.ArgumentParser()
    A.add_argument("cmd", choices=["pools", "build", "tasks"])
    A.add_argument("target")
    A.add_argument("--set", choices=["first", "second"])
    A.add_argument("--first", help="pools: root of the first set")
    A.add_argument("--second", help="pools: root of the second set")
    A.add_argument("--pools", default="", help="build, tasks: the pools file")
    A.add_argument("--workers", type=int, default=32)
    a = A.parse_args()
    if a.pools:
        ATT = Path(a.pools)
    if a.cmd == "pools":
        a.out = a.target
        pools(a)
    else:
        a.root = a.target
        if not a.set:
            sys.exit("--set first|second")
        build(a) if a.cmd == "build" else tasks(a)
