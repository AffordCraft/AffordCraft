"""Matched control of the unseen-library-asset study, CPU part: random library entries matched one to one to the
training-pool assets of the task table.

For every training-pool asset (slot): library entries of the same catalog category that carry the same mechanism, built with the
size estimate that asset got in its campaign (its grounding size_m / size_confidence, passed to the builder unchanged, so the
builder applies the method's own rule: longest side = max(size_m) when the confidence is >= 0.65, library units otherwise) and
turned into a task of the same type by the same rules (task_from_entry.py = make_tasks.py) with the same instruction noun. Only
the choice of entry differs from the method's asset.
 - candidates of a (type, category): door = PartNet door semantics, drawer = PartNet drawer semantics, push = no revolute,
   prismatic or continuous joint in the catalog; never a held-out entry, a near-duplicate of one (retrieval-index preview
   similarity > 0.9), a development entry or the slot's own entry; queue order sha256('K-ctl:<type>:<cid>');
 - slots of a (type, category) in sha256('K-ctl-slot:<task>') order take candidates from the front of that queue; a candidate
   that fails to build or has no task under the task rules is dropped and the next one is taken, until the slot holds --pre-push
   (push) or --pre-art (door, drawer) usable candidates; an entry serves at most one slot of a type;
 - the match of a slot = its first usable candidate (in the order taken) that passes admission (run_study.py --arm ctl admit,
   >= 2 of 3 teacher episodes); with --more <control admission.json>, slots whose usable candidates all failed take one more.
Builder (scripts/materialize_asset.py), request fields, 2,000 s budget and CPU only as heldout_objects/select_objects.py, run
through builder_runs.py: a build waits until the machine is calm, and a failure counts only when the machine stayed calm during
the build (or the source mesh is missing). --retry-failed first rebuilds every failed candidate whose failure does not count, and
builds any failure that does not count again, at most 3 rebuilds over every call; the failed attempts and their reasons stay in
the candidate record ('overloaded'). --reorder (with --retry-failed, without --more) takes every slot's list again from empty in
the round order below: a (slot, entry) pair with a counted outcome keeps its record (usable, no task, bake failed) or is read
again from its build folder (a failure that counts); every other pair is built; a round's pairs all have counted outcomes before
the next round is taken. Entries of the earlier lists this order does not take are kept per slot as not_taken_in_order (no
admission, records kept, no rebuild); slots_before_reorder.json keeps the earlier lists. After --reorder, bakes go to
baked/<slot>/ (a task id names only the entry); a later call (--more) that takes an entry its slot holds as not taken in order
moves it back into the list and reuses its build. Re-entrant: finished builds are reused.
Writes <out>/slots.json, tasks.json, task_meta.json, baked/.
usage (runtime python): control_entries.py <out_dir> [--workers 4] [--pre-push 2] [--pre-art 1] [--more admission.json] [--retry-failed] [--reorder]
"""

import argparse, hashlib, json, os, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from study_paths import REPO, ROOT, PROJECT_ROOT, CATALOG, PARTNET as D, RUNTIME_PYTHON as PYV, RESCALE_USDA as RESCALE

PROJECT = str(PROJECT_ROOT)
sys.path.insert(0, str(REPO))
A = argparse.ArgumentParser()
A.add_argument("out")
A.add_argument("--tasks", default=str(ROOT / "tasks"))
A.add_argument("--pool", default=str(ROOT / "pools/pass_assets.json"))
A.add_argument("--gt-candidates", default=str(ROOT / "pools/gt_candidates.json"))
A.add_argument("--workers", type=int, default=4)
A.add_argument("--budget-seconds", type=float, default=2000.0)
A.add_argument("--pre-push", type=int, default=2)
A.add_argument("--pre-art", type=int, default=1)
A.add_argument("--more", default="")
A.add_argument("--dry-run", action="store_true")
A.add_argument("--retry-failed", action="store_true")
A.add_argument(
    "--reorder",
    action="store_true",
    help="take every slot list again from empty in round order, reusing the records of (slot, entry) pairs with a counted outcome",
)
a = A.parse_args()
out = Path(a.out).resolve()
out.mkdir(parents=True, exist_ok=True)
if a.reorder and (not a.retry_failed or a.more):
    sys.exit("--reorder takes the lists before admission: with --retry-failed, without --more")
from task_rules import DEV
from near_duplicates import index
from usd_describe import describe
from task_from_entry import task
import builder_runs as builds
from affordcraft.build import source_installation_evidence, parser
from affordcraft.contracts import SupportContract


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def log(*x):
    with open(out / "k_ctl.log", "a") as f:
        f.write(time.strftime("%F %T ") + " ".join(map(str, x)) + "\n")


catalog = {str(e["candidate_id"]): e for e in json.load(open(CATALOG))["entries"]}
_parser = parser(PROJECT)[0]
pool = json.load(open(a.pool))
gtc = json.load(open(a.gt_candidates))
META = json.load(open(Path(a.tasks) / "task_meta.json"))
held = {m["cid"] for m in META.values() if m["split"] == "heldout"}
ids, X, pos = index()
H = [pos[c] for c in sorted(held) if c in pos]
mx = (X @ X[H].T).max(1)
excluded = held | {ids[i] for i in range(len(ids)) if mx[i] > 0.9} | set(DEV)
MOV = ("revolute", "prismatic", "continuous")
SHORT = {"close_door": "door", "close_drawer": "drawer", "push_region": "push"}


def queue(kind, cat):
    if kind == "push_region":
        ok = [
            c
            for c, e in catalog.items()
            if e.get("category") == cat and not any(t in MOV for t in (e.get("joint_types") or []))
        ]
    else:
        key = "door_links" if kind == "close_door" else "drawer_links"
        ok = [c for c, v in gtc.items() if v["category"] == cat and v[key] and c in catalog]
    return sorted([c for c in ok if c not in excluded], key=lambda c: h(f"K-ctl:{kind}:{c}"))


slots = sorted([t for t, m in META.items() if m["split"] == "train"], key=lambda t: h("K-ctl-slot:" + t))
groups = {}
for t in slots:
    groups.setdefault((META[t]["type"], META[t]["category"]), []).append(t)
sf = out / "slots.json"
state = json.loads(sf.read_text()) if sf.exists() else {}
SNAP = out / "slots_before_reorder.json"
for t in slots:
    u = pool[META[t]["cid"]]["uses"][0]
    state.setdefault(
        t,
        dict(
            type=META[t]["type"],
            category=META[t]["category"],
            asset=META[t]["cid"],
            noun=META[t]["noun"],
            size_m=u.get("size_m"),
            size_confidence=u.get("size_confidence"),
            candidates=[],
        ),
    )
failed_adm = {}
if a.more:
    adm = json.load(open(a.more))  # {control task id: {passed: n, done: n}}
    for t, s in state.items():
        us = [c for c in s["candidates"] if c["status"] == "usable"]
        if us and all(c["tid"] in adm and adm[c["tid"]]["done"] >= 3 and adm[c["tid"]]["passed"] < 2 for c in us):
            failed_adm[t] = len(us)


def want(t):
    return failed_adm[t] + 1 if t in failed_adm else (a.pre_push if META[t]["type"] == "push_region" else a.pre_art)


lock = threading.Lock()
ulock = threading.Lock()


def request(name, cid, t):
    s = state[t]
    cand = dict(catalog[cid], retrieval_score=None)
    metadata = {}
    declared = {}
    ev = source_installation_evidence(Path(PROJECT), cand, _parser)
    if ev is not None:
        declared.update(role="mounted", evidence=[ev])
        metadata["affordcraft_support"] = declared
    meta = SupportContract.from_task_metadata(metadata).task_metadata()
    cat = catalog[cid].get("category")
    g = dict(
        category=cat,
        category_for_retrieval=cat,
        size_m=s["size_m"],
        size_confidence=s["size_confidence"] if s["size_confidence"] is not None else 0.0,
        size_source="control_matched_to_" + t,
    )
    return dict(project=PROJECT, input_id=name, candidate=cand, grounding=g, task_metadata=meta, variant="full")


def build(t, c, retry=False):
    kind = state[t]["type"]
    name = f"{SHORT[kind]}_{c}__{t}"
    folder = out / "builds" / name
    res = folder / "build_result.json"
    # a failure that does not count (builder_runs.py) is set aside and built again, at most 3 times over every call
    # (builds.again); so is a folder an interrupted run left behind, a memory kill included; a build left without a counted
    # outcome stops this script (builds.settle: no later candidate is taken before every earlier one has one)
    wall = None
    while True:
        if builds.again(folder, retry):
            builds.set_aside(folder)
        if folder.exists():
            break
        req = out / "build_requests" / (name + ".json")
        req.parent.mkdir(parents=True, exist_ok=True)
        req.write_text(json.dumps(request(name, c["cid"] if isinstance(c, dict) else c, t)))
        lg = out / "builds" / (name + ".log")
        lg.parent.mkdir(parents=True, exist_ok=True)
        builds.wait_calm(lambda m: log(t, c, m))
        wall = builds.run(req, folder, out / "geometry_cache", a.budget_seconds, lg)["wall_s"]
        if not builds.again(folder, retry):
            break
    builds.settle(folder, retry)
    b = json.loads(res.read_text()) if res.exists() else dict(exported=False, reason="builder_process_failed")
    rec = builds.record(folder)
    prov = dict(
        counts=builds.counts(folder),
        build_host=rec["start"]["host"] if rec else "no load record",
        overloaded=builds.history(folder),
    )
    if not b.get("exported"):
        return dict(
            name=name, status="build_failed", reason=str(b.get("reason") or b.get("status"))[:160], build_s=wall, **prov
        )
    cid = c["cid"] if isinstance(c, dict) else c
    sp = D / cid / "semantics.txt"
    with ulock:
        r = describe(b["usd"])
        r["semantics"] = (
            [l.split() for l in sp.read_text().strip().splitlines()] if cid.isdigit() and sp.exists() else None
        )
        r["catalog_category"] = catalog[cid].get("category")
        r["usd"] = b["usd"]
        (out / "inventory").mkdir(exist_ok=True)
        (out / "inventory" / (name + ".json")).write_text(json.dumps(r))
        o = task(
            cid, r, kind, state[t]["noun"], out / "baked" / t if SNAP.exists() else out / "baked", prefix="c"
        )  # after --reorder: one baked file per (slot, entry)
    if o[0] is None:
        return dict(
            name=name, status="no_task", reason=o[1], build_s=wall, uniform_scale=b.get("uniform_scale"), **prov
        )
    tid, scene, ent, m = o
    dst = Path(ent["usd"])
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        p = subprocess.run(
            ["nice", "-n", "19", PYV, RESCALE, m["src"], str(m["scale"]), str(dst)], capture_output=True, text=True
        )
        if p.returncode:
            return dict(name=name, status="bake_failed", reason=p.stderr[-160:], build_s=wall, **prov)
    return dict(
        name=name,
        status="usable",
        tid=tid,
        scene=scene,
        entry=ent,
        meta=dict(
            m, split="ctl", slot=t, matched_asset=state[t]["asset"], build=name, uniform_scale=b.get("uniform_scale")
        ),
        build_s=wall,
        **prov,
    )


def save():
    tmp = sf.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=0))
    tmp.replace(sf)


queues = {g: queue(*g) for g in groups}
rnd = 0
for g in groups:
    log("queue", g, len(queues[g]))
if a.dry_run:
    print(
        json.dumps(
            {f"{k}/{c}": dict(slots=len(groups[(k, c)]), queue=len(queues[(k, c)])) for k, c in groups}, indent=0
        )
    )
    sys.exit(0)
old = {}
snap = {}
ro = dict(reused=0, read_again=0, built=0)
if a.reorder:
    # the records of every (slot, entry) pair built so far (this file's override the snapshot's); the lists start empty
    if not SNAP.exists():
        SNAP.write_text(sf.read_text())
    snap = json.loads(SNAP.read_text())
    for src in (snap, state):
        for t, s in src.items():
            for c in s.get("candidates", []) + s.get("not_taken_in_order", []):
                if c["status"] != "pending":
                    old[(t, c["cid"])] = c
    for t in state:
        state[t]["candidates"] = []
        state[t].pop("exhausted", None)
        state[t].pop("not_taken_in_order", None)
    log("reorder: lists taken again from empty in round order;", len(old), "pairs with a record")


def reusable(t, cid):
    """the record of (slot, entry) when its counted outcome needs no build: usable with its baked file, no task, bake failed"""
    o = old.get((t, cid))
    if not o or o["status"] not in ("usable", "no_task", "bake_failed"):
        return None
    folder = out / "builds" / f"{SHORT[state[t]['type']]}_{cid}__{t}"
    if not builds.counts(folder):
        raise SystemExit(f"reorder: {folder.name} has a {o['status']} record but no counted build in {folder}")
    if (
        o["status"] == "usable"
        and not Path(((o.get("_task") or {}).get("entry") or {}).get("usd") or "/nonexistent").exists()
    ):
        return None  # baked again
    return o


def update(t, i, res):
    c = state[t]["candidates"][i]
    with lock:
        for k in [k for k in c if k not in ("cid", "status")]:
            c.pop(k)  # nothing of an earlier attempt survives but its history
        c.update({k: v for k, v in res.items() if k not in ("scene", "entry", "meta")})
        c["_task"] = {k: res[k] for k in ("scene", "entry", "meta") if k in res}
        save()
    log(
        t,
        c["cid"],
        res["status"],
        res.get("reason") or "",
        res.get("build_s"),
        "counts" if res.get("counts") else "does NOT count",
        res.get("build_host"),
    )


if a.retry_failed:
    # every failed candidate whose failure does not count is built again, in its place in the slot's order
    retry = [
        (t, i)
        for t in slots
        for i, c in enumerate(state[t]["candidates"])
        if c["status"] == "build_failed"
        and not builds.counts(out / "builds" / f"{SHORT[state[t]['type']]}_{c['cid']}__{t}")
    ]
    log("retry failed builds", len(retry))

    def rerun(j):
        t, i = j
        try:
            res = build(t, state[t]["candidates"][i]["cid"], retry=True)
        except Exception as ex:
            raise builds.Unsettled(
                f"{t} {state[t]['candidates'][i]['cid']}: {ex!r}"[:300]
            ) from ex  # no counted outcome: stop
        update(t, i, res)

    with ThreadPoolExecutor(max(1, a.workers)) as ex:
        list(ex.map(rerun, retry))
while True:
    taken = {(state[t]["type"], c["cid"]) for t in state for c in state[t]["candidates"]}
    jobs = [
        (t, i) for t in slots for i, c in enumerate(state[t]["candidates"]) if c["status"] == "pending"
    ]  # left by an interrupted run
    for g, ts in groups.items():
        for t in ts:
            s = state[t]
            need = want(t) - sum(c["status"] in ("usable", "pending") for c in s["candidates"])
            while need > 0:
                nxt = next((c for c in queues[g] if (g[0], c) not in taken and c != s["asset"]), None)
                if nxt is None:
                    s["exhausted"] = True
                    break
                taken.add((g[0], nxt))
                s["candidates"].append(dict(cid=nxt, status="pending"))
                jobs.append((t, len(s["candidates"]) - 1))
                need -= 1
                if any(
                    x["cid"] == nxt for x in s.get("not_taken_in_order", [])
                ):  # taken in order now, from its own build
                    s["not_taken_in_order"] = [x for x in s["not_taken_in_order"] if x["cid"] != nxt]
                    log(t, nxt, "reorder: was not taken in order, taken now")
    if not jobs:
        break
    rnd += 1
    save()
    log("round", rnd, "builds", len(jobs))

    def run(j):
        t, i = j
        cid = state[t]["candidates"][i]["cid"]
        o = reusable(t, cid) if a.reorder else None
        if o is not None:
            with lock:
                state[t]["candidates"][i] = dict(o)
                ro["reused"] += 1
                save()
            log(t, cid, o["status"], "reorder: record reused")
            return
        try:
            res = build(t, cid, retry=a.retry_failed)
        except Exception as ex:
            if a.retry_failed:
                raise builds.Unsettled(f"{t} {cid}: {ex!r}"[:300]) from ex  # no counted outcome: stop
            res = dict(status="build_failed", reason=repr(ex)[:160])
        if a.reorder:
            p = old.get((t, cid))
            with lock:
                ro["read_again" if res.get("build_s") is None else "built"] += 1
            if res.get("build_s") is None and p and p.get("build_s") is not None:
                res["build_s"] = p["build_s"]  # read from its folder
        update(t, i, res)

    with ThreadPoolExecutor(max(1, a.workers)) as ex:
        list(ex.map(run, jobs))
if a.reorder:
    inorder = {(t, c["cid"]) for t in state for c in state[t]["candidates"]}
    for (t, cid), o in old.items():
        if (t, cid) not in inorder:
            state[t].setdefault("not_taken_in_order", []).append(dict(o, order="not_taken_in_order"))
    sk = {(t, c["cid"]) for t, s in snap.items() for c in s["candidates"]}
    log(
        "reorder",
        json.dumps(
            dict(
                ro,
                pairs_in_order=len(inorder),
                pairs_new=len(inorder - sk),
                not_taken_in_order=sum(len(s.get("not_taken_in_order", [])) for s in state.values()),
            )
        ),
    )
# task table of every usable candidate
scenes = {}
art = {}
rig = {}
meta = {}
for t, s in state.items():
    for c in s["candidates"]:
        if c["status"] != "usable":
            continue
        tt = c["_task"]
        tid = c["tid"]
        scenes[tid] = tt["scene"]
        (rig if tt["meta"]["type"] == "push_region" else art)[tid] = tt["entry"]
        meta[tid] = tt["meta"]
(out / "tasks.json").write_text(json.dumps(dict(scenes=scenes, articulated=art, rigid=rig), indent=0))
(out / "task_meta.json").write_text(json.dumps(meta, indent=0))
save()
summ = {
    k: dict(
        slots=sum(s["type"] == k for s in state.values()),
        with_usable=sum(
            s["type"] == k and any(c["status"] == "usable" for c in s["candidates"]) for s in state.values()
        ),
        built=sum(1 for s in state.values() if s["type"] == k for c in s["candidates"] if c["status"] != "pending"),
        usable=sum(1 for s in state.values() if s["type"] == k for c in s["candidates"] if c["status"] == "usable"),
        exhausted=sum(bool(s.get("exhausted")) and s["type"] == k for s in state.values()),
        failed_not_calm_then_rebuilt=sum(
            1 for s in state.values() if s["type"] == k for c in s["candidates"] if c.get("overloaded")
        ),
        rebuilt_then_built=sum(
            1
            for s in state.values()
            if s["type"] == k
            for c in s["candidates"]
            if c.get("overloaded") and c["status"] in ("usable", "no_task", "bake_failed")
        ),
        build_failed_counting=sum(
            1
            for s in state.values()
            if s["type"] == k
            for c in s["candidates"]
            if c["status"] == "build_failed" and c.get("counts")
        ),
        build_failed_not_counting=sum(
            1
            for s in state.values()
            if s["type"] == k
            for c in s["candidates"]
            if c["status"] == "build_failed" and not c.get("counts")
        ),
        not_taken_in_order=sum(len(s.get("not_taken_in_order", [])) for s in state.values() if s["type"] == k),
    )
    for k in SHORT
}
log("summary", json.dumps(summ))
print(json.dumps(summ))
