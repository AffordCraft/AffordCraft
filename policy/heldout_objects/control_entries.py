"""Main control of the held-out-object study (CPU builds): the first random same-mechanism entry of each object (gt.json
'random'[0], drawn outside the object's near-duplicates by select_objects.py) built with the method's own size rule applied to
the size the method estimated from that photo: the grounding's max(size_m) when size_confidence >= 0.65, library units
otherwise. So the control differs from the method's asset only in which entry was chosen. One control per method run
(instruction condition), sources rand1est (category-only instruction) and rand1estp (part-specified instruction); a run whose
estimate is within 5 % of an earlier run's shares that build (same_as). Request fields, builder (scripts/materialize_asset.py),
budget and priority as select_objects.py, through builder_runs.py: a build waits until the machine is calm, and a failure that
does not count (machine not calm during the build) is set aside and built again, at most 3 times over every call. Writes
<set_dir>/controls.json and inventory/<name>.json.
usage (runtime python): control_entries.py <set_dir> --runs ours=RUN_DIR,ours_part=RUN_DIR [--workers 2] [--budget-seconds 2000]
"""

import argparse, json, math, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "unseen_assets")]
from study_paths import REPO, ROOT, PROJECT_ROOT, CATALOG, PARTNET as D, RUNTIME_PYTHON as PYV

PROJECT = str(PROJECT_ROOT)
sys.path.insert(0, str(REPO))
A = argparse.ArgumentParser()
A.add_argument("set_dir")
A.add_argument("--runs", required=True)
A.add_argument("--workers", type=int, default=2)
A.add_argument("--budget-seconds", type=float, default=2000.0)
a = A.parse_args()
S = Path(a.set_dir).resolve()
runs = [(n, Path(d)) for n, _, d in (x.partition("=") for x in a.runs.split(","))]
from usd_describe import describe
import builder_runs as builds
from affordcraft.build import source_installation_evidence, parser
from affordcraft.contracts import SupportContract

catalog = {str(e["candidate_id"]): e for e in json.load(open(CATALOG))["entries"]}
_parser = parser(PROJECT)[0]
SRC = {"ours": "rand1est", "ours_part": "rand1estp"}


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


def build(name, cid, max_dim):
    folder = S / "builds" / name
    res = folder / "build_result.json"
    while True:  # at most 3 rebuilds over every call, memory kills not counted (builds.again); no counted outcome: stop
        if builds.again(folder):
            builds.set_aside(folder)
        if folder.exists():
            break
        req = S / "build_requests" / (name + ".json")
        req.parent.mkdir(parents=True, exist_ok=True)
        req.write_text(json.dumps(request(name, cid, max_dim)))
        log = S / "builds" / (name + ".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        builds.wait_calm(lambda m: print(json.dumps(dict(build=name, wait=m)), flush=True))
        builds.run(req, folder, S / "geometry_cache", a.budget_seconds, log)
        if not builds.again(folder):
            break
    builds.settle(folder)
    r = json.loads(res.read_text()) if res.exists() else dict(exported=False, status="builder_process_failed")
    return dict(
        r,
        wall_s=(builds.record(folder) or {}).get("wall_s"),
        counts=builds.counts(folder),
        overloaded=builds.history(folder),
    )


def estimate(rec):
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


gts = json.load(open(S / "gt.json"))["gts"]
recs = {}
for name, rd in runs:
    for l in open(rd / "per_input.jsonl"):
        r = json.loads(l)
        recs[(name, r["input_id"][2:])] = r
plan = {}
jobs = []
for g in gts:
    if not g.get("random"):
        continue
    cid = g["random"][0]
    plan[g["cid"]] = []
    for name, _ in runs:
        if (name, g["cid"]) not in recs:
            continue
        e = estimate(recs[(name, g["cid"])])
        src = SRC.get(name, "rand1est_" + name)
        prev = next(
            (
                p
                for p in plan[g["cid"]]
                if (p["max_dim"] is None and e["max_dim"] is None)
                or (p["max_dim"] and e["max_dim"] and abs(math.log(p["max_dim"] / e["max_dim"])) < 0.05)
            ),
            None,
        )
        if prev:
            plan[g["cid"]].append(
                dict(
                    source=src,
                    run=name,
                    cid=cid,
                    max_dim=prev["max_dim"],
                    estimate=e,
                    name=prev["name"],
                    same_as=prev["source"],
                )
            )
            continue
        nm = f"randest_{name}_{g['cid']}_{cid}"
        plan[g["cid"]].append(
            dict(source=src, run=name, cid=cid, max_dim=e["max_dim"], estimate=e, name=nm, same_as=None)
        )
        jobs.append((nm, cid, e["max_dim"]))
with ThreadPoolExecutor(max(1, a.workers)) as ex:
    list(ex.map(lambda j: build(*j), jobs))
(S / "inventory").mkdir(exist_ok=True)
for gc, lst in plan.items():
    for p in lst:
        b = build(p["name"], p["cid"], p["max_dim"])
        p.update(
            exported=bool(b.get("exported")),
            usd=b.get("usd"),
            uniform_scale=b.get("uniform_scale"),
            reason=None if b.get("exported") else str(b.get("reason") or b.get("status"))[:160],
            build_s=b.get("wall_s"),
            counts=b.get("counts"),
            overloaded=b.get("overloaded"),
        )
        f = S / "inventory" / f"{p['name']}.json"
        if p["exported"] and not f.exists():
            r = describe(p["usd"])
            sp = D / p["cid"] / "semantics.txt"
            r["semantics"] = [l.split() for l in sp.read_text().strip().splitlines()] if sp.exists() else None
            r["catalog_category"] = catalog[p["cid"]].get("category")
            f.write_text(json.dumps(r))
(S / "controls.json").write_text(json.dumps(plan, indent=1))
print(
    json.dumps(
        dict(
            gts=len(plan),
            builds=len(jobs),
            exported=sum(p["exported"] for v in plan.values() for p in v),
            library_units=sum(p["max_dim"] is None for v in plan.values() for p in v),
        )
    )
)
