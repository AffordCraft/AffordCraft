"""Candidate list of the second set of held-out objects (CPU, read only). Per category: the entries the selection rule admits
(PartNet-Mobility with a door or drawer, outside the pool of pass_assets.json and the development entries, in the catalog),
without the entries the first set's selection tried (selected or rejected in the given gt.json records) and without the
near-duplicates (> 0.9) and same-mesh entries of the first set's objects, in sha256('L-gt:' + entry) order. Quota: the set size
(--n, 50) in proportion to the first set's category composition, largest remainders first. select_objects.py --candidate-list
reads the output.
usage (runtime python): second_set_candidates.py <out.json> --first <first set gt.json> [--tried <other selection record> ...]
"""

import argparse, hashlib, json, math, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "unseen_assets")]
from task_rules import DEV
from study_paths import ROOT, CATALOG

A = argparse.ArgumentParser()
A.add_argument("out")
A.add_argument("--first", required=True)
A.add_argument("--tried", nargs="*", default=[])
A.add_argument("--pool", default=str(ROOT / "pools/pass_assets.json"))
A.add_argument("--gt-candidates", default=str(ROOT / "pools/gt_candidates.json"))
A.add_argument("--n", type=int, default=50)
a = A.parse_args()


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


catalog = {str(e["candidate_id"]) for e in json.load(open(CATALOG))["entries"]}
pool = {str(x) for x in json.load(open(a.pool))}
gtc = json.load(open(a.gt_candidates))
g = json.load(open(a.first))
gts = [str(x["cid"]) for x in g["gts"]]
tried = set()
for f in [a.first] + list(a.tried):
    d = json.load(open(f))
    tried |= {str(x["cid"]) for x in d.get("gts", [])} | {str(x["cid"]) for x in d.get("rejected", [])}
near = {str(c) for x in g["gts"] for c in x.get("near_dup_090", [])}
mesh = {str(c) for x in g["gts"] for c in x.get("mesh_dups", [])}
CATS = ("StorageFurniture", "Table", "Refrigerator", "Microwave")
BASE = {c: sum(x["category"] == c for x in g["gts"]) for c in CATS}
N = a.n
raw = {c: N * BASE[c] / len(gts) for c in CATS}
quota = {c: math.floor(raw[c]) for c in CATS}
for c in sorted(CATS, key=lambda c: -(raw[c] - quota[c]))[: N - sum(quota.values())]:
    quota[c] += 1
lists = {}
excluded = {}
for c in CATS:
    ids = [
        x
        for x, v in gtc.items()
        if v["category"] == c
        and x not in DEV
        and x not in pool
        and x in catalog
        and (v["door_links"] or v["drawer_links"])
    ]
    excluded[c] = dict(
        tried=sorted(x for x in ids if x in tried),
        near_dup_or_same_mesh=sorted(x for x in ids if x not in tried and (x in near or x in mesh)),
    )
    lists[c] = [
        dict(cid=x, key=h("L-gt:" + x), door=bool(gtc[x]["door_links"]), drawer=bool(gtc[x]["drawer_links"]))
        for x in sorted(
            (x for x in ids if x not in tried and x not in near and x not in mesh), key=lambda x: h("L-gt:" + x)
        )
    ]
out = dict(
    n_new_gts=N,
    quota=quota,
    base_composition=BASE,
    order='sha256("L-gt:" + entry), ascending, per category',
    rule="first pass: in list order until the quota, 3 x quota tried, or the list ends; then the shortfall to the set size adds 1 to the quota of StorageFurniture, Table, Refrigerator in turn (lists that ended skipped), each continuing where it stopped with 3 x its new quota as the limit; stop at the set size",
    candidates=lists,
    excluded=excluded,
    excluded_tried_all=sorted(tried),
    excluded_near_dup_090_or_same_mesh_of_the_15=sorted(near | mesh),
    the_15_gts=gts,
    size_prior=g.get("size_prior"),
)
Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(dict(out=a.out, quota=quota, candidates={c: len(v) for c, v in lists.items()}, tried=len(tried))))
