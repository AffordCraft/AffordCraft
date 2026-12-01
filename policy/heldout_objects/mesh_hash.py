"""Mesh hashes of every PartNet-Mobility entry (CPU, read-only): exact = sha256 over the sorted sha256 of its textured_objs/*.obj
files (the same geometry under another id), coarse = total vertex and face counts of those files. Then, for the held-out objects
and the held-out assets of the unseen-asset study, the entries sharing either hash and whether the index-similarity rule (> 0.9)
already has them. The hash table is the same-mesh table near_duplicates.mesh_dups reads (POLICY_MESH_HASH).
usage (runtime python): mesh_hash.py <out.json> [--gts <gt.json lines or the select_objects.py log>] [--tasks <task dir>]
"""

import argparse, hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "unseen_assets")]
from study_paths import ROOT, PARTNET as D

A = argparse.ArgumentParser()
A.add_argument("out")
A.add_argument("--gts", default="")
A.add_argument("--tasks", default=str(ROOT / "tasks"))
a = A.parse_args()
out = Path(a.out)
if out.exists():
    res = json.loads(out.read_text())
else:
    res = {}
    for d in sorted(D.iterdir()):
        if not d.name.isdigit():
            continue
        objs = sorted((d / "textured_objs").glob("*.obj")) if (d / "textured_objs").exists() else []
        hs = []
        nv = nf = 0
        for f in objs:
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                for line in fh:
                    h.update(line)
                    nv += line.startswith(b"v ")
                    nf += line.startswith(b"f ")
            hs.append(h.hexdigest())
        res[d.name] = dict(
            exact=hashlib.sha256("".join(sorted(hs)).encode()).hexdigest() if hs else None,
            coarse=f"{nv}:{nf}" if hs else None,
            files=len(objs),
        )
    out.write_text(json.dumps(res))
from near_duplicates import sim

ex = {}
co = {}
for c, v in res.items():
    if v["exact"]:
        ex.setdefault(v["exact"], []).append(c)
    if v["coarse"]:
        co.setdefault(v["coarse"], []).append(c)
dup_groups = [g for g in ex.values() if len(g) > 1]
print(
    json.dumps(
        dict(
            entries=len(res),
            exact_duplicate_groups=len(dup_groups),
            entries_in_them=sum(map(len, dup_groups)),
            coarse_groups=sum(len(g) > 1 for g in co.values()),
        )
    )
)


def report(cid, label):
    v = res.get(cid)
    if not v or not v["exact"]:
        return dict(cid=cid, label=label, hashed=False)
    same = [c for c in ex[v["exact"]] if c != cid]
    like = [c for c in co[v["coarse"]] if c != cid]
    return dict(
        cid=cid,
        label=label,
        exact_dups=[(c, None if sim(cid, c) is None else round(sim(cid, c), 3)) for c in same],
        coarse_dups=[(c, None if sim(cid, c) is None else round(sim(cid, c), 3)) for c in like],
        not_caught_by_090=[c for c in set(same + like) if (sim(cid, c) or 0) <= 0.9],
    )


rows = []
if a.gts:
    for l in open(a.gts):
        l = l.strip()
        if l.startswith("{") and '"gt"' in l and '"f"' in l:
            rows.append(report(json.loads(l)["gt"], "heldout_object"))
meta = json.load(open(Path(a.tasks) / "task_meta.json"))
held = sorted({m["cid"] for m in meta.values() if m["split"] == "heldout" and m["cid"].isdigit()})
train = {m["cid"] for m in meta.values() if m["split"] == "train"}
for c in held:
    r = report(c, "unseen_heldout")
    r["dups_in_train"] = [x for x, _ in r.get("exact_dups", []) + r.get("coarse_dups", []) if x in train]
    rows.append(r)
print(
    json.dumps(
        dict(
            heldout_objects_with_dups=[
                r for r in rows if r["label"] == "heldout_object" and (r.get("exact_dups") or r.get("coarse_dups"))
            ],
            unseen_heldout_with_dups_in_train=[
                r for r in rows if r["label"] == "unseen_heldout" and r.get("dups_in_train")
            ],
            not_caught_by_090=[(r["cid"], r["not_caught_by_090"]) for r in rows if r.get("not_caught_by_090")],
        ),
        indent=0,
    )
)
