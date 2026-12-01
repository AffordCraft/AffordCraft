#!/usr/bin/env python3
"""Cross file of the cross condition of the real-robot runs. Part groups: same part type and motion; doors and lids
also the same measured hinge side. Members sorted by photo file name; each object gets the delivered asset of the next
member (the last one the first one's), scaled to its own measured largest dimension: k = measured_max_m / the largest
extent of the partner's delivered asset. A group of one object gets no cross.

  python cross_rule.py --spec SPEC.json --out CROSS_FILE

SPEC.json: {"groups": [{"name": "...", "members": [{"id": "...", "photo": "file name",
"params": "path of the <id>__ours.json asset data", "measured_max_m": 0.24, "measured_source": "..."}, ...]}, ...]}
The cross file names the partner's asset data file without a path (partner_params_file); asset_to_motion.py finds it
with --partner-dir, so the cross file is the same wherever it is used."""
import os
import argparse
import json

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--spec", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
spec = json.load(open(a.spec, encoding="utf-8"))
objs, groups = [], []
for g in spec["groups"]:
    mem = sorted(g["members"], key=lambda m: m["photo"])
    groups.append(dict(name=g["name"], order=[m["id"] for m in mem]))
    for i, m in enumerate(mem):
        e = dict(
            id=m["id"],
            group=g["name"],
            photo=m["photo"],
            measured_max_m=m["measured_max_m"],
            measured_source=m.get("measured_source"),
        )
        if len(mem) < 2:
            e.update(partner=None, note="only object of its group: no cross")
        else:
            p = mem[(i + 1) % len(mem)]
            d = json.load(open(p["params"], encoding="utf-8"))
            ext = max(d["vertex_extent"]) * float(d.get("asset_only_scale", 1.0))
            e.update(
                partner=p["id"],
                partner_photo=p["photo"],
                partner_params_file=os.path.basename(p["params"]),
                partner_candidate_id=(d.get("source") or {}).get("candidate_id"),
                partner_extent_m=ext,
                k=round(m["measured_max_m"] / ext, 6),
            )
        objs.append(e)
rule = dict(
    groups="same part type and motion; doors and lids also the same measured hinge side",
    order="members sorted by photo file name",
    partner="each object uses the delivered asset of the next member; the last one uses the first one's",
    k="measured_max_m of this object / the largest extent of the partner's delivered asset (vertex_extent times its "
    "asset_only_scale); checked again at generation within 1 mm and 5e-4",
    implementation="asset_to_motion.py --cross (partner_params_file looked up in --partner-dir): the partner asset's "
    "asset_only_scale multiplied by k, then the same code as for ours with this object's own entry of objects.json "
    "(task, part position, finger closing direction)",
    not_used="per-axis scaling; any number of the partner object other than its delivered asset",
)
doc = dict(schema="cross-rule/1", rule=rule, groups=groups, objects=objs)
with open(a.out, "w", encoding="utf-8") as f:
    json.dump(doc, f, indent=1, ensure_ascii=False)
    f.write("\n")
print(json.dumps([{k: o.get(k) for k in ("id", "group", "partner", "partner_extent_m", "k")} for o in objs]))
