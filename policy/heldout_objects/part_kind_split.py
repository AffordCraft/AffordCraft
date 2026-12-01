"""Category-random control, split by whether the drawn entry has a part of the needed kind (CPU, read only).

A part of the needed kind: the part rule of task_rules.py (choose_part(analyze_articulated(row, kind), kind): a door on a
vertical hinge for close_door, a horizontal slide for close_drawer; the rule every source's task uses) finds a part on the
asset's inventory row, in the object's task kind.
 - drawn entry: has_part of the taken category-random build of each object (secondary.randcat_asset_errors.rows of
   category_random_analysis.py's summary.json; an object without a taken build has no such part);
 - method's asset: has_part of source ours (category-only instruction) in each set's asset_metrics/per_source.jsonl
   (source_tables.py metrics).
Success: per_gt of the same summary.json, [passed, episodes, render failures] per object and source: randcat from the drawn
entries' heads, ours from the first set's re-evaluation and the second set's own evaluation (the basis of the
category-random comparison); an object on which a source has no policy counts as 10 failures; render failures are left out
of the denominators. Printed for the objects whose drawn entry has such a part and for the other objects.
usage: part_kind_split.py <category-random summary.json> <first set root> <second set root>"""

import json, sys
from pathlib import Path

S = json.load(open(sys.argv[1]))
pg = S["per_gt"]
drawn = {f"{r['set']}:{r['gt']}": bool(r["has_part"]) for r in S["secondary"]["randcat_asset_errors"]["rows"]}
method = {}
for name, root in (("first", sys.argv[2]), ("second", sys.argv[3])):
    for l in open(Path(root) / "asset_metrics/per_source.jsonl"):
        r = json.loads(l)
        if r["source"] == "ours":
            method[f"{name}:{r['gt']}"] = bool(r["has_part"])
if set(method) != set(pg) or not set(drawn) <= set(pg):
    raise SystemExit(
        f"objects differ: summary per_gt {len(pg)}, drawn entries {len(drawn)}, method assets {len(method)}"
    )
drawn = {x: drawn.get(x, False) for x in pg}


def success(objs, src):
    k = sum(pg[x][src][0] for x in objs)
    n = sum(pg[x][src][1] - pg[x][src][2] for x in objs)
    return dict(success=f"{k}/{n}", rate=round(k / n, 4) if n else None)


withp = sorted(x for x in pg if drawn[x])
other = sorted(x for x in pg if not drawn[x])
print(
    json.dumps(
        dict(
            objects=len(pg),
            drawn_entry_with_part=len(withp),
            method_asset_with_part=sum(method.values()),
            objects_where_drawn_entry_has_part=dict(
                objects=len(withp), ids=withp, randcat=success(withp, "randcat"), ours=success(withp, "ours")
            ),
            other_objects=dict(objects=len(other), randcat=success(other, "randcat"), ours=success(other, "ours")),
        ),
        indent=1,
    )
)
