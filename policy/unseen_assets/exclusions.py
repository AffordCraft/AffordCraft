"""Every pool entry that got no task in the task table, one row each, with the rule that left it out and the measured value
(CPU): development entry; push: needs a scale below 0.5 to fit the workcell (value = that scale, built longest side), shape
(shortest horizontal side < 3 cm, height < 2 cm or height > 3 x shortest side), mass outside 5 g - 3 kg; door/drawer: the part
rules of task_rules.py.
usage (runtime python): exclusions.py [<pass_assets.json>] [<task dir>] -> <task dir>/exclusions_by_entry.json"""

import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from task_rules import *
from study_paths import ROOT

pool = json.load(open(sys.argv[1] if len(sys.argv) > 1 else ROOT / "pools/pass_assets.json"))
T = Path(sys.argv[2] if len(sys.argv) > 2 else ROOT / "tasks")
kept = {m["cid"] for m in json.load(open(T / "task_meta.json")).values()}
rows = []
for cid, r in sorted(pool.items()):
    if cid in kept:
        continue
    row = dict(
        cid=cid,
        category=r.get("catalog_category"),
        noun=(r.get("uses") or [{}])[0].get("noun"),
        campaign=(r.get("uses") or [{}])[0].get("campaign"),
    )
    if "error" in r:
        rows.append(dict(row, reason="inventory_error", detail=r["error"][:120]))
        continue
    if cid in DEV:
        rows.append(dict(row, reason="development_entry"))
        continue
    mov = [j for j in r["joints"] if j["type"] in ("revolute", "prismatic")]
    e0 = E(r["bounds_collision"])
    row["built_extent_m"] = [round(float(x), 3) for x in e0]
    if not mov:
        s = min(1.0, 0.18 / max(e0[:2]), 0.28 / e0[2])
        e = e0 * s
        h = sorted(e[:2])
        m = sum(l["mass"] or 0 for l in r["links"].values()) * s**3
        t, why = rigid_task(cid, r)
        rows.append(
            dict(
                row,
                reason=why,
                scale_needed=round(float(s), 3),
                scaled_extent_m=[round(float(x), 3) for x in e],
                scaled_mass_kg=round(float(m), 4),
            )
        )
        continue
    whys = [articulated_task(cid, r, k)[1] for k in ("close_door", "close_drawer")]
    rows.append(dict(row, reason="articulated:" + "/".join(whys)))
summ = {}
for x in rows:
    summ[x["reason"]] = summ.get(x["reason"], 0) + 1
(T / "exclusions_by_entry.json").write_text(json.dumps(dict(counts=summ, rows=rows), indent=0))
print(json.dumps(summ))
