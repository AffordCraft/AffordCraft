"""task_from_entry.task must give the same scene, asset entry and meta as make_tasks.py did for every task of a task table (CPU).
usage (runtime python): check_task_from_entry.py [<task dir>] [<pass_assets.json>]   (defaults: $POLICY_STUDIES_ROOT/tasks, pools/pass_assets.json)
"""

import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from task_from_entry import task
from study_paths import ROOT

T = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "tasks")
pool = json.load(open(sys.argv[2] if len(sys.argv) > 2 else ROOT / "pools/pass_assets.json"))
tj = json.load(open(T / "tasks.json"))
meta = json.load(open(T / "task_meta.json"))
bad = 0


def norm(x):
    return json.loads(json.dumps(x))


for tid, m in meta.items():
    r = pool[m["cid"]]
    noun = (r["uses"][0].get("noun") if r.get("uses") else None) or r.get("catalog_category") or "object"
    out = task(m["cid"], r, m["type"], noun, T / "baked")
    if out[0] is None:
        print("NO_TASK", tid, out[1])
        bad += 1
        continue
    t2, scene, ent, m2 = out
    ref_ent = (tj["articulated"] if m["type"] != "push_region" else tj["rigid"])[tid]
    keep = {k: v for k, v in m.items() if k not in ("split", "campaign")}
    diffs = [
        n
        for n, a, b in (
            ("tid", t2, tid),
            ("scene", norm(scene), tj["scenes"][tid]),
            ("entry", norm(ent), ref_ent),
            ("meta", norm(m2), keep),
        )
        if a != b
    ]
    if diffs:
        print("DIFF", tid, diffs)
        bad += 1
print("TASKS_IDENTICAL" if bad == 0 else f"MISMATCH {bad}", len(meta))
