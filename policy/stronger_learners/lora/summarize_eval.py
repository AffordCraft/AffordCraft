"""Summarise a scene evaluation directory (<out>/<variant>/<scene>/episode_*/episode.json) the way
../../scenes/vla_head/pipeline_steps.py eval_summary does: passed = independent scene_eval status,
stage1 = first goal reached. Writes <out>/eval_summary.json and prints the per-variant counts."""

import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
report = {"eval_dir": str(out), "variants": {}}
for vdir in sorted(p for p in out.iterdir() if p.is_dir() and p.name not in ("crashed",)):
    rows, per = [], {}
    for p in sorted(vdir.glob("*/episode_*/episode.json")):
        d = json.loads(p.read_text())
        goals = d["result"].get("goals", [])
        r = {
            "scene": d["scene"],
            "episode": d["index"],
            "seed": d["seed"],
            "status": d["result"]["status"],
            "failure_reason": d["result"].get("failure_reason"),
            "ticks": d.get("ticks"),
            "goals_ok": [bool(g.get("ok")) for g in goals],
            "stage1": bool(goals and goals[0].get("ok")),
            "video": (p.parent / "review.mp4").is_file(),
        }
        rows.append(r)
        c = per.setdefault(d["scene"], [0, 0, 0])
        c[0] += r["status"] == "passed"
        c[1] += 1
        c[2] += int(r["stage1"])
    if not rows:
        continue
    report["variants"][vdir.name] = {
        "episodes": len(rows),
        "passed": sum(r["status"] == "passed" for r in rows),
        "stage1_reached": sum(r["stage1"] for r in rows),
        "per_scene": {k: f"{v[0]}/{v[1]}" for k, v in per.items()},
        "per_scene_stage1": {k: f"{v[2]}/{v[1]}" for k, v in per.items()},
        "rows": rows,
    }
(out / "eval_summary.json").write_text(json.dumps(report, indent=1))
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in report["variants"].items()}))
