#!/usr/bin/env python3
"""Scale file of the ours_scaled condition of the real-robot runs; the rule text is in scaling_rule.json.

  python scaling.py --records PER_INPUT.jsonl [...] --measured SIZES.json --out SCALE_FILE [--id-prefix franka_]

AffordCraft's delivered asset of each measured object, scaled uniformly so that its largest dimension equals the
object's measured one: k = max(measured sizes) / max(grounding.size_m), the size estimate the delivered asset was built
to. An object whose run record is not a physical pass with a selected asset is not delivered. SIZES.json: {"source":
"where the numbers come from", "objects": {"<id>": {"width": 0.5, "depth": ..., "height": ...}, ...}} in metres.
PER_INPUT.jsonl: per-input records of the pipeline run on the objects' photographs (input_id = prefix + object id;
status, selected_asset, grounding.size_m, failure_reason); a later record of an input replaces an earlier one.

asset_to_motion.py recomputes k from the asset data and stops when it differs from the listed k by more than 5e-4."""
import argparse
import json
from pathlib import Path

RULE = Path(__file__).resolve().parent / "scaling_rule.json"


def write(doc, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
        f.write("\n")


def scaled(a):
    sizes = json.load(open(a.measured, encoding="utf-8"))
    MEASURED = sizes["objects"]
    recs = {}
    for f in a.records:
        for s in open(f, encoding="utf-8"):
            if s.strip():
                r = json.loads(s)
                recs[r["input_id"]] = r
    objs = []
    for oid, m in MEASURED.items():
        r = recs.get(a.id_prefix + oid)
        mmax = max(m.values())
        if r is None or r.get("status") != "physical_pass" or not r.get("selected_asset"):
            objs.append(
                dict(
                    id=oid,
                    delivered=False,
                    on_robot=False,
                    measured_m=m,
                    measured_max_m=mmax,
                    record=f"{(r or {}).get('status')} ({(r or {}).get('failure_reason')})",
                )
            )
            continue
        est = float(max((r.get("grounding") or {})["size_m"]))
        objs.append(
            dict(
                id=oid,
                delivered=True,
                on_robot=True,
                measured_m=m,
                measured_max_m=mmax,
                estimated_max_m=est,
                k=round(mmax / est, 6),
            )
        )
    rule = json.load(open(RULE, encoding="utf-8"))["scaled"]
    write(dict(schema="scaled-rule/1", rule=rule, measured_source=sizes["source"], objects=objs), a.out)
    print(
        json.dumps(
            [
                {k: o.get(k) for k in ("id", "delivered", "measured_max_m", "estimated_max_m", "k", "record")}
                for o in objs
            ]
        )
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--records", nargs="+", required=True, help="per-input records of the pipeline run (per_input.jsonl)"
    )
    ap.add_argument("--measured", required=True, help="measured outer sizes of the objects (SIZES.json)")
    ap.add_argument("--id-prefix", default="franka_", help="input_id of an object = prefix + object id")
    ap.add_argument("--out", required=True, help="scale file to write")
    scaled(ap.parse_args())


if __name__ == "__main__":
    main()
