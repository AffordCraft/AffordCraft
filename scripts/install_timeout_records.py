#!/usr/bin/env python3
"""Install the timeout records of the Table 1 run into a geometry cache.

The configuration with cached timeouts (ConstructionPolicy.cache_timed_out_levels, affordcraft/build.py) ran on the
geometry cache of the main campaign plus 687 timeout records derived from the decomposition logs of the timing run.
Each record says that one decomposition level of one source geometry ran past `limit_seconds`; a request for that
level at the same or a shorter cap then returns the timeout at once. This script writes every record as
<cache>/<cache_key>/level_<level>.timeout.json, the file the build module reads, and keeps an existing record whose
limit is the same or longer (the rule of build.publish_timeout). It changes nothing else in the cache.

Example:
    python scripts/install_timeout_records.py --cache runs/geometry_cache
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from affordcraft.build import CASCADE_VERSION, NEGATIVE_CACHE_VERSION  # noqa: E402

RECORDS = ROOT / "analysis/results/campaign_cached_timeouts/timeout_records.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="geometry cache folder (run_pipeline.py --geometry-cache)")
    ap.add_argument("--records", default=str(RECORDS), help="timeout records, one JSON object per line")
    args = ap.parse_args()
    rows = [json.loads(line) for line in Path(args.records).read_text(encoding="utf-8").splitlines() if line.strip()]
    keys = {(r["cache_key"], r["level"]) for r in rows}
    if len(keys) != len(rows):
        raise SystemExit("more than one record for a cache key and level")
    written = kept = 0
    for r in rows:
        if r["cascade"] != CASCADE_VERSION or r["record"] != NEGATIVE_CACHE_VERSION:
            raise SystemExit(f"record of another cascade or record version: {r['cache_key']} level {r['level']}")
        folder = Path(args.cache) / r["cache_key"]
        path = folder / f"level_{r['level']}.timeout.json"
        if path.exists() and json.loads(path.read_text())["limit_seconds"] >= r["limit_seconds"]:
            kept += 1
            continue
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / f"level_{r['level']}.timeout.json.tmp-{os.getpid()}-{time.time_ns()}"
        tmp.write_text(json.dumps(r, indent=2))
        os.replace(tmp, path)
        written += 1
    print(json.dumps({"records": len(rows), "written": written, "kept_existing": kept, "cache": str(args.cache)}))


if __name__ == "__main__":
    main()
