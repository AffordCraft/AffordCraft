#!/usr/bin/env python3
"""Timing run (200 inputs): the timeout records of the configuration with cached timeouts, from the timed-out consults
that derive_timeout_consults.py found in every warm and cold shard of the main configuration.

Rules:
  1. Only materializations whose replay reproduces the log are used (exported: same per-level trials; failed: same
     reason). Every other materialization contributes nothing.
  2. Each timed-out consult gives a lower bound of the cap it exceeded: the level's full cap when the modeled remaining
     budget before the consult is at least the full cap + E (E = 15 s, model error allowance); otherwise
     min(full cap, modeled remaining - E). Bounds below 8 s (MIN_LEVEL_SECONDS) give no record.
  3. Per (cache key, level): the largest bound over all consults; elapsed = bound + 5.2 s (the join wait after a
     CoACD timeout; 16 of the 17 timeouts logged in the warm-cache exports: 95.1-95.3 s at cap 90).
  4. No record for a level that has an audited result in any of the 25 post-run caches of the main configuration's
     warm shards (the warm run computed it).
  5. The same records go into every shard's cache of the timing run (prepare_timing_shard.py, through
     scripts/install_timeout_records.py).
usage: build_timeout_records.py <derive dir> <run root> <out dir>
  <derive dir>  <regime>/shard<k>/derive.jsonl of every warm and cold shard of the main configuration
  <run root>    the timing run whose main-configuration warm shards ran (shard<k>.wall.json, cache-shard<k>)
writes <out dir>/timeout_records.jsonl (one record per line, sorted by cache key and level: the format of
analysis/results/campaign_cached_timeouts/timeout_records.jsonl), <out dir>/summary.json (counts) and
<out dir>/details.json (dropped levels; evidence per record: regime, shard, request serial, bound)."""
import collections, glob, hashlib, json, os, sys
from pathlib import Path

DER, RUN, OUT = sys.argv[1:4]
E, OVERHEAD, MIN_S = 15.0, 5.2, 8.0
plan = json.load(open(RUN + "/inputs/plan.json"))
label = plan["affordcraft"]["labels"]["main"]["warm"]
shards = sorted(json.load(open(f))["shard"] for f in glob.glob(f"{RUN}/{label}/shard*.wall.json"))
warm_caches = [f"{RUN}/{label}/cache-shard{k}" for k in shards]
assert len(warm_caches) == plan["affordcraft"]["regimes"]["warm"]["shards"] and all(
    os.path.isdir(c) for c in warm_caches
), warm_caches
rows = {"warm": [], "cold": []}
for f in sorted(glob.glob(DER + "/*/shard*/derive.jsonl")):
    reg, shard = Path(f).parent.parent.name, int(Path(f).parent.name[5:])
    for l in open(f):
        r = json.loads(l)
        r["reg"], r["shard"] = reg, shard
        rows[reg].append(r)


def usable(r):
    return (r["logged"]["exported"] and r["modeled"]["exported"] and r.get("trials_match")) or (
        not r["logged"]["exported"] and r["match"]
    )


rec = {}
n_cons = collections.Counter()
unusable = collections.Counter()
for reg, rs in rows.items():
    for r in rs:
        if not usable(r):
            unusable[reg] += 1
            continue
        for c in r["consults"]:
            full = c["level_cap"]
            rem = c["remaining_before"]
            lb = full if rem is not None and rem >= full + E else min(full, (rem if rem is not None else 0) - E)
            n_cons[(reg, "full" if lb == full else ("bound" if lb >= MIN_S else "none"))] += 1
            if lb < MIN_S:
                continue
            k = (c["cache_key"], c["level"])
            e = rec.setdefault(k, {"limit": 0.0, "full_cap": full, "evidence": []})
            e["limit"] = max(e["limit"], lb)
            e["evidence"].append([reg, r["shard"], r["serial"], round(lb, 1)])
dropped = []
for key, level in list(rec):
    if any(os.path.exists(f"{c}/{key}/level_{level}/result.json") for c in warm_caches):
        dropped.append(f"{key}/level_{level}")
        del rec[(key, level)]
os.makedirs(OUT, exist_ok=False)
with open(OUT + "/timeout_records.jsonl", "x") as f:
    for (key, level), e in sorted(rec.items()):
        body = {
            "level": level,
            "limit_seconds": round(e["limit"], 3),
            "elapsed_seconds": round(e["limit"] + OVERHEAD, 3),
            "cache_key": key,
            "cascade": "decomposition-cascade-v2",
            "record": "timeout-record-v1",
            "source": "derived_from_timing_run_logs",
            "full_cap_seconds": e["full_cap"],
        }
        f.write(json.dumps(body, sort_keys=True) + "\n")
# coverage of the warm shards' consults by the records
cov = collections.Counter()
for r in rows["warm"]:
    if not usable(r):
        continue
    for c in r["consults"]:
        e = rec.get((c["cache_key"], c["level"]))
        if e is not None and e["limit"] >= c["cap"]:
            cov["covered"] += 1
        else:
            cov[
                (
                    "dropped (computed in a warm shard)"
                    if f"{c['cache_key']}/level_{c['level']}" in dropped
                    else "not covered (bound below cap)"
                )
            ] += 1
summary = {
    "records": len(rec),
    "records_by_level": dict(collections.Counter(l for (_, l) in rec)),
    "records_full_cap": sum(1 for e in rec.values() if e["limit"] >= e["full_cap"]),
    "records_from": dict(collections.Counter("+".join(sorted({x[0] for x in e["evidence"]})) for e in rec.values())),
    "dropped_computed_in_warm_shards": len(dropped),
    "consults_by_bound": {f"{a} {b}": v for (a, b), v in n_cons.items()},
    "unusable_materializations": dict(unusable),
    "materializations": {k: len(v) for k, v in rows.items()},
    "warm_consult_coverage": dict(cov),
    "records_sha256": hashlib.sha256(open(OUT + "/timeout_records.jsonl", "rb").read()).hexdigest(),
    "parameters": {"E_seconds": E, "overhead_seconds": OVERHEAD, "min_level_seconds": MIN_S},
}
json.dump(summary, open(OUT + "/summary.json", "w"), indent=1)
json.dump(
    {"dropped": dropped, "evidence": {f"{k}/level_{l}": e["evidence"] for (k, l), e in sorted(rec.items())}},
    open(OUT + "/details.json", "w"),
)
print(json.dumps(summary, indent=1))
