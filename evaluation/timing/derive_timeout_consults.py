#!/usr/bin/env python3
"""Timing run (200 inputs): timed-out decomposition consults of one AffordCraft shard of the main configuration, the
first of the two steps that give the timeout records of the configuration with cached timeouts
(build_timeout_records.py is the second). CPU only, no CoACD runs; reads the shard's records, its build requests and its
post-run geometry cache, and writes nothing into them.

The main configuration logs per-level trials only for exported assets; for a failed materialization it keeps the
request, the reason and the wall time. This tool replays the shard's materializations, in the run's order, with the
semantics of the main configuration against the shard's post-run geometry cache, using construct_asset of
affordcraft/build.py (budget 500 s, as scripts/materialize_asset.py) with these stand-ins:
  - a level found in the post-run cache loads from it (read-only); if it is not in the warm list and is consulted
    for the first time in this replay, the run computed it: its recorded seconds are charged to the budget clock;
  - a level absent from the post-run cache can only have timed out (the one outcome the main configuration does not
    publish): the stand-in returns the timeout record of run_level and charges cap + OVERHEAD to the budget clock (no
    wait);
  - no timeout records are read or written (the main configuration retries every timeout).
Each modeled outcome (exported + USD sha256, or failure reason) is compared with the logged one; the timed-out consults
(cache key, level, cap, modeled remaining budget before the consult) are the material of the timeout records.
usage: derive_timeout_consults.py [--code DIR] <shard dir> <post-run cache> <warm list or -> <out dir> [<from>=<to> ...]
  <shard dir>       <run root>/affordcraft_<regime>_cache/shard<k> (per_input.jsonl and the build requests it names)
  <post-run cache>  <run root>/affordcraft_<regime>_cache/cache-shard<k> after the shard ended
  <warm list>       inputs/warm_levels.txt for a warm shard (the levels the shard's cache started with), - for a cold one
  <out dir>         <derive dir>/<regime>/shard<k> (the layout build_timeout_records.py reads)
  <from>=<to>       path prefixes rewritten in the logged request paths (records read on another machine)
  --code            directory that holds the affordcraft package (default: this repository)
writes <out dir>/derive.jsonl, one line per materialization."""
import argparse, hashlib, json, os, shutil, sys, time, traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--code", default=str(Path(__file__).resolve().parents[2]))
ap.add_argument("shard")
ap.add_argument("post_cache")
ap.add_argument("warm_list")
ap.add_argument("out")
ap.add_argument("maps", nargs="*")
args = ap.parse_args()
CODE, SHARD, POST, WARM_LIST, OUT = args.code, args.shard, args.post_cache, args.warm_list, args.out
MAPS = [m.split("=", 1) for m in args.maps]
# join(timeout=5) after a CoACD timeout; 16 of the 17 timeouts logged in the warm-cache exports of the timing run:
# 95.1-95.3 s at cap 90
OVERHEAD = 5.2
sys.path.insert(0, CODE)
import affordcraft.build as B  # noqa: E402
import numpy as np  # noqa: E402

# the budget clock (budget_clock, VIRTUAL_SECONDS) carries the charged seconds only with this switch; the stand-ins
# below keep the semantics of the main configuration (no timeout record is read or written)
B.CACHE_TIMED_OUT_LEVELS = True

WARM = set()
if WARM_LIST != "-":
    with open(WARM_LIST) as f:
        WARM = {l.strip() for l in f if l.strip()}
os.makedirs(OUT, exist_ok=True)
CUR = {"deadline": None, "consults": [], "computed": [], "keys": set()}
COMPUTED = set()
orig_load_level, orig_decompose_link = B.load_level, B.decompose_link


def load_level(cache, key, level):
    r = orig_load_level(POST, key, level)
    CUR["keys"].add(key)
    if r is not None:
        kl = f"{key}/level_{level}"
        if kl not in WARM and kl not in COMPUTED:
            COMPUTED.add(kl)
            s = float(r[1].get("seconds") or 0.0)
            B.VIRTUAL_SECONDS[0] += s
            CUR["computed"].append({"cache_key": key, "level": level, "seconds": s})
    return r


def key_of(source):
    return hashlib.sha256(
        np.asarray(source.vertices, dtype="<f8").tobytes()
        + np.asarray(source.faces, dtype="<i8").tobytes()
        + B.LEGACY_KEY_SALT
        + b";"
        + B.CASCADE_VERSION.encode()
    ).hexdigest()


def run_level(source, components, level, cap):
    rem = None if CUR["deadline"] is None else CUR["deadline"] - B.budget_clock()
    CUR["consults"].append(
        {
            "cache_key": key_of(source),
            "level": level["level"],
            "level_cap": level["cap_seconds"],
            "cap": cap,
            "remaining_before": rem,
        }
    )
    B.VIRTUAL_SECONDS[0] += cap + OVERHEAD
    return [], {
        "level": level["level"],
        "seconds": cap + OVERHEAD,
        "valid": False,
        "hull_count": None,
        "snapped_hulls": 0,
        "pass": False,
        "reason": "decomposition_level_timeout",
        "timeout": True,
    }


def decompose_link(link_collision, piece_meshes, cache, deadline=None):
    CUR["deadline"] = deadline
    return orig_decompose_link(link_collision, piece_meshes, cache, deadline)


B.load_level, B.run_level, B.decompose_link = load_level, run_level, decompose_link
B.load_timeout = lambda cache, key, level: None
B.publish_timeout = lambda *a, **k: None
B.log_negative = lambda *a, **k: None


def no_publish(*a, **k):
    raise RuntimeError("derive_must_not_publish")


B.publish_cache_dir = no_publish


def mapped(p):
    for a, b in MAPS:
        if p.startswith(a):
            return b + p[len(a) :]
    return p


def trials_of(asset):
    out = []
    for link, d in sorted((asset.get("collision_diagnostics") or {}).items()):
        for pc in d.get("pieces") or []:
            out.append(
                [
                    pc.get("cache_key"),
                    [
                        (t.get("level"), t.get("skipped"), bool(t.get("timeout")), t.get("valid"), t.get("pass"))
                        for t in pc.get("trials") or []
                    ],
                ]
            )
    return out


with open(SHARD + "/per_input.jsonl") as f:
    cases = [json.loads(l) for l in f if l.strip()]
todo = []  # every logged materialization of the shard, in the run's order (serial number of its build request)
for case in cases:
    for ai, a in enumerate(case.get("attempts") or []):
        for kind in ("asset", "repair"):
            logged = a.get(kind)
            if isinstance(logged, dict) and logged.get("request_file"):
                todo.append(
                    (
                        int(os.path.basename(logged["request_file"]).split("_")[1].split(".")[0]),
                        case["input_id"],
                        ai,
                        kind,
                        logged,
                    )
                )
todo.sort(key=lambda x: x[0])
res = open(OUT + "/derive.jsonl", "w")
idx = 0
t_start = time.time()
for serial, input_id, ai, kind, logged in todo:
    idx += 1
    CUR["consults"], CUR["computed"], CUR["deadline"], CUR["keys"] = [], [], None, set()
    req_path = mapped(logged["request_file"])
    rec = {
        "idx": idx,
        "serial": serial,
        "input_id": input_id,
        "attempt": ai,
        "kind": kind,
        "candidate_id": logged.get("candidate_id"),
        "request_file": req_path,
        "logged": {
            "exported": bool(logged.get("exported")),
            "sha256": logged.get("sha256"),
            "reason": logged.get("reason"),
            "wall_seconds": logged.get("total_materialization_wall_seconds"),
            "construct_seconds": logged.get("seconds"),
        },
    }
    out = OUT + f"/m{idx:04d}"
    if os.path.exists(out):
        shutil.rmtree(out)
    v0 = B.budget_clock()
    r0 = time.perf_counter()
    try:
        request = json.load(open(req_path))
        got = B.construct_asset(
            request["project"],
            request["candidate"],
            request["grounding"],
            request["task_metadata"],
            out,
            POST,
            request.get("repair_mode"),
            budget_seconds=500.0,
        )
        rec["modeled"] = {"exported": True, "sha256": got["sha256"], "reason": None}
        if logged.get("exported"):
            rec["trials_match"] = trials_of(got) == trials_of(logged)
    except Exception as exc:
        rec["modeled"] = {"exported": False, "sha256": None, "reason": repr(exc)}
        if "derive_must_not_publish" in repr(exc) or not os.path.exists(req_path):
            rec["modeled"]["traceback"] = traceback.format_exc()[-1500:]
    rec["modeled"]["budget_seconds_used"] = B.budget_clock() - v0
    rec["modeled"]["replay_real_seconds"] = time.perf_counter() - r0
    L, M = rec["logged"], rec["modeled"]
    rec["match"] = (L["exported"] == M["exported"]) and (
        (L["sha256"] == M["sha256"]) if L["exported"] else (str(L["reason"]) == str(M["reason"]))
    )
    rec["consults"], rec["computed"], rec["keys"] = CUR["consults"], CUR["computed"], sorted(CUR["keys"])
    res.write(json.dumps(rec) + "\n")
    res.flush()
    shutil.rmtree(out, ignore_errors=True)
res.close()
print(json.dumps({"shard": SHARD, "materializations": idx, "seconds": round(time.time() - t_start, 1)}), flush=True)
