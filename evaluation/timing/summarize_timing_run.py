#!/usr/bin/env python3
"""Timing run (200 inputs): summary and per-input rows of a run root (summarize_clean_timing.py of the 32-input clean
timing run generalized to any sample, AffordCraft configuration and machine set). Runs after every machine's JSON, log and
monitor files are in the run root.
usage: summarize_timing_run.py --root <run root> [--gate-machines m1 m2 ...]
writes <run root>/summary/timing_summary_<stamp>.json and timing_summary_latest.json, summary/per_input.jsonl (one row
per method or configuration and input: the format of analysis/results/timing_run/per_input.jsonl) and
summary/one_time.json (the format of analysis/results/timing_run/one_time.json).

AffordCraft (<run root>/<label>/shard*/per_input.jsonl of every configuration and regime of plan.json, written by
scripts/run_pipeline.py): the first record per input in shard order (a re-run shard only holds inputs its aborted shard
left without a record), inputs in sample order. Per input: E2E = total_wall_seconds; the phase runtimes grouped as in the
campaign metrics (perception = grounding + retrieval + multimodal_ranking; adaptation = asset_construction + repair;
validation = construction_physics + final_physics); articulated joints = movable joints of the selected asset of a
physical pass (len(selected_asset.expected_joint_axes_world)); the geometry-cache use of its construction attempts; the
CPU type of the machine that ran its shard (prep record). GPU minutes per pass = sum(E2E) / passes.
External methods: evaluation/aggregate/aggregate_external.py is imported and pointed at this run root, so stage medians,
E2E (native / adapted path), peak memory and verdict precedence follow the definitions of the registered runs; no
finalization record applies. Gate verdicts come from gates/<machine>/<method>/cases; PAct, TRELLIS.2 and PartCrafter
(Y-up exports) count only with the upright gate, gates/<machine>/<method>-upright/cases (evaluation/gate/regate_upright.py,
up_rule.json per case). Lane walls (lane.wall.json, model loading included) give the worker seconds per input of one
exclusive GPU; GPU memory and energy come from the 1-s nvidia-smi samples monitor/<host>_gpu.csv of the machine named in
each wall record."""
import argparse, csv, glob, hashlib, json, math, os, re, statistics as st, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "evaluation/aggregate"))
import aggregate_external as AX  # noqa: E402

RUN = None
PLAN = None
SAMPLE = []
GROUPS = {
    "perception": ("grounding", "retrieval", "multimodal_ranking"),
    "adaptation": ("asset_construction", "repair"),
    "validation": ("construction_physics", "final_physics"),
}
EXT = {
    "physx-anything-v0.1": "physx-anything",
    "pact-v0.1": "pact",
    "partcrafter-v0.1": "partcrafter",
    "trellis2-4b-v0.1": "trellis2",
}
GATE_MACHINES = ()
# PAct, TRELLIS.2 and PartCrafter export Y-up: their verdicts and gate times come only from the upright gate
# (evaluation/gate/regate_upright.py --track upright, upaxis_rule.json: Rx+90; trees gates/<machine>/<method>-upright,
# up_rule.json per case)
UPRIGHT = {"pact", "partcrafter", "trellis2"}
# totals of the library pre-build's per-item logs (geometry of the library entries built once, reused)
PREWARM = {"items": 18236, "process_hours": 635.2, "threads_per_process": 6}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


RULE_SHA = sha(REPO / "evaluation/gate/upaxis_rule.json")


def gate_dir(meth):
    return f"{meth}-upright" if meth in UPRIGHT else meth


def med(v):
    return round(st.median(v), 1) if v else None


def mean(v):
    return round(st.mean(v), 1) if v else None


def p95(v):
    return round(sorted(v)[max(0, int(math.ceil(0.95 * len(v))) - 1)], 1) if v else None


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def walls(pattern):
    out = []
    for f in sorted(glob.glob(str(RUN / pattern))):
        d = load(f)
        if d:
            d["_file"] = os.path.relpath(f, RUN)
            out.append(d)
    return out


MON = {}


def monitor(host):
    """1-s nvidia-smi samples of one machine: monitor/<host>_gpu.csv, rows 'timestamp, index, memory.used,
    utilization.gpu, power.draw' (nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw
    --format=csv,noheader -l 1)"""
    if host not in MON:
        rows = []
        f = RUN / f"monitor/{host}_gpu.csv"
        if f.exists():
            for row in csv.reader(open(f)):
                try:
                    ts = time.mktime(time.strptime(row[0].strip().split(".")[0], "%Y/%m/%d %H:%M:%S"))
                    rows.append(
                        (
                            ts,
                            int(row[1]),
                            float(row[2].split()[0]),
                            float(row[4].split()[0]) if len(row) > 4 and row[4].strip()[0].isdigit() else None,
                        )
                    )
                except Exception:
                    continue
        MON[host] = rows
    return MON[host]


def window(host, gpu, t0, t1):
    """nvidia-smi samples (1 s) of one GPU inside [t0, t1]: peak memory in use (GiB) and energy (Wh, sum of 1 s power samples)."""
    v = [(m, w) for ts, i, m, w in monitor(host) if i == gpu and t0 <= ts <= t1]
    if not v:
        return {"peak_gib": None, "energy_wh": None, "samples": 0}
    return {
        "peak_gib": round(max(m for m, _ in v) / 1024, 1),
        "energy_wh": round(sum(w or 0 for _, w in v) / 3600, 1),
        "samples": len(v),
    }


def cpu_type(model):
    """'Zen 3' / 'Zen 4' from an AMD EPYC model name: the last digit of the model number is the generation (7xx3 Zen 3,
    9xx4 Zen 4); None for other CPUs"""
    m = re.search(r"EPYC\s+\d\w\w(\d)\b", model or "")
    return f"Zen {m.group(1)}" if m else None


def cache_builds(r):
    """geometry-cache use of one input: every convex-decomposition level tried for a collision piece in the input's
    construction attempts (attempts[].asset.collision_diagnostics.<link>.pieces[].trials, affordcraft/build.py): a
    trial loaded from the geometry cache carries from_cache, a built one its build seconds"""
    tr = []

    def walk(o):
        if isinstance(o, dict):
            if isinstance(o.get("trials"), list):
                tr.extend(t for t in o["trials"] if isinstance(t, dict))
            for k, v in o.items():
                if k != "trials":
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(r.get("attempts") or [])
    built = [t for t in tr if not t.get("from_cache")]
    return {
        "materializations": sum(1 for a in r.get("attempts") or [] if a.get("asset")),
        "level_trials": len(tr),
        "from_cache": len(tr) - len(built),
        "built": len(built),
        "built_seconds": round(sum(float(t.get("seconds") or 0) for t in built), 1),
    }


def ours(label):
    """one AffordCraft configuration and regime: <run root>/<label>/"""
    if not (RUN / label).is_dir():
        return None
    rows = []
    for f in sorted(
        glob.glob(str(RUN / f"{label}/shard*/per_input.jsonl")), key=lambda x: int(Path(x).parent.name[5:])
    ):
        for l in open(f):
            if l.strip():
                r = json.loads(l)
                r["_shard"] = Path(f).parent.name
                rows.append(r)
    seen = {}
    for r in rows:
        seen.setdefault(r["input_id"], r)  # a re-run shard only holds inputs its aborted shard left without a record
    rows = [seen[s] for s in SAMPLE if s in seen]
    if not rows:
        return None
    g = {}
    for name, ph in GROUPS.items():
        v = [
            sum(p["runtime_seconds"] for p in r.get("phase_timings") or [] if p["phase"] in ph)
            for r in rows
            if any(p["phase"] in ph for p in r.get("phase_timings") or [])
        ]
        g[name] = {"median": med(v), "mean": mean(v), "n": len(v)}
    w = [r["total_wall_seconds"] for r in rows if r.get("total_wall_seconds") is not None]
    passes = sum(1 for r in rows if r.get("physical_pass"))
    art = lambda r: (
        len(((r.get("selected_asset") or {}).get("expected_joint_axes_world")) or {})
        if r.get("physical_pass") is True
        else 0
    )
    sw = walls(f"{label}/shard*.wall.json")
    shard_wall = sum(d["end_unix"] - d["start_unix"] for d in sw)
    prep = [load(p) for p in sorted(glob.glob(str(RUN / f"{label}/prep-shard*.json")))]
    cpu = {f"shard{p['shard']}": cpu_type(p.get("cpu_model")) for p in prep if p}
    phases = sorted({p["phase"] for r in rows for p in r.get("phase_timings") or []})
    cb = {r["input_id"]: cache_builds(r) for r in rows}
    ct = {k: sum(c[k] for c in cb.values()) for k in ("materializations", "level_trials", "from_cache", "built")}
    return {
        "n": len(rows),
        "of": len(SAMPLE),
        "passes": passes,
        "articulated_passes": sum(1 for r in rows if art(r) > 0),
        "cache_builds": dict(
            ct,
            built_hours=round(sum(c["built_seconds"] for c in cb.values()) / 3600, 2),
            hit_fraction=round(ct["from_cache"] / ct["level_trials"], 3) if ct["level_trials"] else None,
            inputs_without_build=sum(1 for c in cb.values() if c["level_trials"] and not c["built"]),
            note="per convex-decomposition level trial of every collision piece in the construction attempts (build.py trials)",
        ),
        "status_counts": {s: sum(1 for r in rows if r["status"] == s) for s in sorted({r["status"] for r in rows})},
        "group": g,
        "phases_seen": phases,
        "failure_reasons": {
            x: sum(1 for r in rows if r.get("failure_reason") == x)
            for x in sorted({str(r.get("failure_reason")) for r in rows if r.get("failure_reason")})
        },
        "e2e_median": med(w),
        "e2e_mean": mean(w),
        "e2e_p95": p95(w),
        "e2e_max": round(max(w), 1) if w else None,
        "e2e_sum_hours": round(sum(w) / 3600, 2),
        "gpu_min_per_pass": round(sum(w) / 60 / passes, 1) if passes else None,
        "shards": [
            dict(
                {
                    k: d.get(k)
                    for k in (
                        "shard",
                        "gpu",
                        "host",
                        "gpu_name",
                        "exp_path",
                        "start_unix",
                        "end_unix",
                        "exit_code",
                        "inputs",
                        "_file",
                    )
                },
                monitor=window(d.get("host"), d["gpu"], d["start_unix"], d["end_unix"]),
            )
            for d in sw
        ],
        "shard_wall_hours": round(shard_wall / 3600, 2),
        "shard_wall_seconds_per_input": round(shard_wall / len(rows), 1) if sw else None,
        "cache": [
            {
                k: (p or {}).get(k)
                for k in (
                    "shard",
                    "linked_levels",
                    "linked_level_list_sha256",
                    "timeout_records_installed",
                    "snapshot_seconds",
                    "cpu_quota",
                    "memory_limit_bytes",
                    "nproc",
                    "cpu_model",
                    "loadavg",
                    "gpu_query",
                    "compute_apps_before",
                )
            }
            for p in prep
        ],
        "rows": [
            {
                "input_id": r["input_id"],
                "cpu": cpu.get(r["_shard"]),
                "status": r["status"],
                "physical_pass": r.get("physical_pass"),
                "articulated_joints": art(r),
                "total_wall_seconds": r.get("total_wall_seconds"),
                "groups": {
                    n: round(sum(p["runtime_seconds"] for p in r.get("phase_timings") or [] if p["phase"] in ph), 2)
                    for n, ph in GROUPS.items()
                },
                "cache": cb[r["input_id"]],
                "shard": r["_shard"],
            }
            for r in rows
        ],
    }


def collect_omni():
    rep = {}
    for f in glob.glob(str(RUN / "physx-omni/lane-*/native_representation/cases/*/native_representation_result.json")):
        d = AX.load_json(f)
        if not d:
            continue
        t = AX.load_json(os.path.join(os.path.dirname(f), "timing.json")) or {}
        rep[d["source_id"]] = {
            "rev": "timing",
            "emitted": bool(d.get("native_representation_emitted")),
            "parts": d.get("part_count"),
            "seconds": d.get("runtime_seconds"),
            "peak_gib": (t.get("peak_memory_bytes") or 0) / 2**30,
            "error": None if d.get("native_representation_emitted") else str(d.get("failure_reason"))[:120],
            "stages": (
                {"representation_seconds": d.get("runtime_seconds")}
                if isinstance(d.get("runtime_seconds"), (int, float))
                else {}
            ),
            "dups": [],
        }
    geo = {}
    for f in sorted(glob.glob(str(RUN / "physx-omni/lane-*/native_geometry*/cases/*/native_asset_result.json"))):
        d = AX.load_json(f)
        if not d:
            continue
        sid = d["source_id"]
        fr = " ".join(str(x) for x in (d.get("failure_reason") or []))
        man = AX.load_json(os.path.join(os.path.dirname(f), "native_manifest.json"))
        oom = "OutOfMemoryError" in fr and not d.get("asset_emitted")
        geo.setdefault(
            sid,
            {
                "rev": "timing",
                "emitted": bool(d.get("asset_emitted")),
                "parts": d.get("part_count"),
                "seconds": d.get("total_runtime_seconds"),
                "peak_gib": (d.get("peak_memory") or 0) / 2**30,
                "infra": oom,
                "capacity_exhausted": False,
                "error": None if d.get("asset_emitted") else fr[:120],
                "path": f,
                "movable_joints": AX.movable_joints(man) if man else None,
                "stages": {k: float(v) for k, v in d.items() if k.endswith("_seconds") and isinstance(v, (int, float))},
            },
        )
    gates = AX.collect_gates(
        [f"gates/{n}/physx-omni" for n in GATE_MACHINES if (RUN / f"gates/{n}/physx-omni").is_dir()]
    )
    return rep, geo, gates


def clean_worker(rows):
    """mean seconds one exclusive worker spends per input, failed inputs included: native path = method stages + native
    gate (0 where the native condition does not apply or nothing was exported); adapted path = native path + our
    materialization + the adapted gate where an asset was adapted. Only rows with a gate verdict count."""
    nat, ada = [], []
    for r in rows:
        e = r.get("e2e_native_seconds")
        if e is None:
            continue
        nat.append(e)
        if r.get("adapted_status") == "evaluated" and r.get("adapted_materialize_seconds") is not None:
            ada.append(e + r["adapted_materialize_seconds"] + (r.get("adapted_gate_seconds") or 0))
        elif r.get("adapted_status") in ("not_run", "not_applicable") or r.get("export") is False:
            ada.append(e)
    return {"native_mean_s": mean(nat), "native_n": len(nat), "adapted_mean_s": mean(ada), "adapted_n": len(ada)}


def lane_walls(meth, pattern="lane-*/lane.wall.json"):
    out = []
    for d in walls(f"{meth}/{pattern}"):
        lane_dir = RUN / os.path.dirname(d["_file"])
        n = len(glob.glob(str(lane_dir / "cases/*/result.json")))
        s = d.get("start_unix", d.get("stage_a_start_unix", d.get("registration_start_unix")))
        e = d.get("end_unix")
        out.append(
            {
                "file": d["_file"],
                "host": d.get("host"),
                "gpu": d.get("gpu"),
                "gpu_name": d.get("gpu_name"),
                "cases": n,
                "wall_seconds": round(e - s, 1) if s and e else None,
                "exit": {k: d.get(k) for k in ("exit_code", "stage_a_exit", "stage_b_exit") if k in d},
                "monitor": window(d.get("host"), d.get("gpu"), s, e) if s and e else None,
            }
        )
    tot = sum(x["wall_seconds"] for x in out if x["wall_seconds"])
    n = sum(x["cases"] for x in out if x["wall_seconds"])
    pk = [x["monitor"]["peak_gib"] for x in out if x.get("monitor") and x["monitor"]["peak_gib"]]
    en = sum(x["monitor"]["energy_wh"] or 0 for x in out if x.get("monitor"))
    return {
        "lanes": out,
        "lane_hours": round(tot / 3600, 2),
        "worker_seconds_per_input": round(tot / n, 1) if n else None,
        "monitor_peak_gib": max(pk) if pk else None,
        "energy_wh_per_input": round(en / n, 2) if n and en else None,
    }


def gate_walls():
    """gate job records gates/<machine>/done/<job>.done (run_timing_gate_job.sh): lane-hours per method, slots, load."""
    out = {}
    for f in glob.glob(str(RUN / "gates/*/done/*.done")):
        d = load(f)
        if not d or d.get("empty"):
            continue
        if d.get("method") in UPRIGHT and d.get("track") != "upright":
            continue
        m = out.setdefault(
            d.get("method"),
            {"jobs": 0, "cases": 0, "hours": 0.0, "track": d.get("track") or "as_read", "regate_sha256": set()},
        )
        if d.get("regate_sha256"):
            m["regate_sha256"].add(d["regate_sha256"])
        m["jobs"] += 1
        m["cases"] += d.get("cases") or 0
        m["hours"] += (d["end_unix"] - d["start_unix"]) / 3600
    return {
        k: dict(
            v,
            hours=round(v["hours"], 2),
            regate_sha256=sorted(v["regate_sha256"]),
            seconds_per_case=round(v["hours"] * 3600 / v["cases"], 1) if v["cases"] else None,
        )
        for k, v in out.items()
    }


def up_rule_check(meth):
    """every upright case must carry up_rule.json (the rule of evaluation/gate/upaxis_rule.json, rotation Rx+90)"""
    cases = glob.glob(str(RUN / f"gates/*/{gate_dir(meth)}/cases/*/case_result.json"))
    rec = [load(os.path.join(os.path.dirname(c), "up_rule.json")) for c in cases]
    return {
        "cases": len(cases),
        "with_up_rule": sum(1 for r in rec if r),
        "rule_sha256_ok": sum(1 for r in rec if r and r.get("rule_sha256") == RULE_SHA),
        "rotations": sorted({str((r or {}).get("rotation")) for r in rec}),
    }


def monitor_peaks():
    out = {}
    for f in sorted(glob.glob(str(RUN / "monitor/*_gpu.csv"))):
        host = os.path.basename(f).split("_gpu")[0]
        pk = {}
        for row in csv.reader(open(f)):
            try:
                i = int(row[1])
                m = float(row[2].split()[0])
            except Exception:
                continue
            pk[i] = max(pk.get(i, 0), m)
        out[host] = {str(k): round(v / 1024, 1) for k, v in sorted(pk.items())}
    return out


def warm_snapshot_build():
    """build seconds recorded in result.json of every level of the warm snapshot: what the warm cache embodies, whoever
    built it (library pre-build processes or campaign workers), by the date of the build"""
    cache = Path(PLAN["warm_cache"]["source"])
    tot = 0.0
    n = 0
    byday = {}
    for l in open(RUN / "inputs/warm_levels.txt"):
        rj = cache / l.strip() / "result.json"
        try:
            s = float(json.load(open(rj)).get("seconds") or 0)
            d = time.strftime("%Y-%m-%d", time.localtime(rj.stat().st_mtime))
        except Exception:
            continue
        n += 1
        tot += s
        byday[d] = byday.get(d, 0.0) + s
    return {
        "levels": n,
        "build_hours_sum": round(tot / 3600, 1),
        "build_hours_by_day": {k: round(v / 3600, 2) for k, v in sorted(byday.items())},
    }


def onetime():
    return {
        "visual_index": load(RUN / "onetime/index/wall.json"),
        "geometry_calibration": load(RUN / "onetime/geocalib/summary.json"),
        "geometry_prewarm": PREWARM,
        "warm_cache": PLAN.get("warm_cache"),
        "warm_snapshot_build": warm_snapshot_build(),
    }


def one_time_record(ot):
    """the recorded one-time costs (analysis/results/timing_run/one_time.json)"""
    vi = ot.get("visual_index") or {}
    gc = ot.get("geometry_calibration") or {}
    return {
        "visual_index": {
            k: vi.get(k)
            for k in (
                "wall_seconds",
                "used_index_offline_wall_seconds",
                "rebuilt_offline_wall_seconds",
                "eligible_entries",
                "raw_entries",
            )
        },
        "geometry_calibration": {
            "note": "items of the library pre-build re-built on an idle machine; original = the same items in the pre-build",
            **{
                k: gc.get(k)
                for k in (
                    "wall_seconds",
                    "processes",
                    "threads_per_process",
                    "items_ok",
                    "clean_process_seconds",
                    "items_with_original_seconds",
                    "original_process_seconds_same_items",
                    "median_clean_over_original",
                    "sum_ratio_clean_over_original",
                )
            },
        },
        "geometry_prewarm": {k: ot["geometry_prewarm"][k] for k in ("items", "process_hours", "threads_per_process")},
        "warm_cache": {
            "levels": ot["warm_cache"]["levels"],
            "build_hours_sum": ot["warm_snapshot_build"]["build_hours_sum"],
        },
    }


def per_input_rows(out):
    """one row per method or configuration and input: AffordCraft rows in the order of plan.json (configuration, then
    regime), then the external methods"""
    rows = []
    for lab, o in out["affordcraft"].items():
        for r in (o or {}).get("rows") or []:
            rows.append(
                {
                    "method": lab,
                    "input_id": r["input_id"],
                    "cpu": r["cpu"],
                    **{
                        k: r[k]
                        for k in (
                            "status",
                            "physical_pass",
                            "articulated_joints",
                            "total_wall_seconds",
                            "groups",
                            "cache",
                        )
                    },
                }
            )
    for mid, s in out["external"].items():
        for r in s["rows"]:
            x = {"method": mid, "input_id": r["source_id"]}
            x.update({k: v for k, v in r.items() if k != "source_id"})
            rows.append(x)
    return rows


def main():
    global RUN, PLAN, SAMPLE, GATE_MACHINES
    a = argparse.ArgumentParser()
    a.add_argument("--root", required=True, help="run root of the timing run")
    a.add_argument(
        "--gate-machines", nargs="*", default=None, help="gates/<machine> directories in verdict precedence order"
    )
    args = a.parse_args()
    RUN = Path(args.root).resolve()
    PLAN = json.load(open(RUN / "inputs/plan.json"))
    SAMPLE = [c["input_id"] for c in json.load(open(RUN / "inputs/sample.json"))["inputs"]]
    GATE_MACHINES = (
        tuple(args.gate_machines)
        if args.gate_machines
        else (
            tuple(sorted(p.name for p in (RUN / "gates").iterdir() if p.is_dir() and not p.name.startswith("cache-")))
            if (RUN / "gates").is_dir()
            else ()
        )
    )
    AX.R = RUN
    AX.FINALIZATION = None  # no finalization record applies to this run
    labels = [lab for conf in PLAN["affordcraft"]["labels"].values() for lab in conf.values()]
    out = {
        "schema": "affordcraft.timing_run.summary.v1",
        "written": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "sample": {"n": len(SAMPLE), "path": str(RUN / "inputs/sample.json"), "sha256": PLAN["sample"]["sha256"]},
        "protocol": "one worker per exclusive GPU (no process has its main allocation on it: >= 512 MiB there and >= 90% "
        "of its largest allocation; the idle 250-560 MiB contexts that every Isaac process of a machine keeps on every "
        "GPU are not counted); RTX 5090 32 GB for every stage except PhysX-Omni geometry+export (RTX PRO 6000 96 GB); "
        "every Isaac process uses the physics-only Kit experience; a machine gates only while none of its GPUs runs a "
        "generation job; GATE_MAT_SLOTS = gate jobs of the machine; empty per-machine gate cache; PAct, TRELLIS.2 and "
        "PartCrafter (Y-up exports) are gated upright (evaluation/gate/regate_upright.py, upaxis_rule.json)",
        "affordcraft": {lab: ours(lab) for lab in labels},
        "external": {},
        "gates": gate_walls(),
        "one_time": onetime(),
        "monitor_peak_gib": monitor_peaks(),
    }
    note = "e2e native = method stages + native gate seconds (0 when the native condition does not apply); adapted = method stages + materialize + adapted gate"
    for mid, meth in EXT.items():
        AX.METHODS = {
            mid: (
                meth,
                [
                    f"gates/{n}/{gate_dir(meth)}"
                    for n in GATE_MACHINES
                    if (RUN / f"gates/{n}/{gate_dir(meth)}").is_dir()
                ],
                "timing run, exclusive RTX 5090",
            )
        }
        AX.EXTRA_RUNS = {}
        AX.EXTRA_GATES = {}
        res, gates, dups, dev = AX.collect_generic(mid)
        gates.pop("_duplicates", None)
        s = AX.summarize(SAMPLE, res, None, gates, "timing_run", dev, note)
        s["lane_walls"] = lane_walls(meth)
        s["gated"] = sum(1 for r in s["rows"] if r.get("native_status") or r.get("adapted_status"))
        s["clean_worker"] = clean_worker(s["rows"])
        s["generation_duplicates"] = dups[:20]
        s["gate_track"] = "upright" if meth in UPRIGHT else "as_read"
        if meth in UPRIGHT:
            s["up_rule_check"] = up_rule_check(meth)
        out["external"][mid] = s
    rep, geo, gates = collect_omni()
    gates.pop("_duplicates", None)
    s = AX.summarize(
        SAMPLE, rep, geo, gates, "timing_run", "representation RTX 5090, geometry RTX PRO 6000 96 GB", note
    )
    s["lane_walls"] = {
        "representation": lane_walls("physx-omni", "lane-*/rep.wall.json"),
        "geometry": lane_walls("physx-omni", "lane-*/geo.wall.json"),
    }
    s["gated"] = sum(1 for r in s["rows"] if r.get("native_status") or r.get("adapted_status"))
    s["clean_worker"] = clean_worker(s["rows"])
    out["external"]["physx-omni-v0.1"] = s
    os.makedirs(RUN / "summary", exist_ok=True)
    p = RUN / "summary" / f"timing_summary_{time.strftime('%Y%m%d-%H%M')}.json"
    p.write_text(json.dumps(out, indent=1))
    (RUN / "summary/timing_summary_latest.json").write_text(json.dumps(out, indent=1))
    with open(RUN / "summary/per_input.jsonl", "w") as f:
        for r in per_input_rows(out):
            f.write(json.dumps(r) + "\n")
    if out["one_time"]["visual_index"] and out["one_time"]["geometry_calibration"]:
        (RUN / "summary/one_time.json").write_text(json.dumps(one_time_record(out["one_time"]), indent=1))
    brief = {
        lab: {
            k: (v or {}).get(k)
            for k in (
                "n",
                "passes",
                "articulated_passes",
                "e2e_median",
                "e2e_mean",
                "gpu_min_per_pass",
                "shard_wall_hours",
            )
        }
        for lab, v in out["affordcraft"].items()
    }
    for mid, s in out["external"].items():
        t = s["timing"]
        c = s["counts"]
        brief[mid] = {
            "gen": c["stage1_emitted"],
            "export": c["export"],
            "gated": s["gated"],
            "native_pass": c["native_pass"],
            "adapted_pass": c["adapted_pass"],
            "pending": c["pending"],
            "infra": c["infra_blocked"],
            "e2e_nat_mean": t["e2e_native_mean_s"],
            "e2e_ada_mean": t["e2e_adapted_mean_s"],
            "peak": t["peak_gib_max"],
            "lane_s_per_input": (
                s["lane_walls"].get("worker_seconds_per_input") if "lanes" in s["lane_walls"] else None
            ),
            "complete": s["complete"],
        }
    print(json.dumps(brief, indent=0)[:4000])
    print("written", p)


if __name__ == "__main__":
    main()
