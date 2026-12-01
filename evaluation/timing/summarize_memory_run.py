#!/usr/bin/env python3
"""Memory run: per-input time and memory peaks of every method from the samples of sample_memory.py (the 32-input sample
of the clean timing run; every lane of a method is one job on one exclusive GPU, nothing else on the machine). Runs after
the jobs ended (--partial: while they run).
Per method or configuration (AffordCraft: every configuration of plan.json with a warm regime; external methods: their
generation stages only, PhysX-Omni = its representation stage):
  time per input   AffordCraft: total_wall_seconds (first record per input in shard order); external methods: the method's
                   own per-case seconds as the timing summary takes them (the stage-1 seconds of collect_generic in
                   evaluation/aggregate/aggregate_external.py; PhysX-Omni representation: collect_omni of
                   summarize_timing_run.py)
  windows          AffordCraft: [mtime(cases/<id>/result.json) - total_wall_seconds, mtime]; TRELLIS.2, PartCrafter:
                   timing.json started + total_seconds; PAct: official_attempt-001_started.json started_utc + timing.json
                   total_seconds; PhysX-Omni representation: started.json utc + timing.json total_runtime_seconds;
                   PhysX-Anything: A = (last vlm_stage.log timestamp before the case: the previous case's last part line,
                   the 'model loaded' line for the first) .. the case's last part line, B = geom_started.json utc + decoder +
                   split + export + manifest seconds
  per input peaks  inside the window(s), from the sampler: RSS sum and PSS sum of the job's process tree, own-process GPU
                   memory (the tree's pids on the job's GPU), whole-card memory; inputs without samples are listed and get
                   no value
  per job          wall (wall record), fixed overhead (wall - sum of the per-input times), the same peaks over the job
                   window, the largest VmHWM, load = mean 1-min loadavg in the window / cgroup cores (machine.json)
  statistics       n, mean, median, p95 (linear interpolation, k = (n - 1) * 0.95), max
usage: summarize_memory_run.py --root <run root> [--partial]
writes <run root>/summary/memory_summary.json and summary/memory_per_input.jsonl (one row per method or configuration and
input: the format of analysis/results/memory/per_input.jsonl)."""
import argparse, bisect, calendar, glob, json, os, re, statistics as st, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize_timing_run as TS  # noqa: E402  (collect_omni; evaluation/aggregate/aggregate_external.py as TS.AX)

AX = TS.AX
CONFS = ("main", "selection_checks", "cached_timeouts")
EXT = {
    "physx-anything-v0.1": ("physx-anything", "pa"),
    "pact-v0.1": ("pact", "pact"),
    "trellis2-4b-v0.1": ("trellis2", "t2"),
    "partcrafter-v0.1": ("partcrafter", "pc"),
}
OMNI = "physx-omni-v0.1"
EXT_ORDER = ("physx-anything-v0.1", OMNI, "trellis2-4b-v0.1", "pact-v0.1", "partcrafter-v0.1")
ROW_FIELDS = ("seconds", "rss_gib", "pss_gib", "own_gpu_gib", "card_gib")
RUN = None
SAMPLE = []
LANE = {}  # input -> lane of the external methods (sample index % lanes)
SHARD = {}  # input -> AffordCraft warm shard (sample index % shards)
JOB = {}  # job id -> {'t': [], 'rss': [], 'pss': [(t, kB)], 'hwm': 0, 'pids': set(), 'gpus': set()}
GPU = {}  # gpu -> {'t': [], 'used': [], 'p': [{pid: MiB}]}
LOADS = []  # (t, load1)
FOREIGN = []


def iso(s):
    """ISO 8601 time with a zone (Z or +hh:mm) -> epoch seconds"""
    m = re.match(r"(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d):(\d\d)(\.\d+)?(Z|[+-]\d\d:?\d\d)$", s.strip())
    y, mo, d, h, mi, se, fr, z = m.groups()
    t = calendar.timegm((int(y), int(mo), int(d), int(h), int(mi), int(se))) + (float(fr) if fr else 0.0)
    if z != "Z":
        sign = 1 if z[0] == "+" else -1
        zz = z[1:].replace(":", "")
        t -= sign * (int(zz[:2]) * 3600 + int(zz[2:]) * 60)
    return t


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def pct(v, q):
    v = sorted(v)
    k = (len(v) - 1) * q
    f = int(k)
    c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)


def S(v, nd=2):
    v = [x for x in v if isinstance(x, (int, float))]
    if not v:
        return {"n": 0}
    return {
        "n": len(v),
        "mean": round(st.mean(v), nd),
        "median": round(st.median(v), nd),
        "p95": round(pct(v, 0.95), nd),
        "max": round(max(v), nd),
    }


# ---------------------------------------------------------------- sampler
def read_samples():
    for f in sorted(glob.glob(RUN + "/monitor/memory-*.jsonl")):
        for l in open(f):
            try:
                r = json.loads(l)
            except Exception:
                continue
            t = r.get("t")
            if "g" in r:
                ps = {}
                for g, pid, mib in r.get("p", []):
                    ps.setdefault(int(g), {})[int(pid)] = mib
                for g, used, *_ in r["g"]:
                    d = GPU.setdefault(int(g), {"t": [], "used": [], "p": []})
                    d["t"].append(t)
                    d["used"].append(used)
                    d["p"].append(ps.get(int(g), {}))
            if "jobs" in r:
                try:
                    LOADS.append((t, float(r["load"][0])))
                except Exception:
                    pass
                for g, j in r["jobs"].items():
                    d = JOB.setdefault(j["id"], {"t": [], "rss": [], "pss": [], "hwm": 0, "pids": set(), "gpus": set()})
                    procs = j["procs"]
                    d["t"].append(t)
                    d["gpus"].add(int(g))
                    d["pids"] |= {int(p) for p in procs}
                    d["rss"].append(sum((v[0] or 0) for v in procs.values()))
                    d["hwm"] = max([d["hwm"]] + [(v[1] or 0) for v in procs.values()])
                    if any(v[2] is not None for v in procs.values()):
                        d["pss"].append((t, sum((v[2] or 0) for v in procs.values())))
            if r.get("foreign") or r.get("gpu_foreign"):
                FOREIGN.append(r)


def peaks(jid, wins):
    """peaks of job jid inside the windows [(s, e)]: rss/pss sums (GiB), own and card GPU memory (GiB), sample counts"""
    d = JOB.get(jid)
    if not d:
        return {"samples": 0}
    inw = lambda t: any(s <= t <= e for s, e in wins)
    rss = [x for t, x in zip(d["t"], d["rss"]) if inw(t)]
    pss = [x for t, x in d["pss"] if inw(t)]
    own, card, ng = [], [], 0
    for g in d["gpus"]:
        G = GPU.get(g)
        if not G:
            continue
        for s, e in wins:
            i0, i1 = bisect.bisect_left(G["t"], s), bisect.bisect_right(G["t"], e)
            for i in range(i0, i1):
                ng += 1
                card.append(G["used"][i])
                own.append(sum(m for pid, m in G["p"][i].items() if pid in d["pids"]))
    gib = lambda kb: round(kb / 2**20, 3)
    return {
        "samples": len(rss),
        "gpu_samples": ng,
        "rss_gib": gib(max(rss)) if rss else None,
        "pss_gib": gib(max(pss)) if pss else None,
        "own_gpu_gib": round(max(own) / 1024, 3) if own else None,
        "card_gib": round(max(card) / 1024, 3) if card else None,
    }


# ---------------------------------------------------------------- per input windows and times
def ours_rows(label):
    """per-input records of one AffordCraft configuration in sample order (the first record per input in shard order)"""
    rows = []
    for f in sorted(glob.glob(f"{RUN}/{label}/shard*/per_input.jsonl"), key=lambda x: int(Path(x).parent.name[5:])):
        for l in open(f):
            if l.strip():
                r = json.loads(l)
                r["_shard"] = Path(f).parent.name
                rows.append(r)
    seen = {}
    for r in rows:
        seen.setdefault(r["input_id"], r)
    return [seen[s] for s in SAMPLE if s in seen]


def win_ours(label, sid, r):
    f = glob.glob(f"{RUN}/{label}/shard{SHARD[sid]}/cases/{sid}/result.json")
    if not f or r.get("total_wall_seconds") is None:
        return None
    e = os.path.getmtime(f[0])
    return [(e - r["total_wall_seconds"], e)]


def case_dir(meth, sid):
    f = glob.glob(f"{RUN}/{meth}/lane-{LANE[sid]}/cases/{sid}")
    return f[0] if f else None


def win_ext(meth, sid):
    c = case_dir(meth, sid)
    if meth in ("trellis2", "partcrafter"):
        t = load(f"{c}/timing.json") if c else None
        if not t or not t.get("started") or t.get("total_seconds") is None:
            return None
        s = iso(t["started"])
        return [(s, s + t["total_seconds"])]
    if meth == "pact":
        a = load(f"{c}/official_attempt-001_started.json") if c else None
        t = load(f"{c}/timing.json") if c else None
        if not a or not t or t.get("total_seconds") is None:
            return None
        s = iso(a["started_utc"])
        return [(s, s + t["total_seconds"])]
    if meth == "physx-anything":
        out = []
        lg = f"{RUN}/physx-anything/lane-{LANE[sid]}/vlm_stage.log"
        if os.path.exists(lg):
            prev, start, end = None, None, None
            for l in open(lg):
                m = re.match(r"(\S+) (.*)", l.strip())
                if not m:
                    continue
                ts, rest = m.groups()
                try:
                    tt = iso(ts)
                except Exception:
                    continue
                if "model loaded" in rest:
                    prev = tt
                pm = re.match(r"(\S+) part \d+/\d+", rest)
                if pm:
                    if pm.group(1) == sid:
                        if start is None:
                            start = prev
                        end = tt
                    prev = tt
            if start is not None and end is not None:
                out.append((start, end))
        g = load(f"{c}/geom_started.json") if c else None
        t = load(f"{c}/timing.json") if c else None
        if g and t:
            s = iso(g["utc"])
            out.append(
                (
                    s,
                    s
                    + sum(
                        t.get(k) or 0
                        for k in ("decoder_seconds", "split_seconds", "export_seconds", "manifest_seconds")
                    ),
                )
            )
        return out or None
    if meth == "physx-omni":
        c = glob.glob(f"{RUN}/physx-omni/lane-{LANE[sid]}/native_representation/cases/{sid}")
        a = load(f"{c[0]}/started.json") if c else None
        t = load(f"{c[0]}/timing.json") if c else None
        if not a or not t or t.get("total_runtime_seconds") is None:
            return None
        s = iso(a["utc"])
        return [(s, s + t["total_runtime_seconds"])]


def job_window(wall):
    w = load(wall)
    if not w:
        return None, None
    s = w.get("start_unix", w.get("stage_a_start_unix", w.get("registration_start_unix")))
    e = w.get("end_unix")
    return (s, e), w


def cores():
    g = load(f"{RUN}/machine.json") or {}
    try:
        q, p = g["cpu_max"].split()
        return float(q) / float(p)
    except Exception:
        return None


def main():
    global RUN, SAMPLE, LANE, SHARD
    a = argparse.ArgumentParser()
    a.add_argument("--root", required=True, help="run root of the memory run")
    a.add_argument("--partial", action="store_true", help="the jobs are still running")
    args = a.parse_args()
    RUN = os.path.abspath(args.root)
    plan = json.load(open(RUN + "/inputs/plan.json"))
    SAMPLE = [c["input_id"] for c in json.load(open(RUN + "/inputs/sample.json"))["inputs"]]
    n_lanes, n_shards = plan["n_lanes"], plan["affordcraft"]["regimes"]["warm"]["shards"]
    LANE = {sid: i % n_lanes for i, sid in enumerate(SAMPLE)}
    SHARD = {sid: i % n_shards for i, sid in enumerate(SAMPLE)}
    os.makedirs(RUN + "/summary", exist_ok=True)
    read_samples()
    CORES = cores()
    # method or configuration -> (per-input times, windows, job id pattern, wall record pattern, lane of an input, jobs)
    M = {}
    for conf in CONFS:
        c = plan["affordcraft"]["configurations"].get(conf)
        if not c or "warm" not in c["regimes"]:
            continue
        label = plan["affordcraft"]["labels"][conf]["warm"]
        rows = ours_rows(label)
        M[label] = (
            {r["input_id"]: r.get("total_wall_seconds") for r in rows},
            {r["input_id"]: win_ours(label, r["input_id"], r) for r in rows},
            f"affordcraft-{conf}-warm-{{}}",
            f"{RUN}/{label}/shard{{}}.wall.json",
            SHARD,
            n_shards,
        )
    AX.R = Path(RUN)
    AX.EXTRA_RUNS = {}
    AX.EXTRA_GATES = {}
    for mid, (meth, jp) in EXT.items():
        AX.METHODS = {mid: (meth, [], "memory run, exclusive RTX 5090")}
        res, gates, dups, dev = AX.collect_generic(mid)
        times = {sid: (res.get(sid) or {}).get("seconds") for sid in SAMPLE if sid in res}
        M[mid] = (
            times,
            {sid: win_ext(meth, sid) for sid in times},
            f"{jp}-{{}}",
            f"{RUN}/{meth}/lane-{{}}/lane.wall.json",
            LANE,
            n_lanes,
        )
    TS.RUN = Path(RUN)
    TS.GATE_MACHINES = ()
    rep, geo, gates = TS.collect_omni()
    times = {sid: rep[sid].get("seconds") for sid in SAMPLE if sid in rep}
    M[OMNI] = (
        times,
        {sid: win_ext("physx-omni", sid) for sid in times},
        "omnirep-{}",
        f"{RUN}/physx-omni/lane-{{}}/rep.wall.json",
        LANE,
        n_lanes,
    )
    res = {
        "schema": "affordcraft.memory_run.summary.v1",
        "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "run": RUN,
        "partial": args.partial,
        "machine": load(RUN + "/machine.json"),
        "cgroup_cores": CORES,
        "foreign_lines": FOREIGN[:20],
        "methods": {},
    }
    for m in [x for x in M if x.startswith("affordcraft")] + [x for x in EXT_ORDER if x in M]:
        tm, wn, jpat, wpat, lane, nj = M[m]
        per, jobs, nowin = [], [], []
        for sid in SAMPLE:
            t = tm.get(sid)
            w = wn.get(sid)
            jid = jpat.format(lane[sid])
            p = peaks(jid, w) if w else {"samples": 0}
            if not w or not p.get("samples"):
                nowin.append(sid)
            per.append(
                {
                    "input_id": sid,
                    "lane": lane[sid],
                    "job": jid,
                    "seconds": t,
                    "windows": w,
                    "window_count": len(w) if w else 0,
                    **p,
                }
            )
        for k in range(nj):
            jid = jpat.format(k)
            jw, wrec = job_window(wpat.format(k))
            sec = [x["seconds"] for x in per if x["lane"] == k and isinstance(x["seconds"], (int, float))]
            p = peaks(jid, [jw]) if jw and jw[0] and jw[1] else {"samples": 0}
            ld = [x for t, x in LOADS if jw and jw[0] and jw[1] and jw[0] <= t <= jw[1]]
            jobs.append(
                {
                    "job": jid,
                    "gpu": (wrec or {}).get("gpu"),
                    "start_unix": jw[0] if jw else None,
                    "end_unix": jw[1] if jw else None,
                    "wall_s": round(jw[1] - jw[0], 1) if jw and jw[0] and jw[1] else None,
                    "sum_inputs_s": round(sum(sec), 1),
                    "overhead_s": round(jw[1] - jw[0] - sum(sec), 1) if jw and jw[0] and jw[1] else None,
                    "vmhwm_gib": round(JOB[jid]["hwm"] / 2**20, 3) if jid in JOB else None,
                    "load_per_core": round(st.mean(ld) / CORES, 3) if ld and CORES else None,
                    **p,
                }
            )
        lpc = [j["load_per_core"] for j in jobs if j["load_per_core"] is not None]
        res["methods"][m] = {
            "per_input": {
                "seconds": S([x["seconds"] for x in per]),
                "rss_gib": S([x.get("rss_gib") for x in per], 3),
                "pss_gib": S([x.get("pss_gib") for x in per], 3),
                "own_gpu_gib": S([x.get("own_gpu_gib") for x in per], 3),
                "card_gib": S([x.get("card_gib") for x in per], 3),
            },
            "per_job": {
                "wall_s": S([j["wall_s"] for j in jobs], 1),
                "overhead_s": S([j["overhead_s"] for j in jobs], 1),
                "rss_gib": S([j.get("rss_gib") for j in jobs], 3),
                "pss_gib": S([j.get("pss_gib") for j in jobs], 3),
                "vmhwm_gib": S([j["vmhwm_gib"] for j in jobs], 3),
                "own_gpu_gib": S([j.get("own_gpu_gib") for j in jobs], 3),
                "card_gib": S([j.get("card_gib") for j in jobs], 3),
                "load_per_core_median": round(st.median(lpc), 3) if lpc else None,
            },
            "inputs_without_samples": nowin,
            "inputs": per,
            "jobs": jobs,
        }
        if m == "physx-anything-v0.1":  # stage A (VLM) and stage B (geometry) windows: inputs where one was not found
            res["methods"][m]["inputs_with_one_window"] = [
                x["input_id"] for x in per if x["seconds"] is not None and x["window_count"] == 1
            ]
    _j = [j for d in res["methods"].values() for j in d["jobs"] if j.get("start_unix") and j.get("end_unix")]
    res["span"] = {
        "jobs_with_wall": len(_j),
        "first_start_unix": min((j["start_unix"] for j in _j), default=None),
        "last_end_unix": max((j["end_unix"] for j in _j), default=None),
        "gpu_hours": round(sum(j["end_unix"] - j["start_unix"] for j in _j) / 3600, 2),
    }
    json.dump(res, open(RUN + "/summary/memory_summary.json", "w"), indent=1)
    with open(RUN + "/summary/memory_per_input.jsonl", "w") as f:
        for name, d in res["methods"].items():
            for x in d["inputs"]:
                f.write(
                    json.dumps({"method": name, "input_id": x["input_id"], **{k: x.get(k) for k in ROW_FIELDS}}) + "\n"
                )
    print(
        json.dumps(
            {
                m: {
                    "n": d["per_input"]["seconds"].get("n"),
                    "median_s": d["per_input"]["seconds"].get("median"),
                    "rss_med": d["per_input"]["rss_gib"].get("median"),
                    "own_gpu_med": d["per_input"]["own_gpu_gib"].get("median"),
                    "nowin": len(d["inputs_without_samples"]),
                }
                for m, d in res["methods"].items()
            },
            indent=0,
        )
    )


if __name__ == "__main__":
    main()
