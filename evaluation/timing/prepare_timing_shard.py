#!/usr/bin/env python3
"""Timing run (200 inputs): preparation of one AffordCraft shard on the machine that runs it.
usage: prepare_timing_shard.py <run root> <configuration> <regime warm|cold> <shard> <gpu> [<inputs json of a re-run>]
<configuration> is a key of plan.json affordcraft.configurations (make_timing_run.py): main (no switch), selection_checks
(--selection-checks) or cached_timeouts (--cache-timed-out-levels).
1. every code/model lock of the configuration (inputs/locks_<configuration>.json, {"locks": [{"path", "sha256"}]}) and
   every input image of the shard is hashed; any mismatch -> exit 3 and nothing runs (run_pipeline.py --calibration skips
   the freeze check, this is the same check done here)
2. the shard's own geometry cache <run root>/<label>/cache-shard<k> (label: plan.json affordcraft.labels):
   warm: hard links of the level dirs listed in inputs/warm_levels.txt (the campaign cache's levels whose result.json
         predates the cutoff of plan.json warm_cache; level dirs are published atomically and never modified afterwards);
         a listed level missing on this machine, or a linked list whose digest differs from plan.json -> exit 3
   cold: an empty directory (every geometry build of the shard is paid online; the shard keeps its own builds)
   cached_timeouts, warm regime: then the timeout records of plan.json (affordcraft.configurations.cached_timeouts.
         timeout_records; sha256 checked) are installed into the copy with scripts/install_timeout_records.py; every
         record must be written
   The run publishes new builds into its own copy only.
3. writes <run root>/<label>/prep-shard<k>.json: checks, snapshot counts and digest, the machine's GPU/driver/CPU
   quota/memory limit/load, its CPU model and the compute processes already on the GPU."""
import sys, os, json, hashlib, subprocess, time, socket
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
rt, conf, reg, k, gpu = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
assert reg in ("cold", "warm")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def sh(c):
    try:
        return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:
        return repr(e)


def at_root(p):
    return p if os.path.isabs(p) else os.path.join(rt, p)


plan = json.load(open(rt + "/inputs/plan.json"))
OURS = plan["affordcraft"]
SEC = OURS["configurations"][conf]
assert reg in SEC["regimes"], (conf, reg)
SRC = plan["warm_cache"]["source"]  # geometry cache of the main campaign
label = OURS["labels"][conf][reg]
shards = OURS["regimes"][reg]["shards"]
t0 = time.time()
locks = json.load(open(at_root(SEC["locks"])))["locks"]
bad = [x["path"] for x in locks if not os.path.exists(x["path"]) or sha(x["path"]) != x["sha256"]]
inputs_file = sys.argv[6] if len(sys.argv) > 6 else rt + "/inputs/sample.json"
sample = json.load(open(inputs_file))["inputs"]
mine = [c for i, c in enumerate(sample) if i % shards == k] if inputs_file == rt + "/inputs/sample.json" else sample
badimg = [
    c["input_id"]
    for c in mine
    if not os.path.exists(c["image"]["path"]) or sha(c["image"]["path"]) != c["image"]["sha256"]
]
rec = {
    "schema": "affordcraft.timing_run.prep.v1",
    "configuration": conf,
    "flags": SEC["flags"],
    "regime": reg,
    "shard": k,
    "shards": shards,
    "inputs_file": inputs_file,
    "inputs": [c["input_id"] for c in mine],
    "gpu": gpu,
    "host": socket.gethostname(),
    "locks_checked": len(locks),
    "locks_mismatch": bad,
    "images_checked": len(mine),
    "images_mismatch": badimg,
    "check_seconds": round(time.time() - t0, 1),
}
out = f"{rt}/{label}/prep-shard{k}.json"
os.makedirs(os.path.dirname(out), exist_ok=True)


def fail(msg, **extra):
    rec.update(extra)
    rec["refused"] = msg
    json.dump(rec, open(out + ".refused-%d" % int(time.time()), "w"), indent=1)
    print("prep refused:", msg, flush=True)
    sys.exit(3)


if bad or badimg:
    fail("lock/image mismatch")
snap = f"{rt}/{label}/cache-shard{k}"
os.makedirs(snap, exist_ok=False)
t1 = time.time()
levels = files = 0
h = hashlib.sha256()
missing = []
LIST = "warm_levels.txt" if reg == "warm" else None
if LIST:
    for line in open(rt + "/inputs/" + LIST):
        kl = line.strip()
        if not kl:
            continue
        ld = os.path.join(SRC, kl)
        if not os.path.isfile(os.path.join(ld, "result.json")):
            missing.append(kl)
            if len(missing) > 20:
                break
            continue
        dd = os.path.join(snap, kl)
        os.makedirs(dd)
        for fn in os.listdir(ld):
            fp = os.path.join(ld, fn)
            if os.path.isfile(fp):
                os.link(fp, os.path.join(dd, fn))
                files += 1
        levels += 1
        h.update(f"{kl}\n".encode())
    if missing:
        fail(reg + " level missing on this machine", levels_missing=missing[:20])
    if h.hexdigest() != plan["warm_cache"]["list_sha256"]:  # the linked list must be exactly inputs/warm_levels.txt
        fail(reg + " snapshot digest differs from plan.json", linked_level_list_sha256=h.hexdigest())
# configuration of Table 1: the timeout records join the warm snapshot; the records file is checked against plan.json
NEG = SEC.get("timeout_records")
if NEG and reg == "warm":
    t2 = time.time()
    path = at_root(NEG["path"])
    if sha(path) != NEG["sha256"]:
        fail("timeout records differ from plan.json")
    r = subprocess.run(
        [sys.executable, str(REPO / "scripts/install_timeout_records.py"), "--cache", snap, "--records", path],
        capture_output=True,
        text=True,
    )
    got = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else {}
    if got.get("records") != NEG["count"] or got.get("written") != NEG["count"]:
        fail("timeout records not installed as listed in plan.json", install=got, install_stderr=r.stderr[-600:])
    rec.update(
        {
            "timeout_records_installed": got["written"],
            "timeout_records_sha256": NEG["sha256"],
            "timeout_records_seconds": round(time.time() - t2, 1),
        }
    )
lim = sh("cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes")
cpu = sh(
    "cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo $(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us) $(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)"
)
rec.update(
    {
        "geometry_cache_source": SRC if LIST else None,
        "snapshot": snap,
        "linked_levels": levels,
        "linked_files": files,
        "level_list": LIST,
        "linked_level_list_sha256": h.hexdigest() if LIST else None,
        "level_list_sha256_expected": plan["warm_cache"]["list_sha256"] if LIST else None,
        "snapshot_seconds": round(time.time() - t1, 1),
        "gpu_query": sh(
            "nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version --format=csv,noheader"
        ),
        "compute_apps_before": sh("nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader"),
        "cpu_quota": cpu,
        "memory_limit_bytes": lim,
        "nproc": sh("nproc"),
        "loadavg": sh("cat /proc/loadavg"),
        "cpu_model": sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2"),
        "prepared_unix": time.time(),
    }
)
json.dump(rec, open(out, "x"), indent=1)
print(
    json.dumps(
        {
            k2: rec[k2]
            for k2 in ("configuration", "regime", "shard", "linked_levels", "check_seconds", "snapshot_seconds")
        }
    ),
    flush=True,
)
