#!/usr/bin/env python3
"""Memory run: passive sampler of one machine while the run's jobs work on it (one job per GPU, started with
run_timing_job.sh; start_memory_run.sh starts this sampler after its checks). Appends JSON lines to
<run root>/monitor/memory-<machine>-<start unix>.jsonl, every line with the epoch time t:
  every 1 s   {"t", "g": [[gpu, used_MiB, util_%, power_W], ...], "p": [[gpu, pid, MiB], ...]}       NVML (pynvml); when NVML
              cannot be read: nvidia-smi at the same rate, and the line has "src": "smi"
  every 2 s   {"t", "jobs": {gpu: {"id", "kind", "root", "procs": {pid: [rss_kB, hwm_kB, pss_kB or null, comm]}}}, "load",
              "cg"}
              a job = a running marker <run root>/queue/running/g<gpu>.<job id> (written by run_timing_job.sh: its pid and
              the job kind); the job's process tree = that job runner and every descendant of it; PSS (smaps_rollup)
              every 10 s; cg = cgroup memory.current, anon, file (bytes) and cpu usage_usec
  every 30 s  {"t", "foreign": [[pid, rss_kB, comm, cmdline]]}: processes outside every job tree with RSS > 200 MB, other than
              the run's own tools (command line naming the run root); "gpu_foreign": compute processes outside every job tree
usage: sample_memory.py <run root> [--machine NAME]   (runs until stopped; NAME defaults to the host name)"""
import argparse, json, os, socket, subprocess, time

ap = argparse.ArgumentParser()
ap.add_argument("run_root")
ap.add_argument("--machine", default=socket.gethostname())
args = ap.parse_args()
RUN = os.path.abspath(args.run_root)
RUNNING = RUN + "/queue/running"
MACHINE = args.machine
M = f"{RUN}/monitor"
os.makedirs(M, exist_ok=True)
OUT = open(f"{M}/memory-{MACHINE}-{int(time.time())}.jsonl", "a", buffering=1)
NV = None
try:
    import pynvml

    pynvml.nvmlInit()
    NV = pynvml
    HD = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
except Exception as e:
    HD = []
    print("NVML unavailable, nvidia-smi fallback:", repr(e), flush=True)
OUT.write(
    json.dumps({"t": time.time(), "start": True, "machine": MACHINE, "nvml": NV is not None, "pid": os.getpid()}) + "\n"
)


def gpu_nvml():
    g, p = [], []
    for i, h in enumerate(HD):
        mem = NV.nvmlDeviceGetMemoryInfo(h)
        try:
            util = NV.nvmlDeviceGetUtilizationRates(h).gpu
        except Exception:
            util = None
        try:
            pw = round(NV.nvmlDeviceGetPowerUsage(h) / 1000, 1)
        except Exception:
            pw = None
        g.append([i, mem.used // 1048576, util, pw])
        for pr in NV.nvmlDeviceGetComputeRunningProcesses(h):
            p.append([i, pr.pid, (pr.usedGpuMemory or 0) // 1048576])
    return {"g": g, "p": p}


def gpu_smi():
    g = [
        [int(a), int(b), int(c), float(d) if d.strip() not in ("[N/A]", "N/A") else None]
        for a, b, c, d in (
            l.split(",")
            for l in subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,memory.used,utilization.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=20,
            ).stdout.splitlines()
            if l.strip()
        )
    ]
    uu = {
        l.split(",")[1].strip(): int(l.split(",")[0])
        for l in subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.splitlines()
        if l.strip()
    }
    p = []
    for l in subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=20,
    ).stdout.splitlines():
        a = [x.strip() for x in l.split(",")]
        if len(a) == 3 and a[0] in uu:
            p.append([uu[a[0]], int(a[1]), int(a[2])])
    return {"g": g, "p": p, "src": "smi"}


def ptable():
    par, comm = {}, {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                s = open(f"/proc/{d}/stat").read()
                r = s.rsplit(")", 1)
                par[int(d)] = int(r[1].split()[1])
                comm[int(d)] = r[0].split("(", 1)[1]
            except Exception:
                pass
    kids = {}
    for c, pp in par.items():
        kids.setdefault(pp, []).append(c)
    return par, comm, kids


def tree(root, kids):
    out, todo = [], [root]
    while todo:
        x = todo.pop()
        if x not in out:
            out.append(x)
            todo += kids.get(x, [])
    return out


def status(pid):
    rss = hwm = None
    try:
        for l in open(f"/proc/{pid}/status"):
            if l.startswith("VmRSS:"):
                rss = int(l.split()[1])
            elif l.startswith("VmHWM:"):
                hwm = int(l.split()[1])
    except Exception:
        pass
    return rss, hwm


def pss(pid):
    try:
        for l in open(f"/proc/{pid}/smaps_rollup"):
            if l.startswith("Pss:"):
                return int(l.split()[1])
    except Exception:
        return None


def rd(p):
    try:
        return open(p).read()
    except Exception:
        return ""


def cgroup():
    st = dict(l.split() for l in rd("/sys/fs/cgroup/memory.stat").splitlines() if len(l.split()) == 2)
    cpu = dict(l.split() for l in rd("/sys/fs/cgroup/cpu.stat").splitlines() if len(l.split()) == 2)
    cur = rd("/sys/fs/cgroup/memory.current").strip()
    return {
        "current": int(cur) if cur.isdigit() else None,
        "anon": int(st.get("anon", 0)) or None,
        "file": int(st.get("file", 0)) or None,
        "cpu_usage_usec": int(cpu.get("usage_usec", 0)) or None,
    }


def markers(par):
    """running jobs: {gpu: (job id, kind, runner pid)} from queue/running/g<gpu>.<job id>; a marker whose runner is gone is
    skipped"""
    out = {}
    for name in sorted(os.listdir(RUNNING)) if os.path.isdir(RUNNING) else []:
        if not name.startswith("g") or "." not in name:
            continue
        g, jid = name[1:].split(".", 1)
        f = rd(f"{RUNNING}/{name}").split()
        if not g.isdigit() or not f or not f[0].isdigit() or int(f[0]) not in par:
            continue
        out[g] = (jid, f[1] if len(f) > 1 else None, int(f[0]))
    return out


n = 0
jobpids = set()
while True:
    t = time.time()
    try:
        rec = gpu_nvml() if NV else gpu_smi()
    except Exception as e:
        try:
            rec = gpu_smi()
            rec["nvml_error"] = repr(e)[:120]
        except Exception as e2:
            rec = {"error": repr(e2)[:200]}
    rec["t"] = round(t, 3)
    OUT.write(json.dumps(rec, separators=(",", ":")) + "\n")
    gp = rec.get("p", [])
    if n % 2 == 0:
        par, comm, kids = ptable()
        jobs = {}
        jobpids = set()
        for g, (jid, kind, root) in markers(par).items():
            procs = {}
            for pid in tree(root, kids):
                r, h = status(pid)
                procs[pid] = [r, h, pss(pid) if n % 10 == 0 else None, comm.get(pid)]
            jobpids |= set(procs)
            jobs[g] = {"id": jid, "kind": kind, "root": root, "procs": procs}
        la = rd("/proc/loadavg").split()[:3]
        OUT.write(
            json.dumps({"t": round(t, 3), "jobs": jobs, "load": la, "cg": cgroup()}, separators=(",", ":")) + "\n"
        )
    if n % 30 == 0:
        if n % 2:
            par, comm, kids = ptable()
        me = set(tree(os.getpid(), kids)) | {os.getpid()}
        foreign = []
        for pid in par:
            if pid in jobpids or pid in me:
                continue
            r, _ = status(pid)
            if r and r > 200 * 1024:
                cmd = rd(f"/proc/{pid}/cmdline").replace("\0", " ")[:200]
                if RUN in cmd:  # the run's own tools (job runners waiting for a GPU, a scheduler, this run's checks)
                    continue
                foreign.append([pid, r, comm.get(pid), cmd])
        gf = [x for x in gp if x[1] not in jobpids]
        OUT.write(json.dumps({"t": round(t, 3), "foreign": foreign, "gpu_foreign": gf}, separators=(",", ":")) + "\n")
    n += 1
    time.sleep(max(0.0, 1.0 - (time.time() - t)))
