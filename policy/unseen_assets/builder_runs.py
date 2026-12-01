"""Builder runs of the two policy studies (CPU): the method's builder (scripts/materialize_asset.py of this repository) with a
record of the machine load. The builder's decomposition levels have wall-clock caps, so a build on an overloaded machine can fail
on time alone. A build counts when it exported, failed on a source-data defect (missing mesh), or ran "calm": the 1-min load
stayed <= half the logical cores during it (sampled every 20 s), or it ran above every other job's CPU priority
(POLICY_BUILD_PRIORITY=1, e.g. Isaac workers at nice 10 and builds at nice 0). A failure that does not count is an
infrastructure failure: the attempt is moved to <builds>_overloaded/ and the build runs again once the machine is calm, at most
REBUILDS = 3 times over every call (rebuilds()). A builder killed by SIGKILL (rc -9: the kernel, not the builder) leaves
killed.json and no load record, i.e. an interrupted attempt, built again without counting (at most KILLS times).
Every attempt writes build_record.json (machine state at start and end, load samples, calm).
Environment: AFFORDCRAFT_RUNTIME_PYTHON (builder interpreter), POLICY_BUILD_NICE (nice level of the builder, default 19),
POLICY_BUILD_PRIORITY (1: builds run above every other job's CPU priority and count as calm)."""

import json, os, socket, subprocess, sys, threading, time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from study_paths import REPO, RUNTIME_PYTHON as PYV

BUILDER = (
    REPO / "scripts/materialize_asset.py"
)  # the category-random control sets heldout_objects/materialize_longer_caps.py
FRAC = 0.5
REBUILDS = 3


def machine():
    l = os.getloadavg()
    return dict(
        host=socket.gethostname(),
        nproc=os.cpu_count(),
        load1=round(l[0], 1),
        nice=int(os.environ.get("POLICY_BUILD_NICE", "19")),
        priority=os.environ.get("POLICY_BUILD_PRIORITY") == "1",
    )


def calm_now(m=None):
    m = m or machine()
    return m["priority"] or m["load1"] <= FRAC * m["nproc"]


def wait_calm(log=print, poll=60):
    n = 0
    while not calm_now():
        if n % 10 == 0:
            m = machine()
            log(f"build waits: load {m['load1']} > {FRAC} x {m['nproc']} cores on {m['host']}")
        n += 1
        time.sleep(poll)


def mem_gb():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable:"):
            return round(int(l.split()[1]) / 2**20, 1)


def run(req, folder, cache, budget, log_file):
    """one build into folder (must not exist); returns build_result.json plus wall_s and build_record (the load record)"""
    folder = Path(folder)
    res = folder / "build_result.json"
    stop = threading.Event()
    try:
        mem0 = mem_gb()
        m0 = machine()
        t = time.time()
        samples = [[0, m0["load1"], mem0]]

        def sample():
            while not stop.wait(20):
                samples.append([round(time.time() - t), round(os.getloadavg()[0], 1), mem_gb()])

        th = threading.Thread(target=sample, daemon=True)
        th.start()
        env = {
            **os.environ,
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        try:
            with open(log_file, "w") as f:
                p = subprocess.run(
                    [
                        "nice",
                        "-n",
                        str(m0["nice"]),
                        PYV,
                        str(BUILDER),
                        "--request",
                        str(req),
                        "--output",
                        str(folder),
                        "--cache",
                        str(cache),
                        "--budget-seconds",
                        str(budget),
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    env=env,
                    timeout=budget + 900,
                )
                rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
        stop.set()
        th.join(timeout=60)
        m1 = machine()
        samples.append([round(time.time() - t), m1["load1"], mem_gb()])
    finally:
        stop.set()
    peak = [s[1] for s in samples]
    rec = dict(
        start=m0,
        end=m1,
        max_load1=max(peak),
        wall_s=round(time.time() - t, 1),
        rc=rc,
        calm=bool(m0["priority"] or max(peak) <= FRAC * m0["nproc"]),
        load=dict(mem_available_gb=mem0, samples=samples),
    )
    folder.mkdir(parents=True, exist_ok=True)
    if rc == -9 and not res.exists():
        # killed from outside (the kernel short of memory): an interrupted attempt, no load record, built again without counting
        (folder / "killed.json").write_text(json.dumps(rec))
        print(
            json.dumps(
                dict(
                    build=folder.name,
                    killed="SIGKILL",
                    min_mem_gb=min((s[2] for s in samples if s[2] is not None), default=None),
                )
            ),
            flush=True,
        )
        return dict(
            exported=False,
            status="builder_killed",
            reason="builder_killed rc=-9",
            wall_s=rec["wall_s"],
            build_record=rec,
        )
    r = (
        json.loads(res.read_text())
        if res.exists()
        else dict(exported=False, status="builder_process_failed", reason=f"builder_process_failed rc={rc}")
    )
    (folder / "build_record.json").write_text(json.dumps(rec))
    r["wall_s"] = rec["wall_s"]
    r["build_record"] = rec
    return r


def record(folder):
    f = Path(folder) / "build_record.json"
    return json.loads(f.read_text()) if f.exists() else None


# failures that are properties of the source data, final on any machine (only the missing-mesh failures are certain; every
# other failure could come from a decomposition stage that hit its time limit)
DATA_DEFECT = ("missing visual mesh",)


def counts(folder):
    """True when the result in folder stands: exported, a source-data defect, or failed on a calm machine"""
    f = Path(folder) / "build_result.json"
    b = json.loads(f.read_text()) if f.exists() else {}
    if b.get("exported") or any(x in str(b.get("reason") or "") for x in DATA_DEFECT):
        return True
    r = record(folder)
    return bool(r and r.get("calm"))


def set_aside(folder):
    """move a failed attempt that does not count (and its .log) to <builds>_overloaded/<name>[.k]; returns the new path"""
    folder = Path(folder)
    base = folder.parent.parent / (folder.parent.name + "_overloaded")
    base.mkdir(parents=True, exist_ok=True)
    k = 0
    while (base / (folder.name + (f".{k}" if k else ""))).exists():
        k += 1
    dst = base / (folder.name + (f".{k}" if k else ""))
    if folder.exists():
        folder.rename(dst)
    lg = folder.parent / (folder.name + ".log")
    if lg.exists():
        lg.rename(base / (dst.name + ".log"))
    return dst


def history(folder):
    """earlier attempts of this build that did not count: [{reason, record}] (oldest first)"""
    folder = Path(folder)
    base = folder.parent.parent / (folder.parent.name + "_overloaded")
    out = []
    for d in sorted(base.glob(folder.name + "*"), key=lambda p: (len(p.name), p.name)):
        if d.is_dir() and (d.name == folder.name or d.name.startswith(folder.name + ".")):
            b = d / "build_result.json"
            r = json.loads(b.read_text()) if b.exists() else {}
            out.append(
                dict(
                    attempt=d.name,
                    reason=str(r.get("reason") or r.get("status") or "no_result")[:160],
                    record=record(d),
                )
            )
    return out


def rebuilds(folder):
    """attempts of this build set aside after they ended without counting (with a result or a load record)"""
    return sum(1 for x in history(folder) if x["reason"] != "no_result" or x["record"])


def interrupted(folder):
    """an attempt an interrupted run left behind: neither a result nor a load record (also one the kernel killed: killed.json)"""
    folder = Path(folder)
    return folder.exists() and not (folder / "build_result.json").exists() and record(folder) is None


KILLS = 10


def kills(folder):
    """attempts of this build the kernel killed (killed.json), set aside or in folder"""
    folder = Path(folder)
    base = folder.parent.parent / (folder.parent.name + "_overloaded")
    return (folder / "killed.json").exists() + sum(
        1
        for d in base.glob(folder.name + "*")
        if (d.name == folder.name or d.name.startswith(folder.name + ".")) and (d / "killed.json").exists()
    )


def again(folder, retry=True):
    """whether the attempt in folder is set aside and the build run again: when an interrupted run left it (an attempt the
    kernel killed for memory included, up to KILLS of them: never a rebuild, never a failure); when it ended without counting,
    while fewer than REBUILDS such attempts are set aside"""
    folder = Path(folder)
    if not folder.exists():
        return False
    if interrupted(folder):
        return kills(folder) < KILLS
    return retry and not counts(folder) and rebuilds(folder) < REBUILDS


class Unsettled(BaseException):
    """A build left without a counted outcome (3 rebuilds that did not count, or KILLS memory kills). An ordered selection
    decides a later candidate only once every earlier one has a counted outcome, so whatever selects stops here
    (BaseException: no `except Exception` turns it into a failed candidate) and the operator decides."""


def settle(folder, retry=True):
    """raise Unsettled unless the attempt in folder has a counted outcome (only with retry)"""
    folder = Path(folder)
    if retry and not counts(folder):
        raise Unsettled(
            f"{folder.name}: no counted outcome after {rebuilds(folder)} rebuilds and {kills(folder)} memory kills ({folder})"
        )
