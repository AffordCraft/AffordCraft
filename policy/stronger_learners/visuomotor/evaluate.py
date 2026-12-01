"""Closed-loop evaluation of the visuomotor policies with the paper's protocol: ../../scenes/scene_runner.py unchanged,
settle 20, budget 1000, video and frames kept, seed S (episode i of a scene always uses seed S*100000+i, so a job is any
range of episode indices and a crashed runner resumes at its first missing episode).

Policies are served by serve.py (services_per_policy services each); each runner is attached to the service of its
policy that serves the fewest running runners. Runners start on the cards of spec["gpus"]: at most MAXPER runners per
card, one start per card per START_GAP seconds and, for runners, one start per START_GAP_ALL seconds over all cards;
among eligible cards the one with the fewest runners.
- CUDA error in a policy service log, or CUDA bad state / illegal memory access in a runner log: no new starts, ALERT
  written, running runners finish;
- CUDA out of memory in a runner log (OOM, judged only from the log text): infrastructure, like a render failure. The
  episodes that runner process was running when the first OOM line was written, and every later one of that process,
  are discarded: moved to crashed/ and run again (whole episode, same seed). Episodes it finished before that moment
  (episode.json written earlier) stay valid;
- an episode that ends in a runner exception (episode.json teacher_status = teacher_exception) is not a policy result:
  - render error (RENDER: the camera never activates, a black frame): the episode dir goes to crashed/ and the whole
    episode is run again (same seed = same initial scene); the step it failed at is recorded;
  - a CUDA initialization error at tick 0 with no frame written ("cuda_init"): run again;
  - any other runner exception: ALERT (stop and report);
- a runner that dies without a result (rc != 0) or whose output has not changed for STALL_MIN minutes (stopped through
  its own process group) is re-run from its first missing episode: infrastructure, not a failure;
- every launch of an episode is one run (counted from the runner.log start lines). A run that ended before the
  episode's first action (a render failure at tick 0, or a runner crash, stall, CUDA OOM or CUDA initialization error
  that left no frame of the episode; judged from reruns.jsonl, i.e. from the runner log and the episode's frame dirs,
  never from the policy's behaviour) does not count towards MAX_RUNS (3); an episode runs at most MAX_RUNS_TOTAL (10)
  times in all. An episode at either limit is held (not run again; its last episode dir goes to crashed/; listed in
  held.jsonl) and the other episodes go on; at the end the held episodes with every recorded failure of each are
  written to ALERT (reason "held episodes") and to completion.json. Nothing is skipped and no run is added beyond the
  limits. A relaunch runs only the contiguous missing episodes; finished episodes are kept and never re-run. A rerun
  takes a card its missing episodes have not run on if one is eligible, else a card other than the one of their last
  run, else that card;
- every re-run is listed in reruns.jsonl (cause, episode, run number, gpu, rc / error / step, log).

    $OPENVLA_OFT_PYTHON evaluate.py --spec configs/eval_heldout.json   (re-running resumes: finished episodes are kept)
spec = {"out": dir, "seed": 2600, "episodes": 10, "job": 2, "policies": {"V1_s0": manifest, ...}, "max_per_gpu": 3,
        "gpus": [0, 1, 2, 3], "services_per_policy": 4, "scenes": [optional subset], "budget": 1000}
"out" and the manifest paths may contain environment variables (e.g. ${AFFORDCRAFT_RUNS}); they are expanded.
Needs OPENVLA_OFT_PYTHON (python of the policy services) and AFFORDCRAFT_ISAAC_PYTHON (Isaac Sim 5.1 python)."""

import argparse
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
F = HERE.parents[1] / "scenes"
PYV = os.environ["OPENVLA_OFT_PYTHON"]
PYI = os.environ["AFFORDCRAFT_ISAAC_PYTHON"]
SCENES = [
    "cabinet_cup",
    "fridge_cup",
    "drawer_cup",
    "drawer_to_cabinet",
    "laptop_cup",
    "cabinet1_box",
    "microwave_box",
    "drawer_two",
    "drawer_to_fridge",
    "trashcan_box",
]
FATAL = re.compile(
    r"CUDA out of memory|OutOfMemoryError|cudaErrorMemoryAllocation|CUDA being in bad state|" r"illegal memory access"
)
OOM = re.compile(r"CUDA out of memory|OutOfMemoryError|cudaErrorMemoryAllocation")
FATAL_OTHER = re.compile(r"CUDA being in bad state|illegal memory access")
# Kit writes this at start-up for every card its Vulkan list has and CUDA does not see (e.g. cards left out of
# CUDA_VISIBLE_DEVICES); the runner works normally, so a line with it is not a fatal match
KIT_SKIP_WARN = "Skipping NVIDIA GPU due CUDA being in bad state"
KIT_TS = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)")
RENDER = re.compile(
    r"camera_rgb_activation_failed|wrist_camera_rgb_activation_failed|missing_rgb_after_raw_isaac_retry|"
    r"missing_wrist_rgb"
)
START_RE = re.compile(r"^\S+ \S+ start (\S+) (\S+) k (\d+) (?:n (\d+) )?of (\d+) \+ (\d+) attempt (\d+) gpu (\d+)")
START_GAP, STALL_MIN = 30, 15
START_GAP_ALL, MAX_PER_GPU_CAP, MAX_RUNS = 45, 3, 3
MAX_RUNS_TOTAL = 10

p = argparse.ArgumentParser()
p.add_argument("--spec", required=True)
p.add_argument("--max_per_gpu", type=int, default=None, help="override the per-card runner cap (scheduling only)")
a = p.parse_args()
spec = json.load(open(a.spec))
OUT = Path(os.path.expandvars(spec["out"]))
OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "runner.log", "a")
MAXPER = min(spec.get("max_per_gpu", 4), MAX_PER_GPU_CAP, a.max_per_gpu or 99)
GPUS = list(spec["gpus"])
EP, JOB, SEED, BUDGET = spec["episodes"], spec["job"], spec["seed"], spec.get("budget", 1000)
scenes = spec.get("scenes", SCENES)


def log(*x):
    LOG.write(time.strftime("%F %T ") + " ".join(str(v) for v in x) + "\n")
    LOG.flush()


def ep_ok(x):
    """A finished episode that is a policy result (not a runner exception)."""
    try:
        return json.load(open(x / "episode.json")).get("teacher_status") != "teacher_exception"
    except (OSError, ValueError):
        return False


def done_indices(d):
    return {int(x.name.split("_")[1]) for x in d.glob("episode_*") if ep_ok(x)} if d.exists() else set()


def newest_mtime(d):
    t = 0.0
    for root, _, files in os.walk(d):
        for f in files[-3:]:
            try:
                t = max(t, os.path.getmtime(os.path.join(root, f)))
            except OSError:
                pass
    return t


def launches():
    """(policy, scene, episode) -> [(gpu, job dir name, attempt), ...] from the runner.log start lines (both formats)."""
    out = {}
    try:
        for line in open(OUT / "runner.log"):
            m = START_RE.match(line)
            if not m:
                continue
            pol, sc, k, n, k0, nn, att, g = m.groups()
            k, k0 = int(k), int(k0)
            end = k + int(n) if n else k0 + int(nn)
            for i in range(k, end):
                out.setdefault((pol, sc, i), []).append((int(g), f"{sc}__k{k0:02d}", int(att)))
    except OSError:
        pass
    return out


alert = OUT / "ALERT"
last_start = {g: 0.0 for g in GPUS}
last_any = [0.0]
ours = {g: 0 for g in GPUS}
services = {}
seen = set()
try:
    for line in open(OUT / "reruns.jsonl"):
        r0 = json.loads(line)
        if "ep_mtime" in r0:
            seen.add((r0["policy"], r0["scene"], r0["episode"], r0["ep_mtime"]))
except (OSError, ValueError):
    pass


HELD = set()
try:
    for line in open(OUT / "held.jsonl"):
        r0 = json.loads(line)
        HELD.add((r0["policy"], r0["scene"], int(r0["episode"])))
except (OSError, ValueError):
    pass


def frames_in(d):
    """Frame files written in episode dir d (both cameras); 0 if there are none."""
    n = 0
    for sub in ("frames", "frames_wrist"):
        try:
            n += sum(1 for _ in (d / sub).iterdir())
        except OSError:
            pass
    return n


def run_failures(pol, sc, i):
    """Runner log name -> "pre" or "post" for the failed runs of episode i, from reruns.jsonl. "pre" = ended before the
    first action: a render failure at tick 0, a runner crash, stall or CUDA OOM that left no frame of the episode
    (frames_written 0), or a CUDA initialization error at tick 0 with no frame (cuda_init). Anything else (a later
    tick, frames written, no frames_written field, another cause) is "post"; one "post" record of a run makes the run
    "post"."""
    out = {}
    try:
        for line in open(OUT / "reruns.jsonl"):
            r = json.loads(line)
            if r.get("policy") != pol or r.get("scene") != sc or not r.get("log"):
                continue
            eps = set(r.get("episodes") or [])
            if r.get("episode") is not None:
                eps.add(r["episode"])
            if i not in eps:
                continue
            c = r.get("cause")
            if c == "render":
                pre = r.get("failed_at_tick") == 0
            elif c in ("runner_crash", "stall", "cuda_oom"):
                pre = (r.get("frames_written") or {}).get(str(i)) == 0
            elif c == "cuda_init":
                pre = r.get("failed_at_tick") == 0 and (r.get("frames_written") or {}).get(str(i)) == 0
            else:
                pre = False
            k = os.path.basename(r["log"])
            out[k] = "pre" if pre and out.get(k, "pre") == "pre" else "post"
    except (OSError, ValueError):
        pass
    return out


def run_counts(j, i, L):
    """(runs in all, runs that did not end before the first action) of episode i of job j. A run with no record
    counts as not before the first action."""
    runs = L.get((j["policy"], j["scene"], i), [])
    f = run_failures(j["policy"], j["scene"], i)
    return len(runs), sum(1 for _, jd, att in runs if f.get(f"{jd}.att{att}.log") != "pre")


def at_limit(j, i, L):
    n, post = run_counts(j, i, L)
    return n >= MAX_RUNS_TOTAL or post >= MAX_RUNS


def held_in(j):
    return sorted(i for p, s, i in HELD if p == j["policy"] and s == j["scene"] and j["k0"] <= i < j["k0"] + j["n"])


def hold(j, i, L, why=None):
    """Episode i of job j reached a run limit: held (never run again by this scheduler), its last episode dir moved to
    crashed/ so that no partial result is read, recorded in held.jsonl."""
    key = (j["policy"], j["scene"], i)
    if key in HELD:
        return
    n, post = run_counts(j, i, L)
    HELD.add(key)
    d = j["dest"] / f"episode_{i:04d}"
    if d.exists():
        crashed = OUT / "crashed" / j["policy"]
        crashed.mkdir(parents=True, exist_ok=True)
        d.rename(crashed / f"{j['scene']}_episode_{i:04d}_{time.strftime('%H%M%S')}_held")
    rec = dict(
        time=time.strftime("%F %T"),
        policy=j["policy"],
        scene=j["scene"],
        episode=i,
        runs=n,
        runs_past_first_action=post,
        limit=why
        or (f"runs in all {MAX_RUNS_TOTAL}" if n >= MAX_RUNS_TOTAL else f"runs past the first action {MAX_RUNS}"),
    )
    with open(OUT / "held.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    log("held", json.dumps(rec))


def hold_at_limit(j, L):
    """Hold every missing, not yet held episode of job j that has reached a run limit."""
    have = done_indices(j["dest"])
    for i in range(j["k0"], j["k0"] + j["n"]):
        if i not in have and (j["policy"], j["scene"], i) not in HELD and at_limit(j, i, L):
            hold(j, i, L)


def final_report():
    """Held episodes with every recorded failure of each; written to ALERT (reason "held episodes") unless an ALERT
    exists already. Returns the list."""
    recs = []
    try:
        recs = [json.loads(x) for x in open(OUT / "reruns.jsonl")]
    except (OSError, ValueError):
        pass
    out = []
    for p, s, i in sorted(HELD):
        fails = []
        for r in recs:
            eps = set(r.get("episodes") or [])
            if r.get("episode") is not None:
                eps.add(r["episode"])
            if r.get("policy") == p and r.get("scene") == s and i in eps:
                fails.append(
                    dict(
                        time=r.get("time"),
                        cause=r.get("cause"),
                        gpu=r.get("gpu"),
                        rc=r.get("rc"),
                        error=str(r.get("error", ""))[:120],
                        failed_at_tick=r.get("failed_at_tick"),
                        frames=(r.get("frames_written") or {}).get(str(i)),
                        log=os.path.basename(r.get("log") or ""),
                    )
                )
        out.append(dict(policy=p, scene=s, episode=i, failures=fails))
    if out:
        set_alert(reason="held episodes", n_held=len(out), held=out)
    return out


def note_rerun(rec):
    rec = dict(time=time.strftime("%F %T"), **rec)
    with open(OUT / "reruns.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    log(
        "rerun",
        rec["cause"],
        rec["policy"],
        rec["scene"],
        "episode",
        rec.get("episode", rec.get("episodes")),
        "run",
        rec.get("run"),
        "gpu",
        rec.get("gpu"),
        str(rec.get("error", rec.get("rc", "")))[:90],
    )


def set_alert(**rec):
    if not alert.exists():
        alert.write_text(json.dumps(dict(time=time.strftime("%F %T"), **rec)))
        log("ALERT", json.dumps(rec)[:300])


CUDA_INIT = re.compile(r"cudaErrorInitializationError|no suitable CUDA GPU was found")


def text_of(path):
    try:
        return open(path, "rb").read().decode("utf-8", "replace")
    except OSError:
        return ""


def check_exceptions(j, logf=None):
    """Record every episode of this job dir that ended in a runner exception and is not recorded yet."""
    errs = {}
    try:
        for line in open(j["dest"] / "summary.jsonl"):
            e = json.loads(line)
            if e.get("teacher_status") == "teacher_exception":
                errs[e.get("episode")] = e.get("error", "")
    except (OSError, ValueError):
        pass
    L = launches()
    for x in sorted(j["dest"].glob("episode_*")):
        try:
            e = json.load(open(x / "episode.json"))
        except (OSError, ValueError):
            continue
        if e.get("teacher_status") != "teacher_exception":
            continue
        i = int(x.name.split("_")[1])
        mt = round(os.path.getmtime(x / "episode.json"), 3)
        if (j["policy"], j["scene"], i, mt) in seen:
            continue
        seen.add((j["policy"], j["scene"], i, mt))
        runs = L.get((j["policy"], j["scene"], i), [])
        gpu, jd, att = runs[-1] if runs else (None, j["dest"].name, None)
        lf = logf or (j["dest"].parent / f"{jd}.att{att}.log" if att else None)
        err = errs.get(i, "")
        if not RENDER.search(err or "") and lf is not None:
            try:
                txt = open(lf, "rb").read().decode("utf-8", "replace")
                hit = RENDER.search(txt)
                err = err or (hit.group(0) if hit else "")
            except OSError:
                pass
        cause = "render" if RENDER.search(err or "") else "runner_exception"
        fr = frames_in(x)
        if (
            cause == "runner_exception"
            and e.get("ticks") == 0
            and fr == 0
            and lf is not None
            and CUDA_INIT.search(text_of(lf))
        ):
            cause = "cuda_init"
        rec = dict(
            cause=cause,
            policy=j["policy"],
            scene=j["scene"],
            episode=i,
            run=len(runs),
            gpu=gpu,
            error=(err or "")[:300],
            failed_at_tick=e.get("ticks"),
            ep_mtime=mt,
            log=str(lf),
        )
        if cause == "cuda_init":
            rec["frames_written"] = {str(i): fr}
        note_rerun(rec)
        if cause not in ("render", "cuda_init"):
            set_alert(reason="runner exception that is not a render error", **rec)


def pick_gpu(spread=True, avoid=()):
    now = time.time()
    ok = [g for g in GPUS if g not in avoid and now - last_start[g] >= START_GAP and (not spread or ours[g] < MAXPER)]
    if not ok or (spread and now - last_any[0] < START_GAP_ALL):
        return None
    return min(ok, key=lambda g: ours[g])


# services: NSERV per policy (each runner uses its policy's least-used service)
NSERV = spec.get("services_per_policy", 1)
for name, manifest in spec["policies"].items():
    services[name] = []
    (OUT / name).mkdir(parents=True, exist_ok=True)
    for si in range(NSERV):
        sdir = OUT / name / f"service{si}"
        if sdir.exists():
            sdir.rename(OUT / name / f"{sdir.name}_old_{int(time.time())}")
        sock = f"/tmp/vmeval_{name}_{si}_{os.getpid()}.sock"
        while True:
            g = pick_gpu(spread=False)
            if g is not None:
                break
            log("service", name, si, "waiting for a card")
            time.sleep(30)
        slog = OUT / name / f"service{si}.log"
        proc = subprocess.Popen(
            [
                PYV,
                str(HERE / "serve.py"),
                "--manifest",
                os.path.expandvars(manifest),
                "--gpu",
                str(g),
                "--output",
                str(sdir),
                "--socket",
                sock,
                "--variant",
                name,
            ],
            stdout=open(slog, "a"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
            cwd=str(HERE),
        )
        last_start[g] = time.time()
        for _ in range(300):
            if (sdir / "ready.json").exists() or proc.poll() is not None:
                break
            time.sleep(2)
        if not (sdir / "ready.json").exists():
            log("service", name, si, "not ready; exit", proc.poll())
            raise SystemExit("service_not_ready " + name)
        services[name].append(dict(proc=proc, sock=sock, gpu=g, n=0, log=slog, name=f"{name}/service{si}"))
        log("service", name, si, "ready gpu", g, "pid", proc.pid)

# jobs (attempt numbers continue after the highest existing .att<N>.log, so logs are never overwritten)
jobs = []
for name in spec["policies"]:
    for sc in scenes:
        for k0 in range(0, EP, JOB):
            dest = OUT / name / f"{sc}__k{k0:02d}"
            prev = [
                int(m.group(1))
                for x in (OUT / name).glob(f"{dest.name}.att*.log")
                for m in [re.search(r"\.att(\d+)\.log$", x.name)]
                if m
            ]
            jobs.append(dict(policy=name, scene=sc, k0=k0, n=min(JOB, EP - k0), attempts=max(prev or [0]), dest=dest))
for j in jobs:
    if j["dest"].exists():
        check_exceptions(j)
pending = [j for j in jobs if len(done_indices(j["dest"]) & set(range(j["k0"], j["k0"] + j["n"]))) < j["n"]]
log(
    "jobs",
    len(jobs),
    "pending",
    len(pending),
    "max_per_gpu",
    MAXPER,
    "start_gap_all",
    START_GAP_ALL,
    "max_runs",
    MAX_RUNS,
    "max_runs_total",
    MAX_RUNS_TOTAL,
    "held",
    len(HELD),
)
running = []


def first_missing(j):
    have = done_indices(j["dest"])
    for i in range(j["k0"], j["k0"] + j["n"]):
        if i not in have and (j["policy"], j["scene"], i) not in HELD:
            return i
    return None


def launch(j, g):
    L = launches()
    hold_at_limit(j, L)
    k = first_missing(j)
    if k is None:
        return False
    have = done_indices(j["dest"])
    m = 1
    while k + m < j["k0"] + j["n"] and (k + m) not in have and (j["policy"], j["scene"], k + m) not in HELD:
        m += 1
    crashed = OUT / "crashed" / j["policy"]
    crashed.mkdir(parents=True, exist_ok=True)
    for i in range(k, k + m):
        d = j["dest"] / f"episode_{i:04d}"
        if d.exists():
            d.rename(crashed / f"{j['scene']}_episode_{i:04d}_{time.strftime('%H%M%S')}")
    j["attempts"] += 1
    j["dest"].mkdir(parents=True, exist_ok=True)
    logf = j["dest"].parent / f"{j['dest'].name}.att{j['attempts']}.log"
    sv = min(services[j["policy"]], key=lambda s: s["n"])
    sv["n"] += 1
    cmd = [
        "env",
        "OMP_NUM_THREADS=4",
        PYI,
        str(F / "scene_runner.py"),
        "--gpu",
        str(g),
        "--scene",
        j["scene"],
        "--episodes",
        str(m),
        "--start-index",
        str(k),
        "--seed",
        str(SEED),
        "--output",
        str(j["dest"]),
        "--mode",
        "policy",
        "--policy-socket",
        sv["sock"],
        "--variant",
        j["policy"],
        "--settle-ticks",
        "20",
        "--keep-frames",
        "true",
        "--video",
        "true",
        "--budget-ticks",
        str(BUDGET),
    ]
    proc = subprocess.Popen(cmd, stdout=open(logf, "w"), stderr=subprocess.STDOUT, start_new_session=True, cwd=str(F))
    ours[g] += 1
    last_start[g] = time.time()
    last_any[0] = time.time()
    running.append(dict(job=j, proc=proc, gpu=g, log=logf, t0=time.time(), seen=time.time(), sv=sv, k=k, m=m))
    log(
        "start",
        j["policy"],
        j["scene"],
        "k",
        k,
        "n",
        m,
        "of",
        j["k0"],
        "+",
        j["n"],
        "attempt",
        j["attempts"],
        "gpu",
        g,
        "pid",
        proc.pid,
        "service",
        sv["name"],
    )
    return True


def fatal_in(path):
    """First FATAL match in the last 200,000 bytes of a log, line by line: the first, cut line of the window is left
    out (each line has been read whole by an earlier call), and so is every line with Kit's start-up warning
    KIT_SKIP_WARN."""
    try:
        with open(path, "rb") as f:
            start = max(0, os.path.getsize(path) - 200000)
            f.seek(start)
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return None
    lines = text.split("\n")
    for line in lines[1:] if start > 0 else lines:
        if KIT_SKIP_WARN in line:
            continue
        m = FATAL.search(line)
        if m:
            return m
    return None


def oom_time(logf, fallback):
    """Epoch of the first OOM line in a runner log (Kit lines start with a UTC timestamp); fallback if none."""
    from datetime import datetime, timezone

    try:
        for line in open(logf, "rb"):
            t = line.decode("utf-8", "replace")
            if OOM.search(t):
                m = KIT_TS.match(t)
                if m:
                    return datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%SZ").replace(
                        tzinfo=timezone.utc
                    ).timestamp(), OOM.search(t).group(0)
                return fallback, OOM.search(t).group(0)
    except OSError:
        pass
    return fallback, "OOM"


def handle_oom(j, k, m, logf, gpu, fallback):
    """Episodes [k, k+m) of one runner process whose log has an OOM: those not finished before the first OOM line are
    discarded (moved to crashed/, run again); those finished before it stay."""
    t_oom, match = oom_time(logf, fallback)
    crashed = OUT / "crashed" / j["policy"]
    crashed.mkdir(parents=True, exist_ok=True)
    discarded, kept, fw = [], [], {}
    for i in range(k, k + m):
        d = j["dest"] / f"episode_{i:04d}"
        ej = d / "episode.json"
        if ej.exists() and os.path.getmtime(ej) < t_oom:
            kept.append(i)
            continue
        discarded.append(i)
        fw[str(i)] = frames_in(d)
        if d.exists():
            d.rename(crashed / f"{j['scene']}_episode_{i:04d}_{time.strftime('%H%M%S')}_oom")
    L = launches()
    note_rerun(
        dict(
            cause="cuda_oom",
            policy=j["policy"],
            scene=j["scene"],
            episodes=discarded,
            kept_before_oom=kept,
            run=None,
            run_numbers={str(i): len(L.get((j["policy"], j["scene"], i), [])) for i in discarded},
            frames_written=fw,
            gpu=gpu,
            error=match,
            oom_time=time.strftime("%F %T", time.localtime(t_oom)),
            log=str(logf),
        )
    )


def oom_logs_done():
    done = set()
    try:
        for line in open(OUT / "reruns.jsonl"):
            x = json.loads(line)
            if x.get("cause") in ("cuda_oom", "cuda_error"):
                done.add(x.get("log"))
    except (OSError, ValueError):
        pass
    return done


# OOM in runner logs of an earlier, interrupted run of this scheduler that were not handled yet (their episodes would
# otherwise count)
_done = oom_logs_done()
try:
    for line in open(OUT / "runner.log"):
        mm = START_RE.match(line)
        if not mm:
            continue
        pol, sc, k, n, k0, nn, att, g = mm.groups()
        k, k0 = int(k), int(k0)
        m = int(n) if n else k0 + int(nn) - k
        lf = OUT / pol / f"{sc}__k{k0:02d}.att{att}.log"
        if str(lf) in _done or not lf.exists():
            continue
        try:
            txt = open(lf, "rb").read().decode("utf-8", "replace")
        except OSError:
            continue
        if OOM.search(txt):
            jj = next((x for x in jobs if x["policy"] == pol and x["scene"] == sc and x["k0"] == k0), None)
            if jj is not None:
                handle_oom(jj, k, m, lf, int(g), os.path.getmtime(lf))
                _done.add(str(lf))
except OSError:
    pass
pending = [j for j in jobs if first_missing(j) is not None]


def tried_gpus(j, L):
    """Cards on which the missing, not held episodes of job j ran before (runner.log start lines)."""
    have = done_indices(j["dest"])
    return {
        x[0]
        for i in range(j["k0"], j["k0"] + j["n"])
        if i not in have and (j["policy"], j["scene"], i) not in HELD
        for x in L.get((j["policy"], j["scene"], i), [])
    }


def at_cap(j, L):
    """A missing, not held episode of job j has reached a run limit (it is then held)."""
    have = done_indices(j["dest"])
    return any(
        at_limit(j, i, L)
        for i in range(j["k0"], j["k0"] + j["n"])
        if i not in have and (j["policy"], j["scene"], i) not in HELD
    )


def choose_launch():
    """Next start as (job, card), or (None, None). Episodes at a run limit are held first; a job left with held episodes
    only leaves the queue. Then the first pending job, on the best eligible card if its missing, not held episodes have
    not run there; else on another eligible card they have not run on; else on an eligible card other than the one of
    their last run; else on that card."""
    g = pick_gpu()
    if g is None:
        return None, None
    L = launches()
    for jx in list(pending):
        if at_cap(jx, L):
            hold_at_limit(jx, L)
        if first_missing(jx) is None:
            pending.remove(jx)
            log("INCOMPLETE", jx["policy"], jx["scene"], "k0", jx["k0"], "held", held_in(jx))
            continue
        av = tried_gpus(jx, L)
        if g not in av:
            return jx, g
        g2 = pick_gpu(avoid=av)
        if g2 is not None:
            log("other_card", jx["policy"], jx["scene"], "k0", jx["k0"], "ran_on", sorted(av), "gpu", g2)
            return jx, g2
        last = last_gpu(jx, L)
        if g != last:
            log("tried_card", jx["policy"], jx["scene"], "k0", jx["k0"], "ran_on", sorted(av), "last", last, "gpu", g)
            return jx, g
        g3 = pick_gpu(avoid={last})
        g3 = g if g3 is None else g3
        log("tried_card", jx["policy"], jx["scene"], "k0", jx["k0"], "ran_on", sorted(av), "last", last, "gpu", g3)
        return jx, g3
    return None, None


def last_gpu(j, L):
    """Card of the last run of the first missing, not held episode of job j (None if it has not run)."""
    i = first_missing(j)
    runs = L.get((j["policy"], j["scene"], i), []) if i is not None else []
    return runs[-1][0] if runs else None


def only_pre(j, L):
    """Every missing, not held episode of job j has failed only before the first action so far."""
    have = done_indices(j["dest"])
    return all(
        run_counts(j, i, L)[1] == 0
        for i in range(j["k0"], j["k0"] + j["n"])
        if i not in have and (j["policy"], j["scene"], i) not in HELD
    )


while pending or running:
    for r in list(running):
        j, rc = r["job"], r["proc"].poll()
        mf = fatal_in(r["log"])
        if mf and FATAL_OTHER.search(mf.group(0)):
            set_alert(log=str(r["log"]), match=mf.group(0), gpu=r["gpu"])
        elif mf and not r.get("oom"):
            r["oom"] = time.time() - 20
            log(
                "cuda_oom",
                j["policy"],
                j["scene"],
                "k",
                r["k"],
                "n",
                r["m"],
                "gpu",
                r["gpu"],
                mf.group(0),
                "(episodes from the OOM on will be run again)",
            )
        if rc is None:
            t = newest_mtime(j["dest"])
            if t > r["seen"]:
                r["seen"] = t
            if time.time() - max(r["seen"], r["t0"]) > STALL_MIN * 60:
                log(
                    "stall",
                    j["policy"],
                    j["scene"],
                    "pid",
                    r["proc"].pid,
                    "gpu",
                    r["gpu"],
                    "-> stop and resume (infrastructure)",
                )
                try:
                    os.killpg(r["proc"].pid, signal.SIGTERM)
                    time.sleep(20)
                    os.killpg(r["proc"].pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                r["proc"].wait()
                rc = "stalled"
            else:
                continue
        running.remove(r)
        ours[r["gpu"]] -= 1
        r["sv"]["n"] -= 1
        fw = {str(i): frames_in(j["dest"] / f"episode_{i:04d}") for i in range(r["k"], r["k"] + r["m"])}
        if r.get("oom"):
            handle_oom(j, r["k"], r["m"], r["log"], r["gpu"], r["oom"])
        check_exceptions(j, r["log"])
        have = done_indices(j["dest"])
        lost = [
            i
            for i in range(r["k"], r["k"] + r["m"])
            if i not in have and not (j["dest"] / f"episode_{i:04d}" / "episode.json").exists()
        ]
        if lost and rc != 0:
            L = launches()
            note_rerun(
                dict(
                    cause="stall" if rc == "stalled" else "runner_crash",
                    policy=j["policy"],
                    scene=j["scene"],
                    episodes=lost,
                    run=None,
                    run_numbers={str(i): len(L.get((j["policy"], j["scene"], i), [])) for i in lost},
                    frames_written={str(i): fw[str(i)] for i in lost},
                    gpu=r["gpu"],
                    rc=rc,
                    log=str(r["log"]),
                )
            )
        k = first_missing(j)
        log(
            "exit",
            j["policy"],
            j["scene"],
            "k0",
            j["k0"],
            "rc",
            rc,
            "gpu",
            r["gpu"],
            "next_missing",
            k,
            "minutes",
            round((time.time() - r["t0"]) / 60, 1),
        )
        if k is not None:
            pending.insert(0, j)
    for sv in [x for lst in services.values() for x in lst]:
        if sv["proc"].poll() is not None:
            set_alert(service=sv["name"], exit=sv["proc"].poll(), reason="service died")
        mf = fatal_in(sv["log"])
        if mf:
            set_alert(service=sv["name"], match=mf.group(0))
    while pending and not alert.exists():
        j, g = choose_launch()
        if j is None:
            break
        pending.remove(j)
        if not launch(j, g):
            log("INCOMPLETE", j["policy"], j["scene"], "k0", j["k0"], "held", held_in(j))
    if alert.exists() and not running:
        break
    time.sleep(10)

for sv in [x for lst in services.values() for x in lst]:
    try:
        os.killpg(sv["proc"].pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
held_list = final_report()
summary = {}
for j in jobs:
    have = done_indices(j["dest"]) & set(range(j["k0"], j["k0"] + j["n"]))
    summary.setdefault(j["policy"], {}).setdefault(j["scene"], 0)
    summary[j["policy"]][j["scene"]] += len(have)
(OUT / "completion.json").write_text(
    json.dumps(
        dict(
            episodes_done=summary,
            alert=alert.exists(),
            held=held_list,
            incomplete=bool(held_list),
            time=time.strftime("%F %T"),
        ),
        indent=1,
    )
)
log("finished", json.dumps(summary), "alert", alert.exists(), "held", len(held_list))
