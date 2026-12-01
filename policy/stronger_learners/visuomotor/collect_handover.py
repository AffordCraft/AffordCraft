"""Collection of hand-over episodes: the served visuomotor policy acts until a hand-over point and the scripted
teacher finishes the episode (scene_runner_handover.py --mode handover, with spec["handover_args"]); the budget comes
from the spec (1200 ticks, as the paper's DAgger collection); settle 20, video and frames kept, seed S (episode i of a
scene always uses seed S*100000+i, so a job is any range of episode indices and a crashed runner resumes at its first
missing episode).

Policies are served by serve.py (services_per_policy services each); each runner is attached to the service of its
policy that serves the fewest running runners. One policy per job: job jj of scene s is served by
policies[(jj + s) % len(policies)] (spec order, s = position of the scene in SCENES), so the policies take turns.
Runners start on the cards of spec["gpus"]: at most MAXPER runners per card, one start per card per START_GAP seconds
and, for runners, one start per START_GAP_ALL seconds over all cards; among eligible cards the one with the fewest
runners. A relaunch goes to a card on which its missing episodes have not run before; it waits for such a card while
later jobs start.
- CUDA error in a policy service log, or CUDA bad state / illegal memory access in a runner log: no new starts, ALERT
  written, running runners finish;
- CUDA out of memory in a runner log (OOM, judged only from the log text): infrastructure, like a render failure. The
  episodes that runner process was running when the first OOM line was written, and every later one of that process,
  are discarded: moved to crashed/ and run again (whole episode, same seed). Episodes it finished before that moment
  (episode.json written earlier) stay valid;
- an episode that ends in teacher_exception with a teacher-primitive error after the hand-over (TEACHER_ERR:
  open_failed, grasp_failed, lift_failed, object_too_wide, door_too_thick) is a result (the teacher could not finish);
  any other runner exception is not a result:
  - render error (RENDER: the camera never activates, a black frame): the episode dir goes to crashed/ and the whole
    episode is run again (same seed = same initial scene); the step it failed at is recorded;
  - any other runner exception: ALERT (stop and report);
- a runner that dies without a result (rc != 0) or whose output has not changed for STALL_MIN minutes (stopped through
  its own process group) is re-run from its first missing episode: infrastructure, not a failure;
- every launch of an episode is one run (counted from the runner.log start lines); an episode runs at most MAX_RUNS (3)
  times. An episode whose three runs all ended before its first action (a render failure at tick 0, or a runner crash,
  stall or CUDA OOM that left no frame of the episode; judged from reruns.jsonl) gets a fourth run on a card where it
  has not run; with spec["fourth_run_infra"], so does an episode whose runs were all infrastructure failures judged
  from the logs (a render failure at any tick, or a crash / OOM / stall that left no frame of it). After a fourth run
  the episode is skipped (not collected; skipped.jsonl, left out of completion.json) only if that run also ended
  before the first action; any other episode at the cap is an ALERT (stop and report). More than MAX_SKIP (5) skipped
  episodes in total: ALERT. A relaunch runs only the contiguous missing episodes; finished episodes are kept and never
  re-run;
- every re-run is listed in reruns.jsonl (cause, episode, run number, gpu, rc / error / step, log).

    $OPENVLA_OFT_PYTHON collect_handover.py --spec configs/collect_handover.json   (re-running resumes)
spec = {"out": dir, "seed": 3200, "episodes": 30, "job": 2, "budget": 1200, "policies": {"V1_s100": manifest, ...},
        "services_per_policy": 2, "handover_args": [], "fourth_run_infra": true, "max_per_gpu": 2, "gpus": [0, 1, 2, 3]}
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
RUNNER = HERE / "scene_runner_handover.py"
TEACHER_ERR = re.compile(r"^(open_failed|grasp_failed|lift_failed|object_too_wide|door_too_thick):")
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
KIT_TS = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)")
RENDER = re.compile(
    r"camera_rgb_activation_failed|wrist_camera_rgb_activation_failed|missing_rgb_after_raw_isaac_retry|"
    r"missing_wrist_rgb"
)
START_RE = re.compile(r"^\S+ \S+ start (\S+) (\S+) k (\d+) (?:n (\d+) )?of (\d+) \+ (\d+) attempt (\d+) gpu (\d+)")
START_GAP, STALL_MIN = 30, 15
START_GAP_ALL, MAX_PER_GPU_CAP, MAX_RUNS = 45, 3, 3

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
    """A finished episode: no exception, or a teacher primitive that failed after the hand-over (a result)."""
    try:
        e = json.load(open(x / "episode.json"))
    except (OSError, ValueError):
        return False
    return e.get("teacher_status") != "teacher_exception" or bool(
        TEACHER_ERR.match(str(e["result"].get("teacher_error") or ""))
    )


MAX_SKIP = 5
SKIP = set()
try:
    for line in open(OUT / "skipped.jsonl"):
        r = json.loads(line)
        if r.get("rule") == "fourth_run_before_first_action":
            SKIP.add((r["policy"], r["scene"], int(r["episode"])))
except (OSError, ValueError):
    pass
MAX_RUNS_PRE = 4
FOURTH_INFRA = bool(spec.get("fourth_run_infra", False))


def skipped(d):
    """Episodes of job dir d (OUT/<policy>/<scene>__kNN) that are not collected."""
    return {i for p, s, i in SKIP if p == d.parent.name and s == d.name.split("__k")[0]}


def done_indices(d):
    got = {int(x.name.split("_")[1]) for x in d.glob("episode_*") if ep_ok(x)} if d.exists() else set()
    return got | skipped(d)


def frames_in(d):
    """Frame files written in episode dir d (both cameras); 0 if there are none."""
    n = 0
    for sub in ("frames", "frames_wrist"):
        try:
            n += sum(1 for _ in (d / sub).iterdir())
        except OSError:
            pass
    return n


def pre_tick0_logs(pol, sc, i):
    """Runs (runner logs) of an episode that ended before its first action, from reruns.jsonl: a render failure at
    tick 0, or a runner crash / stall / CUDA OOM that left no frame of the episode. A run with any other record of
    this episode (a later tick, frames written, no frames_written field) does not count."""
    good, bad = set(), set()
    try:
        for line in open(OUT / "reruns.jsonl"):
            r = json.loads(line)
            if r.get("policy") != pol or r.get("scene") != sc:
                continue
            if r.get("cause") == "render" and r.get("episode") == i:
                (good if r.get("failed_at_tick") == 0 else bad).add(r.get("log"))
            elif r.get("cause") in ("runner_crash", "stall", "cuda_oom") and i in (r.get("episodes") or []):
                (good if (r.get("frames_written") or {}).get(str(i)) == 0 else bad).add(r.get("log"))
    except (OSError, ValueError):
        pass
    return good - bad


def all_runs_before_first_action(j, i, L):
    """Every launch of episode i of job j (runner.log) ended before the episode's first action."""
    runs = {str(j["dest"].parent / f"{jd}.att{att}.log") for _, jd, att in L.get((j["policy"], j["scene"], i), [])}
    return len(runs) >= MAX_RUNS and runs <= pre_tick0_logs(j["policy"], j["scene"], i)


def infra_logs(pol, sc, i):
    """Runs (runner logs) of an episode that ended in an infrastructure failure judged from the logs (reruns.jsonl): a
    render failure at any tick, or a runner crash / stall / CUDA OOM that left no frame of the episode. A run with a
    crash / stall / OOM record after frames were written, or without frames_written, does not count."""
    good, bad = set(), set()
    try:
        for line in open(OUT / "reruns.jsonl"):
            r = json.loads(line)
            if r.get("policy") != pol or r.get("scene") != sc:
                continue
            if r.get("cause") == "render" and r.get("episode") == i:
                good.add(r.get("log"))
            elif r.get("cause") in ("runner_crash", "stall", "cuda_oom") and i in (r.get("episodes") or []):
                (good if (r.get("frames_written") or {}).get(str(i)) == 0 else bad).add(r.get("log"))
    except (OSError, ValueError):
        pass
    return good - bad


def fourth_run_allowed(j, i, L):
    """Episode i of job j may get a fourth run: all its runs ended before the first action; or, with
    spec["fourth_run_infra"], all were infrastructure failures (infra_logs)."""
    if all_runs_before_first_action(j, i, L):
        return True
    runs = {str(j["dest"].parent / f"{jd}.att{att}.log") for _, jd, att in L.get((j["policy"], j["scene"], i), [])}
    return FOURTH_INFRA and len(runs) >= MAX_RUNS and runs <= infra_logs(j["policy"], j["scene"], i)


def last_run_before_first_action(j, i, L):
    """The latest launch of episode i of job j ended before the episode's first action."""
    runs = L.get((j["policy"], j["scene"], i), [])
    if not runs:
        return False
    _, jd, att = runs[-1]
    return str(j["dest"].parent / f"{jd}.att{att}.log") in pre_tick0_logs(j["policy"], j["scene"], i)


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
        if e.get("teacher_status") != "teacher_exception" or TEACHER_ERR.match(
            str(e["result"].get("teacher_error") or "")
        ):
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
        note_rerun(rec)
        if cause != "render":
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
        sock = f"/tmp/vmcoll_{name}_{si}_{os.getpid()}.sock"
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
POLS = list(spec["policies"])
for name in POLS:
    for sc in scenes:
        for jj, k0 in enumerate(range(0, EP, JOB)):
            if POLS[(jj + SCENES.index(sc)) % len(POLS)] != name:
                continue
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
log("skip", json.dumps(sorted(SKIP)))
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
)
running = []


def first_missing(j):
    have = done_indices(j["dest"])
    for i in range(j["k0"], j["k0"] + j["n"]):
        if i not in have:
            return i
    return None


def launch(j, g):
    k = first_missing(j)
    have = done_indices(j["dest"])
    m = 1
    while k + m < j["k0"] + j["n"] and (k + m) not in have:
        m += 1
    L = launches()
    nrun = lambda i: len(L.get((j["policy"], j["scene"], i), []))
    over = [i for i in range(k, k + m) if nrun(i) >= MAX_RUNS]
    if over:
        pre = [
            i
            for i in over
            if (fourth_run_allowed(j, i, L) if nrun(i) < MAX_RUNS_PRE else last_run_before_first_action(j, i, L))
        ]
        rest = [i for i in over if i not in pre]
        if rest:
            set_alert(
                reason="episode ran the maximum number of times without a result",
                policy=j["policy"],
                scene=j["scene"],
                episodes=rest,
                runs=[nrun(i) for i in rest],
            )
            return False
        auto = [i for i in pre if nrun(i) >= MAX_RUNS_PRE]
        if auto:
            for i in auto:
                SKIP.add((j["policy"], j["scene"], i))
                rec = dict(
                    time=time.strftime("%F %T"),
                    policy=j["policy"],
                    scene=j["scene"],
                    episode=i,
                    runs=nrun(i),
                    rule="fourth_run_before_first_action",
                    reason=f"{nrun(i)} runs ended before the first action (render failure at tick 0, or crash / OOM with no frame)",
                    gpus=[x[0] for x in L.get((j["policy"], j["scene"], i), [])],
                )
                with open(OUT / "skipped.jsonl", "a") as f:
                    f.write(json.dumps(rec) + "\n")
                log("skip-auto", json.dumps(rec))
            if len(SKIP) > MAX_SKIP:
                set_alert(reason=f"more than {MAX_SKIP} episodes skipped", skipped=sorted(SKIP))
                return False
            if first_missing(j) is None:
                return True
            return launch(j, g)
        log("fourth_run", j["policy"], j["scene"], "episodes", pre, "runs", [nrun(i) for i in pre], "gpu", g)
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
        str(RUNNER),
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
        "handover",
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
    ] + [str(x) for x in spec.get("handover_args", [])]
    proc = subprocess.Popen(
        cmd,
        stdout=open(logf, "w"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
        cwd=str(HERE.parents[1] / "scenes"),
    )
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
    try:
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - 200000))
            return FATAL.search(f.read().decode("utf-8", "replace"))
    except OSError:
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
    note_rerun(
        dict(
            cause="cuda_oom",
            policy=j["policy"],
            scene=j["scene"],
            episodes=discarded,
            kept_before_oom=kept,
            run=None,
            gpu=gpu,
            error=match,
            oom_time=time.strftime("%F %T", time.localtime(t_oom)),
            log=str(logf),
            frames_written=fw,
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
pending = [j for j in jobs if len(done_indices(j["dest"]) & set(range(j["k0"], j["k0"] + j["n"]))) < j["n"]]


def tried_gpus(j, L):
    """Cards on which the missing episodes of job j ran before (runner.log start lines)."""
    have = done_indices(j["dest"])
    miss = [i for i in range(j["k0"], j["k0"] + j["n"]) if i not in have]
    return {x[0] for i in miss for x in L.get((j["policy"], j["scene"], i), [])}


def at_cap(j, L):
    """launch() starts no runner for job j: a missing episode at the run cap ends in an ALERT or a skip. (An episode whose
    three runs all ended before the first action gets its fourth run, on another card, so it does not count here.)"""
    have = done_indices(j["dest"])
    for i in range(j["k0"], j["k0"] + j["n"]):
        n = len(L.get((j["policy"], j["scene"], i), []))
        if i not in have and n >= MAX_RUNS and (n >= MAX_RUNS_PRE or not fourth_run_allowed(j, i, L)):
            return True
    return False


def choose_launch():
    """Next start as (job, card), or (None, None). The first pending job that has an eligible card on which its missing
    episodes have not run before; a relaunch waits for such a card while later jobs start. A job at the run cap is
    returned at once (launch() then writes the ALERT, or skips where the collection rule allows it)."""
    g = pick_gpu()
    if g is None:
        return None, None
    L = launches()
    for jx in pending:
        av = tried_gpus(jx, L)
        if g not in av or at_cap(jx, L):
            return jx, g
        g2 = pick_gpu(avoid=av)
        if g2 is not None:
            log("other_card", jx["policy"], jx["scene"], "k0", jx["k0"], "ran_on", sorted(av), "gpu", g2)
            return jx, g2
    return None, None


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
            note_rerun(
                dict(
                    cause="stall" if rc == "stalled" else "runner_crash",
                    policy=j["policy"],
                    scene=j["scene"],
                    episodes=lost,
                    run=None,
                    gpu=r["gpu"],
                    rc=rc,
                    log=str(r["log"]),
                    frames_written={str(i): frames_in(j["dest"] / f"episode_{i:04d}") for i in lost},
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
            log("INCOMPLETE", j["policy"], j["scene"], "k0", j["k0"], "missing from", first_missing(j))
    if alert.exists() and not running:
        break
    time.sleep(10)

for sv in [x for lst in services.values() for x in lst]:
    try:
        os.killpg(sv["proc"].pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
summary = {}
for j in jobs:
    have = (done_indices(j["dest"]) - skipped(j["dest"])) & set(range(j["k0"], j["k0"] + j["n"]))
    summary.setdefault(j["policy"], {}).setdefault(j["scene"], 0)
    summary[j["policy"]][j["scene"]] += len(have)
(OUT / "completion.json").write_text(
    json.dumps(
        dict(episodes_done=summary, skipped=sorted(SKIP), alert=alert.exists(), time=time.strftime("%F %T")), indent=1
    )
)
log("finished", json.dumps(summary), "alert", alert.exists())
