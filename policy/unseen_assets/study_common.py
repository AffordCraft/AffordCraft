"""Shared stage helpers of the two policy-study drivers: Isaac job sharding over GPUs and workers, teacher top-up, dataset and
feature cache (policy/scenes/vla_head), head training (train_head.py), multi-head policy services and evaluation, and the
statistics (Wilson interval, paired contrast with asset bootstrap and sign-flip test, Holm adjustment, asset bootstrap).
Every process is recorded in <root>/processes.jsonl (pid, command, gpu, purpose)."""

import json, math, os, random, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from study_paths import (
    ROOT,
    REPO,
    RUNTIME_PYTHON as PYA,
    OPENVLA_OFT_PYTHON as PYV,
    RESCALE_USDA,
    SCENE_CONFIGURATION,
    SELECTOR_PYTHON,
    ISAAC_PYTHON,
)

F = REPO / "policy/scenes"  # head code of the composed-scene study (vla_head/)
FRAMEWORK_LABEL = os.environ.get(
    "FRAMEWORK_LABEL", "framework_v20"
)  # recorded as scene_framework, as policy/scenes/post_train.sh


def log(root, *msg):
    line = time.strftime("[%F %T] ") + " ".join(str(m) for m in msg)
    print(line, flush=True)
    with open(Path(root) / "driver.log", "a") as f:
        f.write(line + "\n")


def launch(root, cmd, logfile, purpose, gpu=None, env=None):
    Path(logfile).parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen(
        [str(c) for c in cmd],
        stdin=subprocess.DEVNULL,
        stdout=open(logfile, "w"),
        stderr=subprocess.STDOUT,
        env=env or dict(os.environ),
        start_new_session=True,
    )
    with open(Path(root) / "processes.jsonl", "a") as f:
        f.write(
            json.dumps(
                dict(
                    pid=p.pid,
                    gpu=gpu,
                    purpose=purpose,
                    cmd=[str(c) for c in cmd],
                    log=str(logfile),
                    started=time.strftime("%F %T"),
                )
            )
            + "\n"
        )
    return p


def episode(out):
    p = Path(out) / "episode.json"
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text())
    except ValueError:
        return None
    r = d.get("result", {})
    return dict(
        passed=r.get("status") == "passed",
        reason=r.get("failure_reason"),
        ticks=d.get("ticks"),
        teacher_status=d.get("teacher_status"),
        render_failure="activation_failed" in str(r.get("teacher_error") or ""),
    )


def worker_slots(layout, gpus, per_gpu):
    """GPU of every Isaac worker slot, interleaved over the GPUs: layout 'g:n,g:n,...' (e.g. 5090 cards that also hold a
    policy service get fewer workers), or per_gpu workers on every GPU in gpus"""
    counts = (
        [(int(g), int(n)) for g, n in (x.split(":") for x in layout.split(","))]
        if layout
        else [(g, per_gpu) for g in gpus]
    )
    slots = []
    k = 0
    while any(n > k for _, n in counts):
        slots += [g for g, n in counts if n > k]
        k += 1
    return slots


def socket_map(slots, sockets):
    """policy service of every worker slot: the one on the worker's own GPU, else the least loaded one"""
    load = {g: sum(s == g for s in slots) for g in sockets}
    out = []
    for g in slots:
        if g in sockets:
            out.append(sockets[g])
            continue
        s = min(load, key=lambda x: (load[x], x))
        load[s] += 1
        out.append(sockets[s])
    return out


def run_isaac(
    root, jobs, tasks, out, mode, gpus, per_gpu, sockets=None, budget=600, video="true", keep_frames="true", layout=""
):
    """jobs: list of {task,seed,index,out[,head][,budget_ticks]}; shards round-robin over the worker slots; blocks."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if episode(j["out"]) is None]
    if not todo:
        return
    slots = worker_slots(layout, gpus, per_gpu)
    n = min(len(slots), len(todo))
    procs = []
    tag = (
        time.strftime("%m%d%H%M%S") + f"p{os.getpid()}"
    )  # unique when several evaluation processes start in the same second
    smap = socket_map(slots[:n], sockets) if mode == "policy" else None
    for w in range(n):
        g = slots[w]
        shard = out / f"_jobs/{tag}_w{w:02d}.jsonl"
        shard.parent.mkdir(parents=True, exist_ok=True)
        shard.write_text("".join(json.dumps(j) + "\n" for j in todo[w::n]))
        cmd = [
            PYA,
            HERE / "worker.py",
            "--jobs",
            shard,
            "--tasks",
            tasks,
            "--gpu",
            g,
            "--mode",
            mode,
            "--output",
            out / f"_w/{tag}_w{w:02d}",
            "--budget-ticks",
            budget,
            "--video",
            video,
            "--keep-frames",
            keep_frames,
        ]
        if mode == "policy":
            cmd += ["--socket", smap[w], "--variant", out.name]
        procs.append(
            launch(root, cmd, out / f"_w/{tag}_w{w:02d}.worker.log", f"{mode} episodes {out.name} shard {w}", gpu=g)
        )
        time.sleep(20)  # staggered Kit start-ups
    for p in procs:
        p.wait()
    log(root, "isaac", mode, out.name, "jobs", len(todo), "done", sum(episode(j["out"]) is not None for j in todo))


def teacher_topup(root, tasks, out, want, seed0, cap, gpus, per_gpu, rounds=3, budget=900, layout=""):
    """want: {task: number of passed teacher episodes}; seeds seed0, seed0+1, ... per task until `want` passed or `cap` attempts."""
    for rnd in range(rounds):
        jobs = []
        for t, k in want.items():
            res = [(s, episode(Path(out) / f"episode_{t}_s{s}")) for s in range(seed0, seed0 + cap)]
            done = [x for x in res if x[1] is not None]
            passed = sum(r["passed"] for _, r in done)
            missing = k - passed
            # a seed below the highest one tried whose episode is missing (moved aside after an infrastructure timeout) runs
            # again even when enough passed
            top = max((s for s, _ in done), default=seed0 - 1)
            holes = [s for s, r in res if r is None and s < top]
            if missing <= 0 and not holes:
                continue
            m = (
                (missing + (missing + 1) // 2 if rnd else missing) if missing > 0 else 0
            )  # later rounds ask for a margin
            free = holes + [s for s, r in res if r is None and s > top][: max(0, m - len(holes))]
            jobs += [dict(task=t, seed=s, index=s - seed0, out=str(Path(out) / f"episode_{t}_s{s}")) for s in free]
        if not jobs:
            break
        log(root, "teacher round", rnd, "jobs", len(jobs))
        run_isaac(root, jobs, tasks, out, "teacher", gpus, per_gpu, budget=budget, layout=layout)


def dataset_jobs(dst):
    """episode_job paths a built dataset holds (the scene-study dataset builder drops passed episodes whose action changes by > 0.75 rad within a chunk)"""
    return {json.loads(l)["episode_job"] for l in open(Path(dst) / "episodes.jsonl")}


def passed_episodes(out, task, seed0, cap, keep=None):
    """passed teacher episode directories of a task, in seed order (nested subsets for every head); keep: only these (the
    episodes the dataset builder kept). The dataset holds only passed teacher episodes, so with keep the teacher records are not
    read."""
    eps = [str((Path(out) / f"episode_{task}_s{s}").resolve()) for s in range(seed0, seed0 + cap)]
    return [e for e in eps if (episode(e) or {}).get("passed")] if keep is None else [e for e in eps if e in keep]


def specs_diff(old, new, short_old=None, short_new=None):
    """per head: sizes and the episodes the dataset filter removes and adds (directory names)"""
    out = {}
    for h in old:
        o, n = old[h], new.get(h, [])
        out[h] = dict(
            old=len(o),
            new=len(n),
            same=o == n,
            removed=[Path(x).name for x in o if x not in n],
            added=[Path(x).name for x in n if x not in o],
        )
        if short_new is not None:
            out[h]["shortfall_new"] = short_new.get(h, {})
        if short_old is not None:
            out[h]["shortfall_old"] = short_old.get(h, {})
    return out


def build_dataset(root, runs, dst):
    if (Path(dst) / "manifest.json").exists():
        return
    p = subprocess.run(
        [
            PYA,
            F / "vla_head/build_dataset.py",
            "--runs",
            *[str(r) for r in runs],
            "--output",
            dst,
            "--max-per-scene",
            "100000",
            "--seed",
            "20",
            "--max-horizon-delta",
            "0.75",
            "--modes",
            "teacher",
        ],
        capture_output=True,
        text=True,
    )
    log(root, "dataset", p.returncode, p.stdout.strip().splitlines()[-1][:300] if p.stdout.strip() else p.stderr[-300:])


def make_config(root, dst, steps):
    if Path(dst).exists():
        return
    p = subprocess.run(
        [PYA, F / "vla_head/pipeline_steps.py", "config", SCENE_CONFIGURATION, dst, FRAMEWORK_LABEL, str(steps), "2"],
        capture_output=True,
        text=True,
    )
    log(root, "config", p.returncode, p.stdout.strip()[-200:])


def cache_features(root, config, dataset, dst, gpus, per_gpu=1):
    n = len(gpus) * per_gpu
    procs = [
        launch(
            root,
            [
                PYV,
                F / "vla_head/cache_features.py",
                "--config",
                config,
                "--dataset",
                dataset,
                "--output",
                dst,
                "--gpu",
                gpus[k % len(gpus)],
                "--shard",
                k,
                "--num-shards",
                n,
            ],
            Path(dst).parent / f"features_shard{k}.log",
            "OFT feature cache shard %d" % k,
            gpu=gpus[k % len(gpus)],
        )
        for k in range(n)
    ]
    for p in procs:
        p.wait()
    log(root, "features", [p.returncode for p in procs])


def train_heads(root, specs, config, features, dataset, heads_dir, gpus, per_gpu, steps):
    """specs: {name: [episode_job, ...]}; heads whose checkpoint_manifest.json exists are kept."""
    todo = [(n, e) for n, e in specs.items() if not (Path(heads_dir) / n / "checkpoint_manifest.json").exists()]
    running = []
    k = 0
    (Path(heads_dir) / "_episodes").mkdir(parents=True, exist_ok=True)
    while todo or running:
        running = [(p, n) for p, n in running if p.poll() is None]
        while todo and len(running) < len(gpus) * per_gpu:
            n, eps = todo.pop(0)
            ef = Path(heads_dir) / "_episodes" / f"{n}.json"
            ef.write_text(json.dumps(eps))
            g = gpus[k % len(gpus)]
            k += 1
            if (Path(heads_dir) / n).exists():
                (Path(heads_dir) / n).rename(Path(heads_dir) / f"{n}.incomplete_{int(time.time())}")
            running.append(
                (
                    launch(
                        root,
                        [
                            PYV,
                            HERE / "train_head.py",
                            "--config",
                            config,
                            "--features",
                            features,
                            "--dataset",
                            dataset,
                            "--episodes",
                            ef,
                            "--output",
                            Path(heads_dir) / n,
                            "--gpu",
                            g,
                            "--steps",
                            steps,
                        ],
                        Path(heads_dir) / f"{n}.log",
                        f"train head {n}",
                        gpu=g,
                    ),
                    n,
                )
            )
        time.sleep(20)
    log(
        root,
        "heads trained",
        sum((Path(heads_dir) / n / "checkpoint_manifest.json").exists() for n in specs),
        "of",
        len(specs),
    )


def services(root, config, gpus, outdir):
    sock = {}
    procs = []
    for g in gpus:
        s = f"/tmp/policy_{Path(root).name}_{g}.sock"
        if Path(s).exists():
            Path(s).unlink()
        d = Path(outdir) / f"service_gpu{g}"
        if (d / "ready.json").exists():
            (d / "ready.json").rename(d / "ready_prev.json")  # a rerun waits for this service, not the last one
        procs.append(
            launch(
                root,
                [PYV, HERE / "serve_multihead.py", "--config", config, "--gpu", g, "--output", d, "--socket", s],
                Path(outdir) / f"service_gpu{g}.log",
                f"multi-head policy service gpu {g}",
                gpu=g,
            )
        )
        sock[g] = s
        for _ in range(120):
            if (d / "ready.json").exists() or procs[-1].poll() is not None:
                break
            time.sleep(5)
        if not (d / "ready.json").exists():
            raise RuntimeError("service_not_ready gpu %d" % g)
    return sock, procs


def stop(procs):
    for p in procs:
        try:
            p.terminate()
        except Exception:
            pass
    for p in procs:
        try:
            p.wait(timeout=60)
        except Exception:
            p.kill()


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def render_failed(result):
    """camera never delivered an image (worker.py retried it twice in fresh processes): infrastructure, not a policy failure"""
    return "activation_failed" in json.dumps(result or {})


def _by_asset(rows, head, key):
    by = {}
    for r in rows:
        if r["head"] == head and not r.get("render_failure"):
            x = by.setdefault(r[key], [0, 0])
            x[0] += bool(r["passed"])
            x[1] += 1
    return by


def _pooled(bys, assets):
    vals = []
    for by in bys:
        k = sum(by[t][0] for t in assets if t in by)
        n = sum(by[t][1] for t in assets if t in by)
        if n:
            vals.append(k / n)
    return sum(vals) / len(vals) if vals else None


def paired_contrast(rows, heads_a, heads_b, key="task", reps=2000, perms=10000, seed=0):
    """paired comparison: estimate = mean over heads_a of the pooled success rate minus the same for heads_b (one head per
    draw; held-out objects: one head per source); 95% interval by resampling assets (held-out assets or held-out objects) with
    replacement, the same resample for both sides; two-sided sign-flip test on the per-asset differences of mean success.
    Rows marked render_failure are left out."""
    A = [_by_asset(rows, h, key) for h in heads_a]
    Bs = [_by_asset(rows, h, key) for h in heads_b]
    assets = sorted(set().union(*[set(x) for x in A + Bs]))

    def mean_rate(L, t):
        v = [by[t][0] / by[t][1] for by in L if t in by and by[t][1]]
        return sum(v) / len(v) if v else None

    D = [
        mean_rate(A, t) - mean_rate(Bs, t)
        for t in assets
        if mean_rate(A, t) is not None and mean_rate(Bs, t) is not None
    ]
    x, y = _pooled(A, assets), _pooled(Bs, assets)
    if x is None or y is None or not D:
        return dict(estimate=None, assets=len(D))
    rng = random.Random(seed)
    boot = []
    for _ in range(reps):
        pick = [rng.choice(assets) for _ in assets]
        u, v = _pooled(A, pick), _pooled(Bs, pick)
        if u is not None and v is not None:
            boot.append(u - v)
    boot.sort()
    obs = abs(sum(D) / len(D))
    hit = 0
    for _ in range(perms):
        hit += abs(sum(d if rng.random() < 0.5 else -d for d in D) / len(D)) >= obs - 1e-12
    return dict(
        estimate=round(x - y, 4),
        a=round(x, 4),
        b=round(y, 4),
        ci95=(round(boot[int(0.025 * len(boot))], 4), round(boot[int(0.975 * len(boot)) - 1], 4)),
        p_sign_flip=round((hit + 1) / (perms + 1), 5),
        assets=len(D),
    )


def holm(ps):
    """Holm-adjusted p-values, same order as ps"""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [None] * len(ps)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = round(run, 5)
    return adj


def bootstrap_assets(rows, key="task", reps=2000, seed=0):
    """95% interval of the success rate when held-out assets (not episodes) are resampled"""
    by = {}
    for r in rows:
        by.setdefault(r[key], []).append(r["passed"])
    tasks = sorted(by)
    rng = random.Random(seed)
    vals = []
    if not tasks:
        return (None, None)
    for _ in range(reps):
        pick = [rng.choice(tasks) for _ in tasks]
        k = sum(sum(by[t]) for t in pick)
        n = sum(len(by[t]) for t in pick)
        vals.append(k / n)
    vals.sort()
    return (round(vals[int(0.025 * reps)], 4), round(vals[int(0.975 * reps) - 1], 4))
