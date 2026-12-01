"""Driver of the held-out-object study: is a policy trained on the method's asset for a held-out object better on that
object than one trained on a random same-category library entry or on an external method's asset?

Settings (with select_objects.py and source_tables.py):
 - held-out objects, metric sizes, workcell scale f per object, random entries: <root>/gt.json;
 - sources per object: gt (upper bound), ours and ours_part (the method in the selection-study configuration, category-only /
   part-specified instruction; the object and its near-duplicates at index similarity > 0.9 removed), ours_t080 /
   ours_part_t080 (removal at > 0.8), rand1est / rand1estp (random same-mechanism entry outside the near-duplicates, sized by
   the method's own rule from the photo's size estimate in each run: main control), rand1 (category median size), rand1def
   (library units) (+ external methods when added); task kind = the object's (close door / drawer); identical sources share
   one head (same_as);
 - demos: 20 passed teacher episodes per source task (seeds 20000..., at most 40 attempts); a source without an operable part
   of the object's kind, or on which the teacher never succeeds in 40 attempts, gets no head and counts as failure on the object;
 - one head per source task, the head recipe of the composed-scene study, 8,000 steps, final checkpoint;
 - evaluation: every head on its object's own task, 10 initial states (seeds 910000-910009); control: the upper-bound head at
   its initial weights; budget 1.5 x p95 of the object's passed teacher episodes (300 to 600 ticks);
 - primary metric: success on the object over all objects, per source, both instructions reported (a source without a policy
   counts as failure; render failures are left out of the denominators and also reported counted as failures); primary
   contrasts ours - rand1est and ours_part - rand1estp, paired over objects (bootstrap interval, sign-flip test, Holm over the
   two); secondary: against rand1, gt and external methods, the split by hinge side (same / opposite, doors); sensitivity:
   without the four objects of the first set that were also used to tune the door teacher (45091, 46732, 49140, 41004), the
   stricter removal (_t080), render failures counted as failures.
External arms (--arm ext): the stages metrics tasks admit demos dataset train eval for the methods of ext/status.json in ext/
(own teacher, dataset, heads, eval; the task table repeats the object tasks), with the same rules as every other source. The
main arm never reads them. The first summary fixes which external arms enter the report (ext/deadline.json): the ones whose
evaluation had finished when the main results were done; an arm that finishes later is not added.
Builds: stage rebuild keeps the selection as gt_before_rebuild.json and runs select_objects.py again with --retry-overloaded
(all: every failed build that does not count, object candidates included, then the same selection rules; random: random entries
only) with at most one builder per 8 cores.
usage: run_study.py <stage> --gpus 2[,3] [--root DIR] [--arm main|ext] [--isaac-per-gpu 6 | --isaac-layout g:n,...] [--service-gpus g,...];
stages: rebuild render affordcraft controls metrics tasks admit demos dataset train specs eval summary"""

import argparse, json, statistics, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "unseen_assets")]
from study_common import *

A = argparse.ArgumentParser()
A.add_argument("stage")
A.add_argument("--gpus", required=True)
A.add_argument("--isaac-per-gpu", type=int, default=6)
A.add_argument("--train-per-gpu", type=int, default=6)
A.add_argument("--root", default=str(ROOT / "heldout/first"))
A.add_argument("--steps", type=int, default=8000)
A.add_argument("--demos", type=int, default=20)
A.add_argument("--isaac-layout", default="")
A.add_argument("--service-gpus", default="")
A.add_argument("--build-workers", type=int, default=8)
A.add_argument("--arm", default="main", choices=["main", "ext"])
A.add_argument("--retry-overloaded", default="all", choices=["random", "all"])
a = A.parse_args()
GPUS = [int(x) for x in a.gpus.split(",")]
SGPUS = [int(x) for x in a.service_gpus.split(",")] if a.service_gpus else GPUS
ROOT0 = Path(a.root)
EX = ROOT0 / "ext"
ROOT = EX if a.arm == "ext" else ROOT0
RUN = ROOT0 / "affordcraft_run"
RUNP = ROOT0 / "affordcraft_run_part"
RUN8 = ROOT0 / "affordcraft_run_t080"
RUNP8 = ROOT0 / "affordcraft_run_part_t080"
TD = ROOT / "tasks"
SEED0 = 20000
CAP = 40
AC = f"ours={RUN},ours_part={RUNP},ours_t080={RUN8},ours_part_t080={RUNP8}"
TEACHER_TUNING = {"45091", "46732", "49140", "41004"}  # objects of the first set also used to tune the door teacher
MPY = SELECTOR_PYTHON


def meta(root=None):
    return json.load(open((root or ROOT) / "tasks/task_meta.json"))


def ext_ready():
    f = EX / "status.json"
    return [m for m, v in json.load(open(f)).items() if v.get("complete")] if f.exists() else []


def ext_args(cmd):
    # external arms: task and metric tables of their own under ext/; the GT tasks are repeated for the evaluation
    if a.arm != "ext":
        return []
    src = ext_ready()
    x = [
        "--external",
        ",".join(f"{m}={EX/'gates'/m}" for m in src),
        "--out",
        EX / ("tasks" if cmd == "tasks" else "asset_metrics"),
    ]
    return x + (["--policy-sources", ",".join(["gt"] + src)] if cmd == "tasks" else [])


def stage_rebuild():
    if not (ROOT / "gt_before_rebuild.json").exists():
        (ROOT / "gt_before_rebuild.json").write_bytes(
            (ROOT / "gt.json").read_bytes()
        )  # the selection before the rebuild
    w = min(a.build_workers, max(1, (os.cpu_count() or 8) // 8))  # the builds themselves must leave the machine calm
    p = subprocess.run(
        [PYA, HERE / "select_objects.py", ROOT, "--workers", str(w), "--retry-overloaded", a.retry_overloaded],
        capture_output=True,
        text=True,
    )
    with open(ROOT / "rebuild_prepare.log", "a") as f:
        f.write(f'== {time.strftime("%F %T")} workers {w} rc {p.returncode}' + chr(10) + p.stdout + p.stderr)
    log(
        ROOT,
        "rebuild",
        a.retry_overloaded,
        "workers",
        w,
        p.returncode,
        p.stdout.strip().splitlines()[-1][:300] if p.stdout.strip() else p.stderr[-500:],
    )
    if p.returncode:
        raise SystemExit("select_objects rebuild failed")


def stage_render():
    if not (ROOT / "photos/inputs.json").exists():
        p = subprocess.run(
            [
                os.environ.get("HELDOUT_RENDER_PYTHON", PYA),
                HERE / "render_inputs.py",
                ROOT / "gt.json",
                ROOT / "photos",
                "--gpu",
                str(GPUS[0]),
            ],
            capture_output=True,
            text=True,
        )
        log(ROOT, "render", p.returncode, p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr[-400:])


def stage_affordcraft():
    # category-only instruction (as the 2,000 inputs of the main comparison) and the part-specified instruction
    # the four runs in parallel, one per GPU of --gpus (a method process peaks at about 21 GB on an RTX 5090)
    env = dict(os.environ, AFFORDCRAFT_BUILD_THREADS="8", OMP_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1")
    procs = []
    k = 0
    for run, inp in (
        (RUN, "inputs.json"),
        (RUNP, "inputs_part.json"),
        (RUN8, "inputs_t080.json"),
        (RUNP8, "inputs_part_t080.json"),
    ):
        if (run / "summary.json").exists() or not json.load(open(ROOT / "photos" / inp))["inputs"]:
            continue
        g = GPUS[k % len(GPUS)]
        k += 1
        procs.append(
            (
                run,
                launch(
                    ROOT,
                    [
                        MPY,
                        HERE / "run_method.py",
                        "--inputs",
                        ROOT / "photos" / inp,
                        "--output",
                        run,
                        "--gpu",
                        g,
                        "--geometry-cache",
                        ROOT / "geometry_cache",
                    ],
                    ROOT / f"{run.name}.log",
                    "method on the held-out renders (object and near-duplicates removed) " + inp,
                    gpu=g,
                    env=env,
                ),
            )
        )
        time.sleep(30)
    for run, p in procs:
        p.wait()
        log(
            ROOT,
            "affordcraft",
            run.name,
            "rc",
            p.returncode,
            (run / "summary.json").read_text()[:300] if (run / "summary.json").exists() else "no summary",
        )


def stage_controls():
    p = subprocess.run(
        [
            PYA,
            HERE / "control_entries.py",
            ROOT,
            "--runs",
            f"ours={RUN},ours_part={RUNP}",
            "--workers",
            str(min(a.build_workers, max(1, (os.cpu_count() or 8) // 8))),
        ],
        capture_output=True,
        text=True,
    )
    log(ROOT, "controls", p.returncode, p.stdout[-800:] or p.stderr[-500:])


def stage_metrics():
    p = subprocess.run(
        [PYA, HERE / "source_tables.py", "metrics", ROOT0, "--affordcraft", AC] + ext_args("metrics"),
        capture_output=True,
        text=True,
    )
    log(ROOT, "metrics", p.returncode, p.stdout[-1500:] or p.stderr[-500:])


def stage_tasks():
    p = subprocess.run(
        [PYA, HERE / "source_tables.py", "tasks", ROOT0, "--affordcraft", AC] + ext_args("tasks"),
        capture_output=True,
        text=True,
    )
    log(ROOT, "tasks", p.returncode, p.stdout[-800:] or p.stderr[-500:])


def task_ids(root=None):
    r = root or ROOT
    return [t for t, m in meta(r).items() if m["has_task"] and (r == ROOT0 or m["source"] != "gt")]


def stage_admit():
    jobs = [
        dict(task=t, seed=s, index=s - SEED0, out=str(ROOT / "teacher" / f"episode_{t}_s{s}"))
        for t in task_ids()
        for s in range(SEED0, SEED0 + 3)
    ]
    run_isaac(
        ROOT,
        jobs,
        TD / "tasks.json",
        ROOT / "teacher",
        "teacher",
        GPUS,
        a.isaac_per_gpu,
        budget=900,
        layout=a.isaac_layout,
    )


def stage_demos():
    # every source with a task is topped up to `demos` passed episodes, at most CAP attempts; no head when none passes
    teacher_topup(
        ROOT,
        TD / "tasks.json",
        ROOT / "teacher",
        {t: a.demos for t in task_ids()},
        SEED0,
        CAP,
        GPUS,
        a.isaac_per_gpu,
        layout=a.isaac_layout,
    )


def specs(root=None, filtered=True):
    # once the dataset is built, only the passed episodes the dataset builder kept
    r = root or ROOT
    out = {}
    keep = dataset_jobs(r / "dataset") if filtered and (r / "dataset" / "episodes.jsonl").exists() else None
    for t in task_ids(r):
        eps = passed_episodes(r / "teacher", t, SEED0, CAP, keep)[: a.demos]
        if eps:
            out[t] = eps
    return out


def stage_specs():
    """read only: every head's training set with and without the dataset builder's filter (head_specs_filter_check.json)"""
    if not (ROOT / "dataset" / "episodes.jsonl").exists():
        log(ROOT, "specs filter", "no dataset here")
        return
    d = specs_diff(specs(filtered=False), specs())
    (ROOT / "head_specs_filter_check.json").write_text(json.dumps(dict(arm=a.arm, heads=d), indent=1))
    log(ROOT, "specs filter changed", {h: (v["old"], v["new"]) for h, v in d.items() if not v["same"]})


def stage_dataset():
    if not specs():
        log(ROOT, "dataset", "no source with demonstrations")
        return
    build_dataset(ROOT, [ROOT / "teacher"], ROOT / "dataset")
    make_config(ROOT, ROOT / "configuration.json", a.steps)
    cache_features(ROOT, ROOT / "configuration.json", ROOT / "dataset", ROOT / "features", GPUS, 1)


def stage_train():
    sp = specs()
    (ROOT / "head_specs.json").write_text(json.dumps({k: len(v) for k, v in sp.items()}, indent=0))
    if sp:
        train_heads(
            ROOT,
            sp,
            ROOT / "configuration.json",
            ROOT / "features",
            ROOT / "dataset",
            ROOT / "heads",
            GPUS,
            a.train_per_gpu,
            a.steps,
        )


def stage_eval():
    m = meta()
    sp = specs()
    jobs = []
    if not sp:
        log(ROOT, "eval", "no head")
        return
    miss = [
        t for t in sp if not (ROOT / "heads" / t / "checkpoint_manifest.json").exists()
    ]  # never evaluate a column without its head
    if miss:
        log(ROOT, "eval refused: heads without a checkpoint", miss)
        raise SystemExit("heads without a checkpoint: %s" % miss)
    for t in sp:
        gt = f"L{m[t]['gt']}_gt"
        ticks = [
            x["ticks"]
            for s in range(SEED0, SEED0 + CAP)
            for x in [episode(ROOT0 / "teacher" / f"episode_{gt}_s{s}")]
            if x and x["passed"]
        ]
        budget = int(min(600, max(300, 1.5 * sorted(ticks)[int(0.95 * (len(ticks) - 1))]))) if ticks else 600
        heads = [str(ROOT / "heads" / t)] + ([str(ROOT / "heads" / t) + "#untrained"] if m[t]["source"] == "gt" else [])
        for hd in heads:
            for s in range(910000, 910010):
                jobs.append(
                    dict(
                        task=gt,
                        seed=s,
                        index=s - 910000,
                        head=hd,
                        budget_ticks=budget,
                        out=str(ROOT / "eval" / f"episode_{t}{'_untrained' if '#' in hd else ''}_on_gt_s{s}"),
                    )
                )
    random.Random(7).shuffle(jobs)
    sock, procs = services(ROOT, ROOT / "configuration.json", SGPUS, ROOT / "eval_services")
    try:
        run_isaac(
            ROOT,
            jobs,
            TD / "tasks.json",
            ROOT / "eval",
            "policy",
            GPUS,
            a.isaac_per_gpu,
            sockets=sock,
            budget=600,
            layout=a.isaac_layout,
        )
    finally:
        stop(procs)


def stage_summary():
    hinge = {}
    for f in (ROOT0 / "asset_metrics/per_source.jsonl", EX / "asset_metrics/per_source.jsonl"):
        if f.exists():
            for l in open(f):
                r = json.loads(l)
                hinge[(r["gt"], r["source"])] = r.get("hinge_side_match")

    def collect(root, m, sp):
        rows = []
        for t, mm in m.items():
            src = mm["source"]
            heads = [(t, False)] + ([(t, True)] if src == "gt" else [])
            for hd0, untr in heads:
                hd = hd0
                while m[hd].get("same_as"):
                    hd = m[hd]["same_as"]  # identical source: the results of the head it points to
                res = [
                    episode(root / "eval" / f"episode_{hd}{'_untrained' if untr else ''}_on_gt_s{s}")
                    for s in range(910000, 910010)
                ]
                if hd not in sp:
                    rf = sum(
                        bool((episode(root / "teacher" / f"episode_{hd}_s{s}") or {}).get("render_failure"))
                        for s in range(SEED0, SEED0 + CAP)
                    )
                    why = (
                        "no_asset"
                        if str(m[hd].get("note") or "").startswith(("not_run", "no_physical_pass", "build_failed"))
                        else "no_task" if not m[hd]["has_task"] else "render_failure" if rf else "no_teacher_demos"
                    )
                    res = [dict(passed=False, reason="no_policy:" + why, render_failure=why == "render_failure")] * 10
                for r in res:
                    if r is not None:
                        rows.append(
                            dict(
                                gt=mm["gt"],
                                source=src + ("#untrained" if untr else ""),
                                head=src + ("#untrained" if untr else ""),
                                task=hd0,
                                passed=bool(r["passed"]),
                                reason=r.get("reason"),
                                render_failure=bool(r.get("render_failure")),
                                hinge_same=hinge.get((mm["gt"], src)),
                            )
                        )
        return rows

    rows = collect(ROOT0, meta(ROOT0), specs(ROOT0))
    # external arms: only the ones finished at the first summary (the main results)
    finished = {}
    r2 = []
    if (EX / "tasks/task_meta.json").exists():
        m2 = {t: v for t, v in meta(EX).items() if v["source"] != "gt"}
        sp2 = specs(EX)
        r2 = collect(EX, m2, sp2)
        for src in sorted({v["source"] for v in m2.values()}):
            finished[src] = all(
                episode(EX / "eval" / f"episode_{t}_on_gt_s{s}") is not None
                for t, v in m2.items()
                if v["source"] == src and t in sp2
                for s in range(910000, 910010)
            )
    # the arm set is fixed once the main evaluation is complete; before that a summary is provisional and fixes nothing
    m0 = meta(ROOT0)
    main_done = all(
        episode(ROOT0 / "eval" / f"episode_{t}{u}_on_gt_s{s}") is not None
        for t in specs(ROOT0)
        for u in ([""] if m0[t]["source"] != "gt" else ["", "_untrained"])
        for s in range(910000, 910010)
    )
    dl = EX / "deadline.json"
    if dl.exists():
        arms = json.load(open(dl))["arms"]
    else:
        arms = [k for k, v in finished.items() if v]
        if main_done:
            EX.mkdir(exist_ok=True)
            dl.write_text(json.dumps(dict(arms=arms, finished=finished, fixed_at=time.strftime("%F %T %z"))))
    rows += [r for r in r2 if r["source"] in arms]

    def agg(rs, count_render=False):
        out = {}
        for src in sorted({r["source"] for r in rs}):
            q = [r for r in rs if r["source"] == src]
            ok = q if count_render else [r for r in q if not r["render_failure"]]
            k = sum(r["passed"] for r in ok)
            out[src] = dict(
                success=f"{k}/{len(ok)}",
                rate=round(k / len(ok), 4) if ok else None,
                wilson=wilson(k, len(ok)),
                gt_bootstrap=bootstrap_assets(ok, key="gt"),
                render_failures=sum(r["render_failure"] for r in q),
                no_policy={
                    x: sum(r.get("reason") == x for r in q) // 10
                    for x in (
                        "no_policy:no_asset",
                        "no_policy:no_task",
                        "no_policy:no_teacher_demos",
                        "no_policy:render_failure",
                    )
                },
            )
        return out

    def contrasts(rs, pairs, perms=10000, adjust=True):
        c = {f"{x}-{y}": paired_contrast(rs, [x], [y], key="gt", perms=perms) for x, y in pairs}
        ps = [v.get("p_sign_flip") for v in c.values()]
        if adjust and None not in ps:
            for k, p in zip(c, holm(ps)):
                c[k]["p_holm"] = p
        return c

    PRIMARY = [("ours", "rand1est"), ("ours_part", "rand1estp")]
    SECOND = [(x, y) for x in ("ours", "ours_part") for y in ("rand1", "gt", "pact", "physx_anything")] + [
        ("gt", "rand1est"),
        ("gt", "rand1estp"),
    ]
    srcs = {r["source"] for r in rows}
    SECOND = [(x, y) for x, y in SECOND if x in srcs and y in srcs]
    SECOND_SET = bool(json.load(open(ROOT0 / "gt.json")).get("second_set"))  # second set of objects: no external arms
    notuning = [r for r in rows if r["gt"] not in TEACHER_TUNING]
    asfail = [dict(r, render_failure=False) for r in rows]
    t080 = [(x + "_t080", y) for x, y in PRIMARY if x + "_t080" in srcs]
    out = dict(
        provisional=not dl.exists(),
        external_arms={
            x: (
                "not run on the second set (by design)"
                if SECOND_SET
                else (
                    "in this report"
                    if x in arms
                    else "not finished when the main results were done: external methods not run in this study (fixed rule)"
                )
            )
            for x in ("pact", "physx_anything")
        },
        by_source=agg(rows),
        primary=dict(
            metric="success on the GT over all GTs, per source (render failures left out)",
            contrasts=contrasts(rows, PRIMARY),
        ),
        secondary=dict(
            contrasts=contrasts(rows, SECOND, perms=2000, adjust=False),
            hinge_same_side=agg([r for r in rows if r["hinge_same"] is True]),
            hinge_opposite_side=agg([r for r in rows if r["hinge_same"] is False]),
        ),
        sensitivity=dict(
            excluding_teacher_tuning_gts=dict(by_source=agg(notuning), contrasts=contrasts(notuning, PRIMARY)),
            render_failures_as_failures=dict(by_source=agg(rows, True), contrasts=contrasts(asfail, PRIMARY)),
            stricter_removal_t080=contrasts(rows, t080, adjust=False),
        ),
    )
    (ROOT0 / "summary.json").write_text(json.dumps(out, indent=1))
    per = {}
    for r in rows:
        per.setdefault(r["gt"], {}).setdefault(r["source"], [0, 0, 0])
        x = per[r["gt"]][r["source"]]
        x[0] += r["passed"]
        x[1] += 1
        x[2] += r["render_failure"]
    (ROOT0 / "summary_per_gt.json").write_text(json.dumps(per, indent=0))
    log(
        ROOT0,
        "summary",
        json.dumps(
            dict(by_source={k: v["rate"] for k, v in out["by_source"].items()}, primary=out["primary"]["contrasts"])
        ),
    )


for st in (
    [
        "rebuild",
        "render",
        "affordcraft",
        "controls",
        "metrics",
        "tasks",
        "admit",
        "demos",
        "dataset",
        "train",
        "eval",
        "summary",
    ]
    if a.stage == "all"
    else [a.stage]
):
    log(ROOT, "stage", st, "start")
    globals()["stage_" + st]()
    log(ROOT, "stage", st, "done")
