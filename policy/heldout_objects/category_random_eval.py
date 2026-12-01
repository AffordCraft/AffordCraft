"""Evaluation of the category-random control: one evaluation stage for every new episode: the randcat heads of both sets
(<category_random>/first, <category_random>/second) and the ours and rand1est heads of the first set evaluated again, so that
both sides of each comparison on the first set run in one evaluation. Re-evaluated: the head every ours / rand1est source of the
first set resolves to through same_as, and the head a randcat source of the first set is same_as, if any. Jobs as run_study.py
eval: the object's own task L<gt>_gt, seeds 910000-910009, budget 1.5 x p95 of the object's passed teacher episodes (300-600
ticks), every job shuffled together (random.Random(7)); output <category_random>/eval/episode_<task>_on_gt_s<seed>. A head
without checkpoint_manifest.json is refused; a first-set head whose training list differs in length from head_specs.json too.
Tasks: the object tasks of both sets (tasks.json) in <category_random>/eval_tasks.json; <category_random>/tasks/task_meta.json
lists the evaluated heads. Services: serve_multihead.py on --service-gpus with the second set's configuration.json (the same as
the first set's and the category-random roots' but for created_time: checked); Isaac workers by --isaac-layout through
study_common.run_isaac.
usage: category_random_eval.py jobs|run [--service-gpus 0,1,2] [--isaac-layout 3:3,4:3,5:3,6:3,7:3] [--first DIR --second DIR
       --category-random DIR] [--check-budgets JOBDIR,JOBDIR]"""

import argparse, json, os, random, re, shutil, signal, subprocess, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "unseen_assets")]
from study_common import episode, passed_episodes, dataset_jobs, services, run_isaac, stop, log, ROOT

SEED0 = 20000
CAP = 40
DEMOS = 20
SEEDS = range(910000, 910010)
A = argparse.ArgumentParser()
A.add_argument("cmd", choices=["jobs", "run"])
A.add_argument("--service-gpus", default="0,1,2")
A.add_argument("--isaac-layout", default="3:3,4:3,5:3,6:3,7:3")
A.add_argument("--first", default=str(ROOT / "heldout/first"))
A.add_argument("--second", default=str(ROOT / "heldout/second"))
A.add_argument("--category-random", default=str(ROOT / "heldout/category_random"))
A.add_argument("--check-budgets", default="")
a = A.parse_args()
FIRST, SECOND, CR = Path(a.first), Path(a.second), Path(a.category_random)
EVAL = CR / "eval"
ROOTS = {"first": (CR / "first", FIRST), "second": (CR / "second", SECOND)}


def meta(root):
    return json.load(open(root / "tasks/task_meta.json"))


def specs(root):  # run_study.py specs(): the passed teacher episodes the dataset builder kept, at most DEMOS
    keep = dataset_jobs(root / "dataset") if (root / "dataset" / "episodes.jsonl").exists() else None
    out = {}
    for t, m in meta(root).items():
        if m["has_task"] and m["source"] != "gt":
            eps = passed_episodes(root / "teacher", t, SEED0, CAP, keep)[:DEMOS]
            if eps:
                out[t] = eps
    return out


def resolve(m, t):
    seen = set()
    while m[t].get("same_as"):
        if t in seen:
            raise SystemExit(f"same_as cycle at {t}")
        seen.add(t)
        t = m[t]["same_as"]
    return t


def budget(teacher, gt):  # run_study.py stage_eval
    ticks = [
        x["ticks"]
        for s in range(SEED0, SEED0 + CAP)
        for x in [episode(teacher / f"episode_{gt}_s{s}")]
        if x and x["passed"]
    ]
    return int(min(600, max(300, 1.5 * sorted(ticks)[int(0.95 * (len(ticks) - 1))]))) if ticks else 600


def heads():
    out = []
    refused = []
    for v, (r, _) in ROOTS.items():
        m = meta(r)
        for t in specs(r):
            out.append(dict(task=t, head=r / "heads" / t, gt=m[t]["gt"], set=v, part="randcat", source="randcat"))
    m1 = meta(FIRST)
    hs = json.load(open(FIRST / "head_specs.json"))
    want = {}
    for t, v in m1.items():
        if v["source"] in ("ours", "rand1est"):
            rt = resolve(m1, t)
            if rt in hs:
                want.setdefault(rt, set()).add(v["source"])
    for t, v in meta(CR / "first").items():
        if v.get("same_as"):
            rt = resolve(m1, v["same_as"])
            if rt in hs:
                want.setdefault(rt, set()).add("randcat")
    for t in sorted(want):
        hd = FIRST / "heads" / t
        ep = hd.parent / "_episodes" / f"{t}.json"
        if not ep.exists() or len(json.load(open(ep))) != hs[t]:
            refused.append((t, "training list differs from head_specs.json"))
        out.append(
            dict(
                task=t,
                head=hd,
                gt=m1[t]["gt"],
                set="first",
                part="reeval",
                source=m1[t]["source"],
                for_sources=sorted(want[t]),
            )
        )
    miss = [h["task"] for h in out if not (h["head"] / "checkpoint_manifest.json").exists()]
    if miss:
        refused.append(("heads without a checkpoint", miss))
    if refused:
        raise SystemExit(f"evaluation refused: {refused}")
    return out


def build_jobs():
    H = heads()
    T = dict(scenes={}, articulated={}, rigid={})
    em = {}
    jobs = []
    bud = {}
    for v, (
        r,
        orig,
    ) in ROOTS.items():  # every object of both sets (the budgets of the objects without a new head are only checked)
        tj = json.load(open(orig / "tasks/tasks.json"))
        for g in sorted({m["gt"] for m in meta(orig).values() if m["source"] == "gt"}):
            gt = f"L{g}_gt"
            T["scenes"][gt] = tj["scenes"][gt]
            T["articulated"][gt] = tj["articulated"][gt]
            bud[(v, g)] = budget(orig / "teacher", gt)
    for h in H:
        m = meta(ROOTS[h["set"]][0] if h["part"] == "randcat" else FIRST)[h["task"]]
        em[h["task"]] = dict(m, eval_part=h["part"], eval_set=h["set"], eval_for_sources=h.get("for_sources"))
        for s in SEEDS:
            jobs.append(
                dict(
                    task=f"L{h['gt']}_gt",
                    seed=s,
                    index=s - 910000,
                    head=str(h["head"]),
                    budget_ticks=bud[(h["set"], h["gt"])],
                    out=str(EVAL / f"episode_{h['task']}_on_gt_s{s}"),
                )
            )
    if len({j["out"] for j in jobs}) != len(jobs):
        raise SystemExit("two jobs write the same episode")
    random.Random(7).shuffle(jobs)
    (CR / "tasks").mkdir(parents=True, exist_ok=True)
    (CR / "eval_tasks.json").write_text(json.dumps(T, indent=0))
    (CR / "tasks/task_meta.json").write_text(json.dumps(em, indent=1))
    (CR / "eval_jobs.json").write_text(
        json.dumps(
            dict(
                heads=[dict(h, head=str(h["head"])) for h in H],
                budgets={f"{v}:{g}": b for (v, g), b in bud.items()},
                jobs=jobs,
            ),
            indent=0,
        )
    )
    if a.check_budgets:  # check: the budgets of each set's own evaluation (their _jobs files)
        orig = {}
        for d in a.check_budgets.split(","):
            for f in Path(d).glob("*.jsonl"):
                for l in open(f):
                    j = json.loads(l)
                    orig.setdefault(j["task"], set()).add(j["budget_ticks"])
        bad = {
            f"{v}:{g}": (b, sorted(orig.get(f"L{g}_gt", [])))
            for (v, g), b in bud.items()
            if orig.get(f"L{g}_gt") != {b}
        }
        print(json.dumps(dict(budgets_checked=len(bud), budgets_differing=bad)))
    print(
        json.dumps(
            dict(
                heads=len(H),
                by_part={p: sum(h["part"] == p for h in H) for p in ("randcat", "reeval")},
                jobs=len(jobs),
                gts_evaluated=len({h["gt"] for h in H}),
                budgets=len(bud),
            )
        )
    )
    return jobs


def run():
    jobs = build_jobs()
    todo = [j for j in jobs if episode(j["out"]) is None]
    if not todo:
        log(CR, "category-random eval: nothing to run")
        return
    cfgs = {}
    for p in [
        FIRST / "configuration.json",
        SECOND / "configuration.json",
        CR / "first/configuration.json",
        CR / "second/configuration.json",
    ]:
        if p.exists():
            c = json.load(open(p))
            c.pop("created_time", None)
            cfgs[str(p)] = json.dumps(c, sort_keys=True)
    if len(set(cfgs.values())) != 1:
        raise SystemExit(f"the configurations differ beyond created_time: {list(cfgs)}")
    sock, procs = services(
        CR, SECOND / "configuration.json", [int(x) for x in a.service_gpus.split(",")], CR / "eval_services"
    )
    try:
        log(CR, "category-random eval: jobs", len(todo), "of", len(jobs), "layout " + a.isaac_layout)
        gpus = sorted({int(x.split(":")[0]) for x in a.isaac_layout.split(",")})
        run_isaac(
            CR, jobs, CR / "eval_tasks.json", EVAL, "policy", gpus, 1, sockets=sock, budget=600, layout=a.isaac_layout
        )
    finally:
        stop(procs)


if __name__ == "__main__":
    {"jobs": build_jobs, "run": run}[a.cmd]()
