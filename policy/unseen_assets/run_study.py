"""Driver of the unseen-library-asset study: success on held-out library assets as a function of the number of training
assets per task type, and the matched control of random library entries.

Settings (task table from make_tasks.py: tasks of three types, split by sha256 of clusters of look-alike entries, index
similarity > 0.9):
 - task types close_door / close_drawer / push_region; training split and held-out split (about 20 assets per type);
 - admission: 3 teacher episodes per asset (seeds 10000-10002); an asset is admitted when >= 2 pass; push_region admits the
   first 80 training assets in sha256('K-admit:'+task) order (enough for the largest level), every held-out asset is tried;
 - levels N = 1, 5, 10, 20, 40 assets per type (the top level is capped by the admitted count, reported as is);
 - draws: 3 random asset orders per type, sha256('K-draw<d>:'+task); level N takes the first N assets (nested sets);
 - primary curve: a fixed budget of B=120 teacher demos per type, B/N per asset (data volume constant, only diversity grows);
 - secondary curve (draw 0): 10 demos per asset (data grows with N);
 - demos of an asset = its passed teacher episodes in seed order (seeds 10000...) that the dataset builder kept, so smaller
   budgets are subsets of larger ones;
 - one multi-task head per (curve, draw, N), the head recipe of the composed-scene study (two images, recurrent head, 24,000
   steps, final checkpoint), trained by train_head.py; control: the N=40 head of draw 0 at its initial weights;
 - evaluation: every admitted held-out asset, 3 initial states (seeds 900000-900002), per-type tick budget
   max(300, 1.5 x p95 of the passed admission episodes of that type), at most 600; no checkpoint or episode is selected on
   held-out data.
Matched control (--arm ctl, after every main stage; candidates and their tasks from control_entries.py in --ctl-tasks): every
admitted training asset is replaced by its match, the first usable candidate that passes the same admission (more candidates
are built when all fail); the main draw orders with matches in place of assets (assets without a match are skipped); primary
curve only (heads cp_d<d>_n<N>); same demos per asset, learner, held-out tasks and tick budgets. Outputs under <root>/ctl.
Summaries: render failures left out of the denominators (also reported counted as failures); primary contrasts top level minus
N=1 (main) and the method minus the control at the top level (ctl), paired over held-out assets (bootstrap interval, sign-flip
test), Holm over the two.
usage: run_study.py <stage> --gpus 2[,3...] [--arm main|ctl] [--isaac-per-gpu 6 | --isaac-layout g:n,...] [--service-gpus g,...];
stages: bake admit plan demos dataset train specs eval summary all (bake = CPU only, writes <tasks>/baked)"""

import argparse, hashlib, json, math, re, statistics, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from study_common import *

A = argparse.ArgumentParser()
A.add_argument("stage")
A.add_argument("--gpus", required=True)
A.add_argument("--isaac-per-gpu", type=int, default=6)
A.add_argument("--train-per-gpu", type=int, default=6)
A.add_argument("--root", default=str(ROOT / "unseen"))
A.add_argument("--tasks", default=str(ROOT / "tasks"))
A.add_argument("--steps", type=int, default=24000)
A.add_argument(
    "--isaac-layout", default="", help="Isaac workers per GPU, 'g:n,...' (default --isaac-per-gpu on every GPU)"
)
A.add_argument("--service-gpus", default="", help="GPUs that hold a policy service in eval (default all)")
A.add_argument("--arm", default="main", choices=["main", "ctl"])
A.add_argument("--ctl-tasks", default=str(ROOT / "unseen_control"))
A.add_argument("--build-workers", type=int, default=8)
a = A.parse_args()
GPUS = [int(x) for x in a.gpus.split(",")]
SGPUS = [int(x) for x in a.service_gpus.split(",")] if a.service_gpus else GPUS
ROOT = Path(a.root)
ROOT.mkdir(parents=True, exist_ok=True)
T = Path(a.tasks)
TJ = T / "tasks.json"
META = json.load(open(T / "task_meta.json"))
TYPES = ("close_door", "close_drawer", "push_region")
LEVELS = [1, 5, 10, 20, 40]
B = 120
DRAWS = 3
SEED0 = 10000
CAP = 200
CTL = a.arm == "ctl"
CT = Path(a.ctl_tasks)
CR = ROOT / "ctl"
if CTL:
    CR.mkdir(exist_ok=True)
WR = CR if CTL else ROOT  # working root of this arm


def ctl_meta():
    return json.load(open(CT / "task_meta.json"))


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def bake(tids):
    for t in tids:
        dst = T / "baked" / (t + ".usda")
        if not dst.exists():
            dst.parent.mkdir(exist_ok=True)
            p = subprocess.run(
                [PYA, RESCALE_USDA, META[t]["src"], str(META[t]["scale"]), str(dst)], capture_output=True, text=True
            )
            if p.returncode:
                log(ROOT, "bake failed", t, p.stderr[-200:])


def admission_set():
    train = {
        k: sorted(
            [t for t, m in META.items() if m["type"] == k and m["split"] == "train"], key=lambda t: h("K-admit:" + t)
        )
        for k in TYPES
    }
    train["push_region"] = train["push_region"][:80]
    held = {k: sorted(t for t, m in META.items() if m["type"] == k and m["split"] == "heldout") for k in TYPES}
    return train, held


def admitted(out, tids):
    res = {}
    for t in tids:
        r = [episode(Path(out) / f"episode_{t}_s{s}") for s in range(SEED0, SEED0 + 3)]
        res[t] = dict(
            passed=sum(bool(x and x["passed"]) for x in r),
            done=sum(x is not None for x in r),
            ticks=[x["ticks"] for x in r if x and x["passed"]],
        )
    return res


def ctl_match(adm_main, cadm):
    """match of every admitted training asset: its first usable candidate (order taken in control_entries.py) that passes admission"""
    slots = json.load(open(CT / "slots.json"))
    match = {}
    unmatched = {}
    for t, v in adm_main["train"].items():
        if v["passed"] < 2:
            continue
        m = None
        why = "no_usable_candidate"
        for c in slots.get(t, {}).get("candidates", []):
            if c["status"] != "usable":
                continue
            r = cadm.get(c["tid"])
            if r is None or r["done"] < 3:
                why = "candidate_not_admitted_yet"
                break
            if r["passed"] >= 2:
                m = c["tid"]
                break
            why = "all_usable_candidates_failed_admission"
        if m:
            match[t] = m
        else:
            unmatched[t] = why + ("_queue_exhausted" if slots.get(t, {}).get("exhausted") else "")
    return match, unmatched


def stage_bake():
    train, held = admission_set()
    allt = [t for k in TYPES for t in train[k] + held[k]]
    bake(allt)
    log(ROOT, "baked", sum((T / "baked" / (t + ".usda")).exists() for t in allt), "of", len(allt))


def stage_admit():
    if CTL:
        adm_main = json.load(open(ROOT / "admission.json"))
        CR.mkdir(parents=True, exist_ok=True)
        # every failed candidate build that does not count is built again while the machine is calm, before any control
        # candidate is admitted
        bw = min(
            a.build_workers, max(1, (os.cpu_count() or 8) // 8)
        )  # the builds themselves must leave the machine calm
        p = subprocess.run(
            [PYA, HERE / "control_entries.py", CT, "--retry-failed", "--workers", str(bw)],
            capture_output=True,
            text=True,
        )
        log(CR, "control_entries retry-failed", p.returncode, (p.stdout or p.stderr)[-600:])
        if p.returncode:
            raise SystemExit("control_entries.py --retry-failed failed: " + p.stderr[-300:])
        for rnd in range(4):
            slots = json.load(open(CT / "slots.json"))
            need = [
                c["tid"]
                for t, v in adm_main["train"].items()
                if v["passed"] >= 2
                for c in slots.get(t, {}).get("candidates", [])
                if c["status"] == "usable"
            ]
            jobs = [
                dict(task=x, seed=s, index=s - SEED0, out=str(CR / "admit_train" / f"episode_{x}_s{s}"))
                for x in need
                for s in range(SEED0, SEED0 + 3)
            ]
            run_isaac(
                CR,
                jobs,
                CT / "tasks.json",
                CR / "admit_train",
                "teacher",
                GPUS,
                a.isaac_per_gpu,
                budget=900,
                layout=a.isaac_layout,
            )
            cadm = admitted(CR / "admit_train", need)
            (CR / "admission.json").write_text(json.dumps(cadm, indent=0))
            match, un = ctl_match(adm_main, cadm)
            log(CR, "control admission round", rnd, "matched", len(match), "unmatched", len(un))
            more = [
                t for t, w in un.items() if w == "all_usable_candidates_failed_admission" or w == "no_usable_candidate"
            ]
            if not more:
                break
            p = subprocess.run(
                [
                    PYA,
                    HERE / "control_entries.py",
                    CT,
                    "--more",
                    CR / "admission.json",
                    "--retry-failed",
                    "--workers",
                    str(bw),
                ],
                capture_output=True,
                text=True,
            )
            log(CR, "control_entries more", p.returncode, (p.stdout or p.stderr)[-300:])
            if p.returncode:
                raise SystemExit("control_entries.py --more failed: " + p.stderr[-300:])
        (CR / "match.json").write_text(json.dumps(dict(match=match, unmatched=un), indent=0))
        return
    train, held = admission_set()
    allt = [t for k in TYPES for t in train[k] + held[k]]
    bake(allt)
    for name, sets in (("admit_train", train), ("admit_heldout", held)):
        jobs = [
            dict(task=t, seed=s, index=s - SEED0, out=str(ROOT / name / f"episode_{t}_s{s}"))
            for k in TYPES
            for t in sets[k]
            for s in range(SEED0, SEED0 + 3)
        ]
        run_isaac(ROOT, jobs, TJ, ROOT / name, "teacher", GPUS, a.isaac_per_gpu, budget=900, layout=a.isaac_layout)
    adm = {
        "train": admitted(ROOT / "admit_train", [t for k in TYPES for t in train[k]]),
        "heldout": admitted(ROOT / "admit_heldout", [t for k in TYPES for t in held[k]]),
    }
    (ROOT / "admission.json").write_text(json.dumps(adm, indent=0))
    for sp in adm:
        log(
            ROOT,
            "admitted",
            sp,
            {
                k: f"{sum(v['passed']>=2 for t,v in adm[sp].items() if META[t]['type']==k)}/{sum(META[t]['type']==k for t in adm[sp])}"
                for k in TYPES
            },
        )


def stage_plan():
    if CTL:
        plan = json.load(open(ROOT / "plan.json"))
        mt = json.load(open(CR / "match.json"))["match"]
        cp = dict(
            levels=LEVELS,
            budget_per_type=B,
            draws={},
            quota={},
            levels_by_type={},
            skipped={},
            heldout=plan["heldout"],
            budget_ticks=plan["budget_ticks"],
        )
        for k in TYPES:
            for d in range(DRAWS):
                cp["draws"].setdefault(str(d), {})[k] = [mt[t] for t in plan["draws"][str(d)][k] if t in mt]
                cp["skipped"].setdefault(str(d), {})[k] = [
                    t for t in plan["draws"][str(d)][k][: max(plan["levels_by_type"][k])] if t not in mt
                ]
            n = len(cp["draws"]["0"][k])
            levels = [x for x in LEVELS if x <= n]
            if n not in levels and n < LEVELS[-1]:
                levels.append(n)
            cp["levels_by_type"][k] = levels
            for d in range(DRAWS):
                for i, t in enumerate(cp["draws"][str(d)][k]):
                    need = max([B // x for x in levels if i < x] or [0])
                    cp["quota"][t] = max(cp["quota"].get(t, 0), need)
        cp["total_demos"] = sum(cp["quota"].values())
        (CR / "plan.json").write_text(json.dumps(cp, indent=0))
        log(
            CR,
            "control plan",
            dict(
                levels=cp["levels_by_type"],
                skipped={d: {k: len(v) for k, v in x.items()} for d, x in cp["skipped"].items()},
                total_demos=cp["total_demos"],
            ),
        )
        return
    adm = json.load(open(ROOT / "admission.json"))
    plan = dict(levels=LEVELS, budget_per_type=B, draws={}, quota={}, heldout={}, budget_ticks={})
    for k in TYPES:
        ok = [t for t, v in adm["train"].items() if META[t]["type"] == k and v["passed"] >= 2]
        levels = [n for n in LEVELS if n <= len(ok)]
        if len(ok) not in levels and len(ok) < LEVELS[-1]:
            levels.append(len(ok))
        plan.setdefault("levels_by_type", {})[k] = levels
        for d in range(DRAWS):
            plan["draws"].setdefault(str(d), {})[k] = sorted(ok, key=lambda t: h(f"K-draw{d}:" + t))
        plan["heldout"][k] = sorted(t for t, v in adm["heldout"].items() if META[t]["type"] == k and v["passed"] >= 2)
        ticks = [x for t, v in adm["train"].items() if META[t]["type"] == k for x in v["ticks"]]
        p95 = sorted(ticks)[int(0.95 * (len(ticks) - 1))] if ticks else 450
        plan["budget_ticks"][k] = int(min(600, max(300, 1.5 * p95)))
    for k in TYPES:
        for d in range(DRAWS):
            order = plan["draws"][str(d)][k]
            for i, t in enumerate(order):
                need = max([B // n for n in plan["levels_by_type"][k] if i < n] or [0])
                if d == 0 and i < max(plan["levels_by_type"][k]):
                    need = max(need, 10)
                plan["quota"][t] = max(plan["quota"].get(t, 0), need)
    plan["total_demos"] = sum(plan["quota"].values())
    (ROOT / "plan.json").write_text(json.dumps(plan, indent=0))
    log(
        ROOT,
        "plan",
        dict(
            levels=plan["levels_by_type"],
            heldout={k: len(v) for k, v in plan["heldout"].items()},
            total_demos=plan["total_demos"],
            budget_ticks=plan["budget_ticks"],
        ),
    )


def stage_demos():
    plan = json.load(open(WR / "plan.json"))
    # admission episodes (seeds 10000-10002) already count: link them under demos by running the top-up on the same directory
    teacher_topup(
        WR,
        CT / "tasks.json" if CTL else TJ,
        WR / "admit_train",
        {t: q for t, q in plan["quota"].items() if q > 0},
        SEED0,
        CAP,
        GPUS,
        a.isaac_per_gpu,
        layout=a.isaac_layout,
    )


def head_specs(filtered=True, per_head=None):
    """filtered: only the passed episodes the dataset builder kept; per_head: a dict that receives {head: {task: want/have}}"""
    plan = json.load(open(WR / "plan.json"))
    specs = {}
    short = {}
    keep = dataset_jobs(WR / "dataset") if filtered else None
    eps = {t: passed_episodes(WR / "admit_train", t, SEED0, CAP, keep) for t in plan["quota"]}

    def take(t, m):
        if len(eps[t]) < m:
            short[t] = dict(want=m, have=len(eps[t]))
            if per_head is not None:
                per_head.setdefault(name, {})[t] = dict(want=m, have=len(eps[t]))
        return eps[t][:m]

    for d in range(DRAWS):
        for n in LEVELS:
            name = f"{'cp' if CTL else 'p'}_d{d}_n{n}"
            specs[name] = []
            for k in TYPES:
                lv = [x for x in plan["levels_by_type"][k] if x <= n]
                nn = max(lv) if lv else 0
                for t in plan["draws"][str(d)][k][:nn]:
                    specs[name] += take(t, B // nn)
    if CTL:
        return specs, short
    for n in LEVELS:
        name = f"s_d0_n{n}"
        specs[name] = []
        for k in TYPES:
            lv = [x for x in plan["levels_by_type"][k] if x <= n]
            nn = max(lv) if lv else 0
            for t in plan["draws"]["0"][k][:nn]:
                specs[name] += take(t, 10)
    return specs, short


def stage_dataset():
    build_dataset(WR, [WR / "admit_train"], WR / "dataset")
    make_config(WR, WR / "configuration.json", a.steps)
    cache_features(WR, WR / "configuration.json", WR / "dataset", WR / "features", GPUS, 1)


def stage_train():
    specs, short = head_specs()
    (WR / "head_specs.json").write_text(
        json.dumps(dict(sizes={k: len(v) for k, v in specs.items()}, shortfall=short), indent=0)
    )
    train_heads(
        WR,
        specs,
        WR / "configuration.json",
        WR / "features",
        WR / "dataset",
        WR / "heads",
        GPUS,
        a.train_per_gpu,
        a.steps,
    )


def stage_specs():
    """read only: every head's training set with and without the dataset builder's filter (head_specs_filter_check.json)"""
    so, sn = {}, {}
    old, _ = head_specs(False, so)
    new, _ = head_specs(True, sn)
    d = specs_diff(old, new, so, sn)
    (WR / "head_specs_filter_check.json").write_text(json.dumps(dict(arm=a.arm, heads=d), indent=1))
    log(WR, "specs filter changed", {h: (v["old"], v["new"]) for h, v in d.items() if not v["same"]})


def set_aside_without_head(root):
    """evaluation episodes set aside because their column was evaluated before its head existed (none in a clean run): counts and reasons"""
    f = root / "eval_set_aside_without_head" / "set_aside.json"
    return json.load(open(f)) if f.exists() else None


def set_aside_unused(root):
    """evaluation episodes of an interrupted evaluation, set aside unused when the evaluation was run again in full (none in a clean run): counts"""
    f = root / "eval_set_aside_unused" / "set_aside.json"
    return json.load(open(f)) if f.exists() else None


def stage_eval():
    plan = json.load(open(ROOT / "plan.json"))
    specs, _ = head_specs()
    heads = [str(WR / "heads" / n) for n in specs] + ([] if CTL else [str(ROOT / "heads/p_d0_n40") + "#untrained"])
    jobs = []
    miss = [
        n for n in specs if not (WR / "heads" / n / "checkpoint_manifest.json").exists()
    ]  # never evaluate a column without its head
    if miss:
        log(WR, "eval refused: heads without a checkpoint", miss)
        raise SystemExit("heads without a checkpoint: %s" % miss)
    held = [t for k in TYPES for t in plan["heldout"][k]]
    for t in held:
        for s in range(900000, 900003):
            for hd in heads:
                jobs.append(
                    dict(
                        task=t,
                        seed=s,
                        index=s - 900000,
                        head=hd,
                        budget_ticks=plan["budget_ticks"][META[t]["type"]],
                        out=str(
                            WR
                            / "eval"
                            / f"episode_{t}_{Path(hd.split('#')[0]).name}{'_untrained' if '#' in hd else ''}_s{s}"
                        ),
                    )
                )
    random.Random(7).shuffle(jobs)  # mixes heads and tasks over workers
    sock, procs = services(WR, WR / "configuration.json", SGPUS, WR / "eval_services")
    try:
        run_isaac(
            WR, jobs, TJ, WR / "eval", "policy", GPUS, a.isaac_per_gpu, sockets=sock, budget=600, layout=a.isaac_layout
        )
    finally:
        stop(procs)


EVAL_DIR = re.compile(r"^episode_(?P<task>.+)_(?P<head>(?:cp|p|s)_d\d+_n\d+)(?P<untr>_untrained)?_s(?P<seed>9\d{5})$")


def eval_rows(root):
    rows = []
    for p in sorted((root / "eval").glob("episode_*")):
        e = json.loads((p / "episode.json").read_text()) if (p / "episode.json").exists() else None
        if e is None:
            continue
        # the head comes from the directory name the evaluation gave the job (episode_<task>_<head>[_untrained]_s<seed>): the
        # runner's episode.json carries no head (only the worker's crash records do; checked against the name)
        m = EVAL_DIR.match(p.name)
        if not m or m["task"] != e["scene"]:
            raise SystemExit(f'{p}: no head in the name, or another scene ({e.get("scene")})')
        name = m["head"] + ("#untrained" if m["untr"] else "")
        hd = str(e.get("head") or "")
        if hd and Path(hd.split("#")[0]).name + ("#untrained" if "#" in hd else "") != name:
            raise SystemExit(f"{p}: episode.json names head {hd}")
        rows.append(
            dict(
                head=name,
                task=e["scene"],
                type=META[e["scene"]]["type"],
                passed=e["result"]["status"] == "passed",
                render_failure=render_failed(e["result"]),
            )
        )
    return rows


def head_table(rows):
    out = {}
    for hd in sorted({r["head"] for r in rows}):
        rs = [r for r in rows if r["head"] == hd]
        ok = [r for r in rs if not r["render_failure"]]
        k = sum(r["passed"] for r in ok)
        out[hd] = dict(
            success=f"{k}/{len(ok)}",
            rate=round(k / len(ok), 4) if ok else None,
            wilson=wilson(k, len(ok)),
            asset_bootstrap=bootstrap_assets(ok),
            render_failures=len(rs) - len(ok),
            rate_render_failures_as_failures=round(k / len(rs), 4),
            by_type={
                t: f"{sum(r['passed'] for r in ok if r['type']==t)}/{sum(r['type']==t for r in ok)}" for t in TYPES
            },
        )
    return out


def curve(out, prefix, secondary=True):
    c = {}
    for n in LEVELS:
        ks = [
            out[f"{prefix}_d{d}_n{n}"]
            for d in range(DRAWS)
            if f"{prefix}_d{d}_n{n}" in out and out[f"{prefix}_d{d}_n{n}"]["rate"] is not None
        ]
        if ks:
            c[n] = dict(
                mean_rate=round(statistics.mean(x["rate"] for x in ks), 4),
                per_draw=[x["rate"] for x in ks],
                secondary=out.get(f"s_d0_n{n}", {}).get("rate") if secondary else None,
            )
    return c


def stage_summary():
    plan = json.load(open(ROOT / "plan.json"))
    rows = eval_rows(ROOT)
    out = head_table(rows)
    top = max(LEVELS)
    if CTL:
        crows = eval_rows(CR)
        cout = head_table(crows)
        cplan = json.load(open(CR / "plan.json"))
        both = rows + crows
        c2 = paired_contrast(both, [f"p_d{d}_n{top}" for d in range(DRAWS)], [f"cp_d{d}_n{top}" for d in range(DRAWS)])
        c1 = (
            json.load(open(ROOT / "summary.json")).get("primary", {}).get("top_minus_n1")
            if (ROOT / "summary.json").exists()
            else None
        )
        ps = [x["p_sign_flip"] for x in (c1, c2) if x and x.get("p_sign_flip") is not None]
        adj = holm(ps) if len(ps) == 2 else None
        by_level = {
            n: paired_contrast(
                both, [f"p_d{d}_n{n}" for d in range(DRAWS)], [f"cp_d{d}_n{n}" for d in range(DRAWS)], perms=2000
            )
            for n in LEVELS
        }
        (CR / "summary.json").write_text(
            json.dumps(
                dict(
                    curve_control=curve(cout, "cp", False),
                    curve_affordcraft=curve(out, "p"),
                    heads=cout,
                    primary=dict(
                        affordcraft_minus_control_top=c2,
                        top_minus_n1=c1,
                        holm_adjusted=(
                            dict(zip(["top_minus_n1", "affordcraft_minus_control_top"], adj)) if adj else None
                        ),
                    ),
                    secondary=dict(affordcraft_minus_control_by_level=by_level),
                    match=json.load(open(CR / "match.json"))["unmatched"],
                    skipped=cplan["skipped"],
                    levels_by_type=cplan["levels_by_type"],
                    set_aside_without_head=set_aside_without_head(CR),
                    set_aside_unused=set_aside_unused(CR),
                ),
                indent=1,
            )
        )
        log(CR, "summary", json.dumps(dict(control=curve(cout, "cp", False), primary=c2)))
        return
    specs, short = head_specs()
    # every held-out asset, the ones the teacher could not do (not admitted) counted as 3 failed episodes each
    adm = json.load(open(ROOT / "admission.json"))
    nonadm = {
        k: sum(1 for t, m in META.items() if m["type"] == k and m["split"] == "heldout" and t not in plan["heldout"][k])
        for k in TYPES
    }
    for hd, v in out.items():
        rs = [r for r in rows if r["head"] == hd and not r["render_failure"]]
        v["all_heldout_rate"] = (
            round(sum(r["passed"] for r in rs) / (len(rs) + 3 * sum(nonadm.values())), 4) if rs else None
        )
    admission = {
        sp: {
            k: f"{sum(v['passed']>=2 for t,v in adm[sp].items() if META[t]['type']==k)}/{sum(META[t]['type']==k for t in adm[sp])}"
            for k in TYPES
        }
        for sp in adm
    }
    c1 = paired_contrast(rows, [f"p_d{d}_n{top}" for d in range(DRAWS)], [f"p_d{d}_n1" for d in range(DRAWS)])
    (ROOT / "summary.json").write_text(
        json.dumps(
            dict(
                curve=curve(out, "p"),
                primary=dict(top_minus_n1=c1),
                heads=out,
                admission=admission,
                heldout_not_admitted=nonadm,
                demo_shortfall=short,
                levels_by_type=plan["levels_by_type"],
                heldout={k: len(v) for k, v in plan["heldout"].items()},
                set_aside_without_head=set_aside_without_head(ROOT),
                set_aside_unused=set_aside_unused(ROOT),
            ),
            indent=1,
        )
    )
    log(ROOT, "summary", json.dumps(dict(curve=curve(out, "p"), primary=c1)))


for st in ["admit", "plan", "demos", "dataset", "train", "eval", "summary"] if a.stage == "all" else [a.stage]:
    log(WR, "stage", st, "arm", a.arm, "start")
    globals()["stage_" + st]()
    log(WR, "stage", st, "done")
