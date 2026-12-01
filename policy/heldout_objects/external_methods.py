"""External methods on the held-out photos of the first set, bookkeeping (CPU).
  setup      <set_dir>/ext/run: a run root for the lane drivers of evaluation/timing (run_physx_anything_lane.sh,
             run_pact_lane.sh with TIMING_ROOT = this run root; run_external_generation.sh calls them): inputs/ (sample.json,
             input_manifest.jsonl, plan.json), physx-anything/ (the timing run's code copy, unchanged; lane manifests;
             configuration.json), pact/ (the timing run's code copy, unchanged; configuration.json with this run's sample,
             manifest, lanes and run name), kitexp/ (the timing run's physics-only Kit experience, make_timing_run.py kit).
             The run root and input set of PhysX-Anything reach its code as PHYSX_ANYTHING_RUN and PHYSX_ANYTHING_INPUT_SET,
             PAct's run name as lane_runner.py --run-id (configuration.json run_id). requested_category = the object's catalog
             category, what PAct's mask adapter prompts with (PhysX-Anything reads only the photo). Generation settings are the
             timing run's, unchanged. --timing-run (or POLICY_TIMING_RUN) names the timing run root (make_timing_run.py
             configure physx-anything / pact and kit written).
  grounding  ext/grounding_heldout.json: size_m and size_confidence of the method for each photo (ours, category-only
             instruction, the estimate rand1est is built with), the table external_gate.py gives the gate
  lists      ext/lists/<method>.txt: native manifests of the finished cases
  status     ext/status.json: per method complete (every input has a verdict: gate result, or no asset emitted), passes,
             pending; --final (after the generation drivers and the last gate round): an input still without a verdict counts
             as no asset (listed under no_verdict), so the method is complete
  requeue    moves cases whose gate ended infrastructure_blocked (no verdict) to interrupted/; exit 1 when there is none
usage: external_methods.py setup|grounding|lists|status|requeue <set_dir> [--lanes 4] [--final] [--timing-run DIR]"""

import argparse, hashlib, json, os, re, shutil, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
A = argparse.ArgumentParser()
A.add_argument("cmd")
A.add_argument("set_dir")
A.add_argument("--lanes", type=int, default=4)
A.add_argument("--final", action="store_true")
A.add_argument("--timing-run", default=os.environ.get("POLICY_TIMING_RUN", ""))
a = A.parse_args()
I = Path(a.timing_run)  # run root of the timing run (physx-anything/, pact/, kitexp/)
S = Path(a.set_dir).resolve()
X = S / "ext"
RUN = X / "run"
M = {
    "physx_anything": dict(dir="physx-anything", id="physx-anything-v0.1", up="z"),
    "pact": dict(dir="pact", id="pact-v0.1", up="y"),
}
NOTE = "renders of held-out PartNet-Mobility objects (held-out-object photos)"  # input set of this run
RUN_NAME = "heldout-objects"  # PAct's run name (configuration.json run_id, lane_runner.py --run-id)
IGN = shutil.ignore_patterns("__pycache__", "*.pyc", "*.old-*")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def lock(p):
    return dict(path=str(p), sha256=sha(p), bytes=Path(p).stat().st_size)


def rows():
    return json.load(open(S / "photos/inputs.json"))["inputs"]


def setup():
    if RUN.exists():
        sys.exit(f"{RUN} exists")
    gts = {"L_" + g["cid"]: g for g in json.load(open(S / "gt.json"))["gts"]}
    rs = rows()
    n = a.lanes
    (RUN / "inputs").mkdir(parents=True)
    (RUN / "inputs/sample.json").write_text(
        json.dumps(
            dict(
                inputs=[dict(input_id=r["input_id"], image=r["image"], instruction=r["instruction"]) for r in rs],
                note=NOTE,
            ),
            indent=1,
        )
    )
    man = [
        dict(
            source_id=r["input_id"],
            dataset=r["dataset"],
            requested_category=gts[r["input_id"]]["category"],
            image=r["image"],
        )
        for r in rs
    ]
    (RUN / "inputs/input_manifest.jsonl").write_text("".join(json.dumps(x) + "\n" for x in man))
    (RUN / "inputs/plan.json").write_text(
        json.dumps(dict(n_lanes=n, input_set=NOTE, externals={v["id"]: v["dir"] for v in M.values()}), indent=1)
    )
    shutil.copytree(I / "kitexp", RUN / "kitexp", ignore=IGN)
    part = {k: [x for i, x in enumerate(man) if i % n == k] for k in range(n)}
    # PhysX-Anything: the timing run's code copy and configuration, this run's inputs and lanes
    m = RUN / "physx-anything"
    shutil.copytree(I / "physx-anything/code", m / "code", ignore=IGN)
    for k, v in part.items():
        (m / f"lane-{k}").mkdir()
        (m / f"lane-{k}/input_manifest.jsonl").write_text("".join(json.dumps(x) + "\n" for x in v))
    cfg = json.load(open(I / "physx-anything/configuration.json"))
    cfg.update(
        run_root=str(m),
        written_utc=time.strftime("%FT%TZ", time.gmtime()),
        inputs=dict(
            input_set=NOTE,
            manifest=lock(RUN / "inputs/input_manifest.jsonl"),
            sample=lock(RUN / "inputs/sample.json"),
            n_cases=len(man),
            partition={str(k): [x["source_id"] for x in v] for k, v in part.items()},
        ),
        heldout_objects=dict(
            parent_configuration=lock(I / "physx-anything/configuration.json"),
            changed="code copy of the timing run, unchanged; run root and input set from PHYSX_ANYTHING_RUN and PHYSX_ANYTHING_INPUT_SET; environment and generation settings unchanged",
        ),
    )
    (m / "configuration.json").write_text(json.dumps(cfg, indent=1))
    # PAct: the timing run's code copy and configuration, this run's sample, manifest, lanes and run name
    m = RUN / "pact"
    shutil.copytree(I / "pact/code", m / "code", ignore=IGN)
    cfg = json.load(open(I / "pact/configuration.json"))
    for key, fn in (("automatic_part_mask_adapter", "mask_adapter.py"), ("lane_runner", "lane_runner.py")):
        newp = m / "code" / fn
        v = cfg.get(key)
        cfg[key] = (
            {
                kk: (
                    str(newp)
                    if isinstance(vv, str) and vv.endswith(".py")
                    else sha(newp) if isinstance(vv, str) and re.fullmatch(r"[0-9a-f]{64}", vv) else vv
                )
                for kk, vv in v.items()
            }
            if isinstance(v, dict)
            else dict(path=str(newp), sha256=sha(newp))
        )
    cfg.update(
        run_id=RUN_NAME,
        written_utc=time.strftime("%FT%TZ", time.gmtime()),
        n_lanes=n,
        subset_path=str(RUN / "inputs/sample.json"),
        manifest_path=str(RUN / "inputs/input_manifest.jsonl"),
        lane_partition=dict(
            rule=f"input index i -> lane i % {n}", lanes={str(k): [x["source_id"] for x in v] for k, v in part.items()}
        ),
        heldout_objects=dict(
            parent_configuration=lock(I / "pact/configuration.json"),
            changed="code copy of the timing run, unchanged; run name from lane_runner.py --run-id; subset and manifest = the held-out photos; official code, checkpoint, adapter and environment unchanged",
        ),
    )
    (m / "configuration.json").write_text(json.dumps(cfg, indent=1))
    print(json.dumps(dict(run=str(RUN), inputs=len(man), lanes=n)))


def grounding():
    t = {}
    for l in open(S / "affordcraft_run/per_input.jsonl"):
        r = json.loads(l)
        g = r.get("grounding") or {}
        t[r["input_id"]] = dict(size_m=g.get("size_m"), size_confidence=g.get("size_confidence", 0))
    missing = [r["input_id"] for r in rows() if r["input_id"] not in t]
    if missing:
        sys.exit(f"no estimate yet for {missing}")
    (X / "grounding_heldout.json").write_text(
        json.dumps(
            dict(
                grounding=t,
                source="size estimates of the method for the held-out photos, category-only instruction (affordcraft_run/per_input.jsonl)",
            ),
            indent=1,
        )
    )
    print(json.dumps(dict(inputs=len(t), confident=sum((v["size_confidence"] or 0) >= 0.65 for v in t.values()))))


def case(m, sid, name):
    return sorted((RUN / M[m]["dir"]).glob(f"lane-*/cases/{sid}/{name}"))


def lists():
    (X / "lists").mkdir(exist_ok=True)
    n = {}
    for m in M:
        ps = [
            str(case(m, r["input_id"], "native_manifest.json")[0])
            for r in rows()
            if case(m, r["input_id"], "native_manifest.json")
        ]
        n[m] = len(ps)
        (X / "lists" / f"{m}.txt").write_text("".join(p + "\n" for p in ps))
    print(json.dumps(n))


def verdicts(m):
    ok = []
    no = []
    pend = []
    infra = []
    for r in rows():
        sid = r["input_id"]
        f = X / "gates" / m / "cases" / sid / "case_result.json"
        res = case(m, sid, "result.json")
        if f.exists():
            p = (json.load(open(f)).get("adapted") or {}).get("physical_pass")
            (infra if p is None else ok if p else no).append(sid)
        elif res and json.load(open(res[0])).get("asset_emitted") is False:
            no.append(sid)
        else:
            pend.append(sid)
    return ok, no, pend, infra


def status():
    out = {}
    for m in M:
        ok, no, pend, infra = verdicts(m)
        out[m] = dict(
            complete=a.final or not (pend or infra),
            inputs=len(rows()),
            physical_pass=ok,
            no_pass=no,
            pending=pend,
            infrastructure_blocked=infra,
            no_verdict=pend + infra if a.final else [],
        )
    (X / "status.json").write_text(json.dumps(out, indent=1))
    print(
        json.dumps(
            {
                m: dict(
                    complete=v["complete"],
                    passes=len(v["physical_pass"]),
                    pending=len(v["pending"]),
                    blocked=len(v["infrastructure_blocked"]),
                )
                for m, v in out.items()
            }
        )
    )


def requeue():
    n = 0
    for m in M:
        for sid in verdicts(m)[3]:
            d = X / "gates" / m / "interrupted"
            d.mkdir(parents=True, exist_ok=True)
            shutil.move(str(X / "gates" / m / "cases" / sid), str(d / f"{sid}-{int(time.time())}"))
            n += 1
    print("requeued", n)
    sys.exit(0 if n else 1)


globals()[a.cmd]()
