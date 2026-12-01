#!/usr/bin/env python3
"""Timing run (200 inputs): set up the run root. Generalizes the setup of the 32-input clean timing run: the lane
partition and the PartCrafter replay are those of setup_timing_run.py (reused with the run's sample); the input set, lane
size and run root are parameters. Files are written once ('x'); a lane manifest that exists must match exactly.
usage: make_timing_run.py --root <run root> <step> ...
  inputs     --subset <registered 200-input subset> --manifest <2,000-input manifest> --geometry-cache <main-campaign
             geometry cache> --index <visual index> --locks <configuration>=<file> [...] [--timeout-records <jsonl>]
             inputs/sample.json (byte copy of the subset file), inputs/input_manifest.jsonl (byte copy of the manifest),
             inputs/locks_<configuration>.json (the code/model locks of each configuration: the code_and_model_locks of
             a definition written by scripts/freeze_experiment.py with the configuration's switch, whose construction
             block must carry that switch, or a list {"locks": [{"path", "sha256"}]}), inputs/warm_levels.txt (warm
             geometry-cache snapshot: every level of the campaign cache whose result.json is older than --cutoff-unix;
             later writes into that cache are left out), inputs/plan.json. Configurations: main (no switch; warm and
             cold), selection_checks (--selection-checks; warm and cold), cached_timeouts (--cache-timed-out-levels and
             the timeout records; warm), the configuration of Table 1. Another input file: --subset-sha256 <its sha256>
             --input-set <its label> (the memory run: the 32-input sample, README.md).
  lanes      the lane partition of every external method (setup_timing_run.lanes): sample index i -> lane i % n_lanes,
             n_lanes = ceil(N / 8) (eight inputs per lane = per job); PAct gets the partition only, its lane runner
             writes its own lane manifests from the same rule
  partcrafter-replay <registered PartCrafter subset run>
             the replay table and replay runner of setup_timing_run.py (part count and call time of the registered run)
  configure  <method dir> <registered configuration.json>
             <method dir>/code = the method's wrapper code (baselines/), configuration.json = the registered run's
             configuration with the input set, sample, lane count and partition of this run (physx-anything, pact,
             trellis2, partcrafter; PhysX-Omni takes its runners from the drivers' environment)
  kit        [--isaacsim-package DIR] <run root>/kitexp/isaacsim.exp.base.python.kit, the physics-only Kit experience
             every Isaac process of the run uses (timing_common.sh timing_kit_experience)
AffordCraft regimes: warm = 25 shards (input i -> shard i % 25), each from its own hard-linked copy of the warm snapshot;
cold = 8 shards (input i -> shard i % 8), each from an empty cache that keeps its own builds (a fresh deployment
processing 25 inputs). Shard and lane outputs: see README.md."""
import argparse, datetime, hashlib, json, math, os, re, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import setup_timing_run as S  # noqa: E402  lane partition and PartCrafter replay of the 32-input run

SUBSET_SHA = "db043e72f336ca751d291c09f9e12704d4dd6b6e0e229281250c1b126a1903bf"  # registered 200-input subset
MANIFEST_SHA = S.FULL_SHA  # 2,000-input manifest of the paper
CUTOFF_UNIX = 1793980800  # warm snapshot of the paper's run: 80,835 levels (list sha256 14b22cc8...)
TIMEOUT_RECORDS = REPO / "analysis/results/campaign_cached_timeouts/timeout_records.jsonl"
LANE_SIZE = 8
COLD_SHARDS = 8
INPUT_SET = "timing run: all inputs of the registered 200-input subset (inputs/sample.json), subset order"
# configuration: (switch of run_pipeline.py --calibration, regimes, switches of a definition's construction block)
CONFIGURATIONS = {
    "main": ("", ("warm", "cold"), {"selection_checks": False, "cache_timed_out_levels": False}),
    "selection_checks": (
        "--selection-checks",
        ("warm", "cold"),
        {"selection_checks": True, "cache_timed_out_levels": False},
    ),
    "cached_timeouts": (
        "--cache-timed-out-levels",
        ("warm",),
        {"selection_checks": False, "cache_timed_out_levels": True},
    ),
}
EXTERNALS = {
    "physx-anything-v0.1": "physx-anything",
    "pact-v0.1": "pact",
    "partcrafter-v0.1": "partcrafter",
    "trellis2-4b-v0.1": "trellis2",
    "physx-omni-v0.1": "physx-omni",
}
CODE_DIRS = {"physx-anything": "physx_anything", "pact": "pact", "partcrafter": "partcrafter", "trellis2": "trellis2"}
IGN = shutil.ignore_patterns("__pycache__", "*.pyc")
RUN = None
SAMPLE = None
FULL = None


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def lock(p):
    return {"path": str(p), "sha256": sha(p), "bytes": os.path.getsize(p)}


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def dump_x(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "x") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def tree_sha(d):
    return {f: sha(os.path.join(d, f)) for f in sorted(os.listdir(d)) if os.path.isfile(os.path.join(d, f))}


def label(conf, reg):
    """name of the AffordCraft output directory and of its rows in the per-input file"""
    return "affordcraft" + ("" if conf == "main" else "_" + conf) + f"_{reg}_cache"


def plan():
    return json.load(open(RUN + "/inputs/plan.json"))


def n_lanes():
    return plan()["n_lanes"]


def sample_ids():
    d = json.load(open(SAMPLE))
    return d["inputs"]


def copy_x(src, dst):
    if not os.path.exists(dst):
        with open(src, "rb") as f, open(dst, "xb") as g:
            g.write(f.read())


# ---------------------------------------------------------------------------------------------------------------------
def inputs(a):
    assert sha(a.subset) == a.subset_sha256, "input file differs from the registered subset"
    assert sha(a.manifest) == a.manifest_sha256, "manifest differs from the 2,000-input manifest of the paper"
    os.makedirs(RUN + "/inputs", exist_ok=True)
    copy_x(a.subset, SAMPLE)
    copy_x(a.manifest, FULL)
    assert sha(SAMPLE) == a.subset_sha256
    ids = [c["input_id"] for c in sample_ids()]
    n = len(ids)
    assert n == len(set(ids))
    confs = {}
    for spec in a.locks:
        conf, path = spec.split("=", 1)
        switch, regimes, fields = CONFIGURATIONS[conf]
        src = json.load(open(path))
        if "code_and_model_locks" in src:  # a definition of scripts/freeze_experiment.py
            con = src.get("construction") or {}
            got = {k: bool(con.get(k)) for k in fields}
            assert got == fields and con.get("variant", "full") == "full", ("definition of another configuration", path)
            locks = src["code_and_model_locks"]
        else:
            con, locks = None, src["locks"]
        p = f"{RUN}/inputs/locks_{conf}.json"
        if not os.path.exists(p):
            dump_x(p, {"source": lock(path), "construction": con, "written": now(), "locks": locks})
        confs[conf] = {"flags": switch, "locks": f"inputs/locks_{conf}.json", "regimes": list(regimes)}
        if conf == "cached_timeouts":
            rec = Path(a.timeout_records)
            confs[conf]["timeout_records"] = {
                "path": str(rec.resolve()),
                "sha256": sha(rec),
                "count": sum(1 for l in open(rec) if l.strip()),
                "install": "scripts/install_timeout_records.py into each warm shard's cache copy",
            }
    assert confs, "give the locks of at least one configuration (--locks main=<definition>)"
    cut = a.cutoff_unix
    lv_path = RUN + "/inputs/warm_levels.txt"
    if not os.path.exists(lv_path):
        t0 = time.time()
        keep = []
        later = 0
        for key in sorted(os.listdir(a.geometry_cache)):
            kd = os.path.join(a.geometry_cache, key)
            if not os.path.isdir(kd):
                continue
            for lv in sorted(os.listdir(kd)):
                rj = os.path.join(kd, lv, "result.json")
                if not lv.startswith("level_") or not os.path.isfile(rj):
                    continue
                if os.stat(rj).st_mtime < cut:
                    keep.append(f"{key}/{lv}")
                else:
                    later += 1
        with open(lv_path, "x", newline="\n") as f:  # the shard preparation hashes the list line by line
            f.write("".join(x + "\n" for x in keep))
        scan = {
            "levels": len(keep),
            "levels_at_or_after_cutoff_left_out": later,
            "scan_seconds": round(time.time() - t0, 1),
        }
    else:
        scan = {"levels": sum(1 for _ in open(lv_path))}
    lv_sha = sha(lv_path)
    lanes_n = math.ceil(n / LANE_SIZE)
    p = {
        "schema": "affordcraft.timing_run.plan.v1",
        "written": now(),
        "input_set": a.input_set,
        "n": n,
        "sample": {"path": SAMPLE, "sha256": sha(SAMPLE), "source": str(a.subset)},
        "manifest": {"path": FULL, "sha256": sha(FULL)},
        "lane_size": LANE_SIZE,
        "n_lanes": lanes_n,
        "affordcraft": {
            "index": str(Path(a.index).resolve()),
            "cli": "scripts/run_pipeline.py --calibration <flags of the configuration>",
            "configurations": confs,
            "regimes": {
                "warm": {
                    "shards": lanes_n,
                    "rule": "input i -> shard i % shards (run_pipeline --shard-index/--shard-count)",
                    "cache": "per-shard hard-link copy of inputs/warm_levels.txt (campaign cache levels with result.json before the cutoff)",
                },
                "cold": {
                    "shards": COLD_SHARDS,
                    "rule": "input i -> shard i % 8; each shard starts from an EMPTY geometry cache and keeps its own builds",
                },
            },
            "labels": {c: {r: label(c, r) for r in v["regimes"]} for c, v in confs.items()},
        },
        "environment": {
            "affordcraft": "clean environment (env -i) with HOME, USER, PATH, the AFFORDCRAFT_* locations, OMP/MKL/OPENBLAS 2, MALLOC_ARENA_MAX 2, AFFORDCRAFT_BUILD_THREADS 8",
            "isaac": "every Isaac process of the run (AffordCraft's physics workers, gate services) uses the physics-only Kit experience kitexp/ (EXP_PATH)",
        },
        "warm_cache": {
            "source": str(Path(a.geometry_cache).resolve()),
            "cutoff_unix": cut,
            "list": lv_path,
            "list_sha256": lv_sha,
            **scan,
        },
        "externals": EXTERNALS,
        "gate": {
            "pipeline": "evaluation/gate/external_gate_pipeline.py (PAct, TRELLIS.2, PartCrafter: evaluation/gate/regate_upright.py --track upright)",
            "phases": "native,adapted",
            "batch": "half lane (4 inputs)",
            "rule": "a machine gates only while none of its GPUs runs a generation job; GATE_MAT_SLOTS = gate jobs of the machine; empty per-machine cache gates/cache-<machine>",
        },
        "one_time": {
            "visual_index": "measure_one_time_costs.sh index: rebuild the visual index into onetime/index on one exclusive GPU",
            "geometry": "measure_one_time_costs.sh geocalib: the library pre-build on its 1 % work sample in an empty scratch cache",
        },
    }
    if os.path.exists(RUN + "/inputs/plan.json") and a.replan:  # keep the earlier plan, write the new one
        os.rename(RUN + "/inputs/plan.json", RUN + f"/inputs/plan.json.old-{int(time.time())}")
    if not os.path.exists(RUN + "/inputs/plan.json"):
        dump_x(RUN + "/inputs/plan.json", p)
    print(
        json.dumps(
            {
                "n": n,
                "n_lanes": lanes_n,
                "configurations": sorted(confs),
                "warm_levels": scan,
                "warm_list_sha256": lv_sha,
            }
        )
    )


def use_setup():
    """setup_timing_run.py pointed at this run's sample"""
    S.RT = RUN
    S.SAMPLE_FILE = "sample.json"
    S.N_SAMPLE = plan()["n"]
    S.SAMPLE_SHA = plan()["sample"]["sha256"]
    S.FULL_SHA = plan()["manifest"]["sha256"]
    S.INPUT_SET = plan()["input_set"]


def lanes(a):
    use_setup()
    out = {}
    for mid, m in EXTERNALS.items():
        part = S.lanes(f"{RUN}/{m}", n_lanes(), write=m != "pact")
        out[m] = {k: len(v) for k, v in part.items()}
    print(json.dumps({m: f"{len(v)} lanes, {sum(v.values())} inputs" for m, v in out.items()}))


def partcrafter_replay(a):
    use_setup()
    m = f"{RUN}/partcrafter"
    if not os.path.exists(m + "/code"):
        shutil.copytree(REPO / "baselines/partcrafter", m + "/code", ignore=IGN)
    S.partcrafter_replay(a.registered_run, m)


def partition(method):
    lj = json.load(open(f"{RUN}/{method}/lane_assignment.json"))
    return {k: [x["source_id"] for x in v] for k, v in lj["lanes"].items()}


def configure(a):
    """<method dir>/code and <method dir>/configuration.json (registered configuration with this run's inputs and lanes)"""
    m = f"{RUN}/{a.method}"
    code = m + "/code"
    if not os.path.exists(code):
        shutil.copytree(REPO / "baselines" / CODE_DIRS[a.method], code, ignore=IGN)
    part = partition(a.method)
    n = n_lanes()
    iset = plan()["input_set"]
    old = json.load(open(a.registered_configuration))
    cfg = dict(old)
    rule = f"sample index i -> lane i % {n}; one lane = one job on one exclusive GPU (lane_assignment.json)"
    if a.method == "physx-anything":
        cfg.update(
            run_root=m,
            inputs={
                "input_set": iset,
                "manifest": lock(FULL),
                "sample": lock(SAMPLE),
                "n_cases": len(sample_ids()),
                "lanes": {"n_lanes": n, "rule": rule, "partition": part},
                "parent_inputs": old.get("inputs"),
            },
            wrappers=tree_sha(code),
        )
    elif a.method == "pact":
        for key, fn in (("automatic_part_mask_adapter", "mask_adapter.py"), ("lane_runner", "lane_runner.py")):
            newp = code + "/" + fn
            v = old.get(key)
            if isinstance(v, dict):
                nv = dict(v)
                for kk, vv in v.items():
                    if isinstance(vv, str) and vv.endswith(".py"):
                        nv[kk] = newp
                    elif isinstance(vv, str) and re.fullmatch(r"[0-9a-f]{64}", vv):
                        nv[kk] = sha(newp)
                cfg[key] = nv
            else:
                cfg[key] = {"path": newp, "sha256": sha(newp)}
        cfg.update(
            run_id="timing-run",
            n_lanes=n,
            subset_path=SAMPLE,
            manifest_path=FULL,
            lane_partition={
                "rule": f"sample index i -> lane i % {n} (the lane runner rule subset index % n_lanes over inputs/sample.json)",
                "lane_gpus": "one exclusive RTX 5090 per lane job",
                "lanes": part,
            },
        )
    elif a.method in ("trellis2", "partcrafter"):
        cfg.update(
            {
                "task": f"timing of {a.method} (registered settings) over {iset}, one lane per exclusive RTX 5090",
                "inputs": {
                    **old["inputs"],
                    "subset": SAMPLE,
                    "subset_sha256": sha(SAMPLE),
                    "n_cases": len(sample_ids()),
                    "order": "sample order",
                    "input_set": iset,
                },
                "lanes": {"n_lanes": n, "rule": rule, "partition": {f"lane-{k}": v for k, v in part.items()}},
                "code_sha256": tree_sha(code),
            }
        )
        if a.method == "trellis2":
            cfg["inputs"]["smoke_subset"] = None
        else:
            assert os.path.exists(m + "/replay_table.json"), "run partcrafter-replay first"
            cfg["part_suggest"] = {
                **old["part_suggest"],
                "replay": {
                    "runner": "code/run_partcrafter_lane_replay.py (run_partcrafter_lane.py with vlm_task replaced, nothing else changed)",
                    "table": lock(m + "/replay_table.json"),
                    "rule": "the part count and the call duration recorded by the registered run for the same input are replayed; no network call is made; a recorded VLM failure is replayed as the same failure",
                    "reason": "the GPU stages (background removal, generation, export, render) are measured on the clean GPU, the VLM stage is the recorded API latency",
                },
            }
    else:
        raise SystemExit(f"no configuration step for {a.method}")
    cfg["registered_configuration"] = lock(a.registered_configuration)
    dump_x(m + "/configuration.json", cfg)


KIT = """# Physics-only variant of isaacsim.exp.base.python.kit for hosts on which Isaac Sim 5.1.0 crashes in librtx.scenedb
# (driver branches R590/R595). Same Kit app name/version and the stock USD schema / Isaac core extensions; drops
# omni.hydra.rtx and the viewport/UI/replicator extensions. Selected only through EXP_PATH (<run root>/kitexp).
[package]
description = "Isaac Sim Python, physics-only"
title = "Isaac Sim Python"
version = "5.1.0"

[dependencies]
"isaacsim.core.api" = {}
"isaacsim.core.utils" = {}
"isaacsim.core.simulation_manager" = {}
"isaacsim.core.deprecation_manager" = { order = -100 }
"isaacsim.simulation_app" = {}
"omni.kit.loop-isaac" = {}
"omni.physics.physx" = {}
"omni.physics.stageupdate" = {}
"omni.physx.tensors" = {}
"omni.usd" = {}
"isaacsim.core.cloner" = {}
"isaacsim.core.experimental.materials" = {}
"isaacsim.core.experimental.objects" = {}
"isaacsim.core.experimental.prims" = {}
"isaacsim.core.experimental.utils" = {}
"isaacsim.core.throttling" = {}
"isaacsim.robot.schema" = {}
"omni.isaac.core" = {}
"omni.fabric.commands" = {}
"omni.usd.schema.flow" = {}
"omni.usd.schema.geospatial" = {}
"omni.usd.schema.isaac" = {}
"omni.usd.schema.omni_lens_distortion" = {}
"omni.usd.schema.omni_sensors" = {}
"omni.usd.schema.omnigraph" = {}
"omni.usd.schema.omniscripting" = {}
"omni.usd.schema.render_settings.rtx" = {}
"omni.anim.graph.schema" = {}
"omni.anim.navigation.schema" = {}

[settings.app]
name = "Isaac-Sim Python"
version = "5.1.0"
settings.persistent = false
window.title = "Isaac Sim Python"
vulkan = true
enableDeveloperWarnings = false

[settings.app.exts.folders]
'++' = [
    "{pkg}/apps",
    "{pkg}/exts",
    "{pkg}/extscache",
    "{pkg}/extsUser",
    "{pkg}/extsDeprecated",
]

[settings]
exts."omni.usd".locking.onClose = false
"""


def kit(a):
    pkg = a.isaacsim_package
    if not pkg:  # the isaacsim package of the Isaac Sim 5.1 interpreter (found without importing it)
        isaac_py = os.environ.get("AFFORDCRAFT_ISAAC_PYTHON", sys.executable)
        code = "import importlib.util; print(list(importlib.util.find_spec('isaacsim').submodule_search_locations)[0])"
        pkg = subprocess.run([isaac_py, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert os.path.isdir(os.path.join(pkg, "exts")), ("not an isaacsim package directory", pkg)
    os.makedirs(RUN + "/kitexp", exist_ok=True)
    with open(RUN + "/kitexp/isaacsim.exp.base.python.kit", "x") as f:
        f.write(KIT.replace("{pkg}", pkg.rstrip("/")))
    print(json.dumps({"kit_experience": RUN + "/kitexp", "isaacsim_package": pkg}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="run root of the timing run")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("inputs")
    pi.add_argument("--subset", required=True, help="the registered 200-input subset (subset_200_inputs.json)")
    pi.add_argument("--subset-sha256", default=SUBSET_SHA, help="expected sha256 of the --subset file")
    pi.add_argument("--input-set", default=INPUT_SET, help="label of the input set (plan.json, method configurations)")
    pi.add_argument("--manifest", required=True, help="the 2,000-input manifest (input_manifest.jsonl)")
    pi.add_argument("--manifest-sha256", default=MANIFEST_SHA)
    pi.add_argument("--geometry-cache", required=True, help="geometry cache of the main campaign")
    pi.add_argument("--index", required=True, help="visual index directory of the main campaign")
    pi.add_argument("--locks", action="append", default=[], help="<configuration>=<definition or lock list>")
    pi.add_argument("--timeout-records", default=str(TIMEOUT_RECORDS), help="timeout records of cached_timeouts")
    pi.add_argument("--cutoff-unix", type=float, default=CUTOFF_UNIX, help="warm snapshot: levels older than this")
    pi.add_argument("--replan", action="store_true", help="keep an existing plan as plan.json.old-<unix>, write anew")
    sub.add_parser("lanes")
    pr = sub.add_parser("partcrafter-replay")
    pr.add_argument("registered_run")
    pc = sub.add_parser("configure")
    pc.add_argument("method", choices=sorted(CODE_DIRS))
    pc.add_argument("registered_configuration")
    pk = sub.add_parser("kit")
    pk.add_argument("--isaacsim-package", default=None, help="the isaacsim package directory of Isaac Sim 5.1")
    args = ap.parse_args()
    RUN = os.path.abspath(args.root)
    SAMPLE = RUN + "/inputs/sample.json"
    FULL = RUN + "/inputs/input_manifest.jsonl"
    {"inputs": inputs, "lanes": lanes, "partcrafter-replay": partcrafter_replay, "configure": configure, "kit": kit}[
        args.cmd
    ](args)
    print("ok", args.cmd, flush=True)
