#!/usr/bin/env python3
"""Timing run (200 inputs) and memory run: write the job list of a run root, once the machines are known.
usage: plan_timing_jobs.py <run root> [--cold-machines M1,M2,...] [--configurations C1,C2,...] [--no-cold] [--cold-only]
                           [--generation-only]
  --cold-machines   machines that run the empty-cache shards (each shard is pinned to one of them)
  --configurations  AffordCraft configurations to plan (default: every configuration of plan.json)
  --no-cold         no empty-cache shards; --cold-only: only the empty-cache shards
  --generation-only no gate jobs, no PhysX-Omni geometry, no one-time costs (the memory run: --no-cold --generation-only)
reads inputs/plan.json; writes queue/jobs.tsv once (columns: id kind a1 a2 a3 class isaac machines after; machines '*' =
any machine of the class; after = the job whose output this one needs). Order = start priority:
  1 affordcraft-<conf>-cold-<k>   empty-cache shards (the longest jobs), selection_checks before main; each pinned to
                                  one cold machine: every configuration's shards are split evenly over the cold
                                  machines, rotated by configuration (two machines: selection_checks 0-3 + main 4-7 on
                                  the first, main 0-3 + selection_checks 4-7 on the second), so that machine and
                                  configuration are not confounded
  2 omnirep-<k>                   PhysX-Omni representation lane k (RTX 5090)
  3 affordcraft-<conf>-warm-<k>   warm shards, interleaved over the configurations
  4 pa-<k> t2-<k> pact-<k> pc-<k> interleaved by lane
  5 index                         visual index rebuild (one-time cost, GPU)
  6 omnigeo-<k>                   after omnirep-<k>, class pro6000
  7 gate-<m>-<k>-<h>              after the generation job of lane k (half h = lane inputs 0-3 / 4-7)
  8 geocalib                      one-time geometry calibration (CPU; runs alone on its machine)
Job arguments: affordcraft a1 = configuration, a2 = regime, a3 = shard; method lanes a1 = lane; gate a1 = method dir,
a2 = '<lane>.<half>'. Scheduling rules (any scheduler; run_timing_job.sh runs one job): one job per GPU; a job starts
only when its 'after' job ended with exit 0; generation jobs (affordcraft, omnirep, omnigeo, pa, t2, pact, pc, index) and
gate jobs never run on one machine at the same time; geocalib starts only on an idle machine and holds it."""
import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument("run_root")
ap.add_argument("--cold-machines", default="")
ap.add_argument("--configurations", default="")
ap.add_argument("--no-cold", action="store_true")
ap.add_argument("--cold-only", action="store_true")
ap.add_argument("--generation-only", action="store_true")
args = ap.parse_args()
RUN = os.path.abspath(args.run_root)
plan = json.load(open(f"{RUN}/inputs/plan.json"))
OURS = plan["affordcraft"]
CONFS = [c for c in OURS["configurations"] if not args.configurations or c in args.configurations.split(",")]
cold_machines = [m for m in args.cold_machines.split(",") if m]
L = plan["n_lanes"]
jobs = []


def add(i, kind, a1="-", a2="-", a3="-", cls="5090", isaac=0, where="*", after="-"):
    jobs.append((i, kind, str(a1), str(a2), str(a3), cls, str(isaac), where, after))


cold = [c for c in CONFS if "cold" in OURS["configurations"][c]["regimes"]] if not args.no_cold else []
if cold:
    assert cold_machines, "name the machines of the empty-cache shards (--cold-machines)"
    # every configuration spreads its cold shards evenly over the cold machines, rotated by configuration
    for v, conf in enumerate(sorted(cold, key=lambda c: c != "selection_checks")):
        n = OURS["regimes"]["cold"]["shards"]
        for k in range(n):
            where = cold_machines[(k * len(cold_machines) // n + v) % len(cold_machines)]
            add(f"affordcraft-{conf}-cold-{k}", "affordcraft", conf, "cold", k, isaac=1, where=where)
if args.cold_only:
    assert jobs, "this run root has no cold regime"
    L = 0
for k in range(L):
    add(f"omnirep-{k}", "omnirep", k)
warm = [c for c in CONFS if "warm" in OURS["configurations"][c]["regimes"]]
for k in range(OURS["regimes"]["warm"]["shards"] if L else 0):
    for conf in warm:
        add(f"affordcraft-{conf}-warm-{k}", "affordcraft", conf, "warm", k, isaac=1)
for k in range(L):
    for m in ("pa", "t2", "pact", "pc"):
        add(f"{m}-{k}", m, k)
if L and not args.generation_only:
    add("index", "index", isaac=0)
for k in range(0 if args.generation_only else L):
    add(f"omnigeo-{k}", "omnigeo", k, cls="pro6000", after=f"omnirep-{k}")
MDIR = {"pa": "physx-anything", "t2": "trellis2", "pact": "pact", "pc": "partcrafter"}
for k in range(0 if args.generation_only else L):
    for h in (0, 1):
        for m in ("pa", "t2", "pact", "pc"):
            add(f"gate-{m}-{k}-{h}", "gate", MDIR[m], f"{k}.{h}", isaac=1, after=f"{m}-{k}")
        add(f"gate-omni-{k}-{h}", "gate", "physx-omni", f"{k}.{h}", isaac=1, after=f"omnigeo-{k}")
if L and not args.generation_only:
    add("geocalib", "geocalib")
os.makedirs(f"{RUN}/queue", exist_ok=True)
with open(f"{RUN}/queue/jobs.tsv", "x") as f:
    f.write("# id\tkind\ta1\ta2\ta3\tclass\tisaac\tmachines\tafter\n")
    for j in jobs:
        f.write("\t".join(j) + "\n")
print(
    json.dumps(
        {
            "jobs": len(jobs),
            "by_kind": {k: sum(1 for j in jobs if j[1] == k) for k in sorted({j[1] for j in jobs})},
            "cold_machines": cold_machines,
        }
    )
)
