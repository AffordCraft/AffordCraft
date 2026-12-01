# timing/ -- clean-GPU timing runs

Purpose: per-input time, worker minutes per accepted asset and memory peaks of every local method under identical
conditions: one worker per exclusive GPU, the same code, weights and settings as the registered runs. Three runs (see
`analysis/tables/tables_main.py`):

- the **200-input timing run** (all 200 inputs of the registered subset) gives the time columns of Table 1 (E2E median
  and mean, pass within 5 min, GPU minutes per accepted asset), the E2E and GPU-minute rows of the resource table and
  the time-to-pass figure (`analysis/results/timing_run/per_input.jsonl`); the AffordCraft row is the configuration
  with cached timeouts;
- the **32-input clean timing run** (a 32-input sample of the subset) gives the stage rows of the resource table and
  the peak of the PhysX-Omni geometry stage on the RTX PRO 6000
  (`analysis/results/clean_timing/clean_timing_summary_20260924-1335.json`);
- the **memory run** (the same 32 inputs, every job alone on its GPU while a sampler records the memory of its
  processes) gives the other memory rows of the resource table (`analysis/results/memory/per_input.jsonl`).

## 32-input clean timing run

### Protocol

- **Sample**: the first 32 inputs of the registered 200-input subset in sha256(input_id) order, kept in subset order
  (`select_sample.py`; the ids are in `sample32_ids.json`).
- **Devices**: every external-method driver refuses a GPU with 1 GiB or more already in use; the AffordCraft shards ran
  on GPUs nothing else used (their preparation record lists the GPU's processes before the start). RTX 5090 32 GB for
  every stage, except the PhysX-Omni geometry+export stage (91 GiB peak), which ran on an RTX PRO 6000 96 GB.
- **AffordCraft** (`run_affordcraft_shard.sh`): `scripts/run_pipeline.py --calibration` over the sample in 4 shards
  (input i goes to shard i % 4), each on its own GPU, with the worker environment of the main campaign (OMP/MKL/OpenBLAS
  2 threads, `MALLOC_ARENA_MAX=2`, `AFFORDCRAFT_BUILD_THREADS=8`). `prepare_affordcraft_shard.py` first checks the
  sha256 of the 65 code and model files of the main campaign's definition and of every sample image (any mismatch: the
  shard does not run), then gives the shard its own hard-linked copy of the geometry cache, in one of two regimes:
  - **cold**: only the cache entries that existed when the main campaign started (the geometry the campaign itself
    built is left out), so the run pays the first-time decomposition of library entries;
  - **warm**: the whole cache after the 2,000-input campaign, i.e. the geometry of the library entries built once and
    reused ("built once, reused").
  New builds go into the shard's copy only.
- **External methods** (sample index i -> lane i % n, one lane per exclusive GPU): PhysX-Anything 4 lanes (stage A
  VLM, stage B decoder + split + export), PAct 4 lanes (automatic part masks from Grounding DINO + SAM, official
  inference, finalize), TRELLIS.2 2 lanes (`--render` kept for parity, render time recorded separately), PartCrafter
  2 lanes (the VLM part count and its recorded call time are replayed from the registered run, the GPU stages are
  measured), PhysX-Omni 4 lanes (representation on RTX 5090, geometry + export on RTX PRO 6000). Every lane writes
  `lane.wall.json` (or `rep.wall.json` / `geo.wall.json`), model loading included.
- **Gates**: every output was gated with `evaluation/gate/` (both conditions) on machines with the 580 driver, with an
  empty geometry cache of this run (external meshes never hit a campaign cache entry) and `GATE_MAT_SLOTS` equal to the
  number of gate processes on the machine (no builder waits for a slot).
- **GPU monitor**: on every machine, 1-s samples
  `nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw --format=csv,noheader -l 1 >> monitor/$(hostname)_gpu.csv`;
  peak memory of a worker = maximum `memory.used` of its GPU inside its wall window, energy = sum of the 1-s power samples.
- **Not timed here**: the two API routes (Articulate-Anything, GPT-6 Astra agent); their per-input times come from their
  own registered runs (marked in Table 1).

### Entry points

```bash
export TIMING_ROOT=$AFFORDCRAFT_RUNS/clean_timing
python evaluation/timing/select_sample.py subset_200_inputs.json exp1_per_case.jsonl 32 $TIMING_ROOT/inputs/sample32.json
# external methods: lane manifests (and the PartCrafter replay), then one driver per lane and GPU
python evaluation/timing/setup_timing_run.py --root $TIMING_ROOT lanes $TIMING_ROOT/trellis2 2
python evaluation/timing/setup_timing_run.py --root $TIMING_ROOT partcrafter-replay <registered PartCrafter subset run> $TIMING_ROOT/partcrafter
bash evaluation/timing/run_trellis2_lane.sh 0 0          # <lane> <gpu>; likewise run_physx_anything_lane.sh,
                                                         # run_pact_lane.sh, run_partcrafter_lane.sh,
                                                         # run_physx_omni_representation.sh, run_physx_omni_geometry.sh
bash evaluation/timing/run_affordcraft_shard.sh warm 0 4 0   # <cold|warm> <shard> <shard count> <gpu>
# after gating every output into $TIMING_ROOT/gates/<worker>/<method>/ with evaluation/gate/:
python evaluation/timing/summarize_clean_timing.py --root $TIMING_ROOT \
    --campaign-per-case exp1_per_case.jsonl --campaign-aggregate aggregate_all.json
```

Run root layout: `inputs/{sample32.json, input_manifest.jsonl (the 2,000-input manifest), locks_exp1.json}`,
`ours-{cold,warm}/`, `<method>/{configuration.json, code/, lane-<k>/}`, `gates/<worker>/<method>/`, `monitor/`,
`summary/`. `<method>/code/` is a copy of the method's wrapper code of the registered run (`baselines/`) with its run
root and input set pointed at this run; `<method>/configuration.json` is the registered run's configuration with the
sample as input set. The PAct driver reads its lane partition from that configuration (`lane_partition.lanes`).

Environment: `TIMING_ROOT`; AffordCraft: `AFFORDCRAFT_SELECTOR_PYTHON` (runs `run_pipeline.py`),
`AFFORDCRAFT_RUNTIME_PYTHON`, `AFFORDCRAFT_INDEX` (visual index), `AFFORDCRAFT_GEOMETRY_CACHE` (the main campaign's
cache); external methods: `PHYSX_ANYTHING_VLM_PYTHON`, `PHYSX_ANYTHING_GEOM_PYTHON`, `PACT_PYTHON`, `PACT_HOME`, `PACT_LANE_RUNNER`, `PACT_MASK_ADAPTER`,
`PACT_TOOLS`, `PACT_GDINO`, `PACT_SAM`, `PACT_PYTHONPATH`, `PARTCRAFTER_PYTHON`, `TRELLIS2_PYTHON`, `TRELLIS2_HF_HOME`,
`PHYSX_OMNI_REP_PYTHON`, `PHYSX_OMNI_REP_RUNNER`, `PHYSX_OMNI_REP_WORKSPACE`, `PHYSX_OMNI_GEO_PYTHON`,
`PHYSX_OMNI_GEO_RUNNER`, `PHYSX_OMNI_GEO_WORKSPACE`, `AFFORDCRAFT_PROJECT_ROOT`, `AFFORDCRAFT_MODELS`. The two PhysX-Omni
runners default to `baselines/physx_omni/`; the PAct lane runner and mask adapter default to the copy of `baselines/pact/`
in `<run root>/pact/code`. The lane drivers are shared with the 200-input run; without `TIMING_GPU_RULE` they apply the
rule of this run (refuse a GPU with 1 GiB or more in use, exit code 3).

Output: `summary/clean_timing_summary_<stamp>.json` (the paper's summary, scrubbed of paths and machine names, is
`analysis/results/clean_timing/clean_timing_summary_20260924-1335.json`).

Execution details of the paper's run: the AffordCraft cold regime has a fifth shard, a re-run
(`run_affordcraft_rerun.sh`) of the one input that shard 1 left without a record after an infrastructure abort (an empty
physics-service response); in the warm regime shard 3 was stopped after its seventh input and its eighth input ran as
shard 6 on another exclusive GPU. The summary keeps the first record per input in shard order.

## 200-input timing run

### Protocol

- **Inputs**: all 200 inputs of the registered subset (`subset_200_inputs.json`, sha256
  `db043e72f336ca751d291c09f9e12704d4dd6b6e0e229281250c1b126a1903bf`) in subset order; image paths and hashes from the
  2,000-input manifest (sha256 `139981fed148e2875f0e43a3d6e1cd30736d1db3088e4303b80d7a2f5d85a0df`). Both are copied
  into `<run root>/inputs/` (`make_timing_run.py inputs`).
- **Exclusive GPUs**: one job per GPU. A driver refuses a GPU on which a compute process has its main allocation
  (512 MiB or more there and at least 90 % of that process's largest allocation) or that holds 1 GiB or more no process
  accounts for; it exits with 75 before any work and `run_timing_job.sh` retries every 60 s. The idle 250-560 MiB
  CUDA contexts that every Isaac process of a machine keeps on every GPU of the machine are not counted
  (`TIMING_GPU_RULE=allocation`, `timing_common.sh`). RTX 5090 32 GB for every job except PhysX-Omni geometry+export
  (RTX PRO 6000 96 GB). Where the GPUs of a job sit on one CPU socket of a machine whose other socket runs other work,
  run the job bound to the CPUs of the GPUs' socket (`numactl --cpunodebind=<k>`, or `taskset` with that socket's CPU
  list); the paper's RTX PRO 6000 machine ran this way.
- **Phases**: generation jobs (AffordCraft shards, external-method lanes, visual index) and gate jobs never run on one
  machine at the same time; the geometry calibration runs alone on its machine. The scheduling rules are listed in
  `plan_timing_jobs.py`; `run_timing_job.sh` runs one job.
- **Kit experience**: every Isaac process of the run (AffordCraft's physics workers, gate services) uses the
  physics-only Kit experience `<run root>/kitexp` (`make_timing_run.py kit`; `EXP_PATH`): the stock experience without
  the RTX renderer and the viewport/UI/replicator extensions, the same physics extensions.
- **AffordCraft** (`run_timing_shard.sh`): `scripts/run_pipeline.py --calibration` with the switch of the
  configuration over the inputs of the shard, the visual index of the main campaign, a clean environment with the main
  campaign's worker settings (OMP/MKL/OpenBLAS 2 threads, `MALLOC_ARENA_MAX=2`, `AFFORDCRAFT_BUILD_THREADS=8`; the
  `AFFORDCRAFT_*` variables are passed in). `prepare_timing_shard.py` first checks the sha256 of every code and model
  file of the configuration's definition and of every input image (any mismatch: the shard does not run), then builds
  the shard's own geometry cache:
  - **warm** (25 shards, input i -> shard i % 25): hard links of the warm snapshot, every level of the main campaign's
    geometry cache whose `result.json` predates the cutoff (unix time 1793980800; the paper's snapshot: 80,835 levels,
    list sha256 `14b22cc858087237d9269f4c51bc3b1ef2cf53ce0232a247889f7dd21bac8532`; later writes into the campaign
    cache are left out);
  - **cold** (8 shards, input i -> shard i % 8): an empty cache that keeps the shard's own builds (a fresh deployment
    processing 25 inputs).
  New builds go into the shard's copy only.
- **Configurations** (`affordcraft.contracts.ConstructionPolicy`, the switch of `run_pipeline.py`):
  - `main`: no switch (the main campaign's construction), warm and cold;
  - `selection_checks`: `--selection-checks` (task verification, movable parts for the selector, 1,800 s per-input
    budget checked before each build), warm and cold;
  - `cached_timeouts`: `--cache-timed-out-levels`, warm, with the 687 timeout records installed into every shard's
    cache copy (`scripts/install_timeout_records.py`); the configuration of Table 1.
- **External methods**: lanes of 8 inputs (sample index i -> lane i % 25), one lane per job and GPU, with the lane
  drivers of the 32-input run: PhysX-Anything (stage A VLM, stage B decoder + split + export), PAct (automatic part
  masks, official inference, finalize), TRELLIS.2, PartCrafter (VLM part count and call time replayed from the
  registered subset run), PhysX-Omni (representation on RTX 5090, then geometry + export of the same lane on RTX PRO
  6000).
- **Gates**: one gate job per half lane (lane inputs 0-3 or 4-7) after the lane's generation job
  (`run_timing_gate_job.sh`): both conditions of `evaluation/gate/`, `GATE_MAT_SLOTS` = the gate jobs running at once on
  the machine, an empty per-machine geometry cache. PAct, TRELLIS.2 and PartCrafter export Y-up and are gated upright
  (`evaluation/gate/regate_upright.py --track upright`, `upaxis_rule.json`: Rx+90 before the USD and the URDF are
  written; `up_rule.json` per case); only these verdicts count for the three methods.
- **One-time costs** (`measure_one_time_costs.sh`): the visual index rebuilt on one exclusive GPU; the library geometry
  pre-build on its 1 % work sample (8 processes, 6 threads each) in an empty scratch cache on an idle machine, compared
  item by item with the pre-build's own logs (the ratio scales the pre-build's total process time).
- **GPU monitor**: the nvidia-smi command of the 32-input run on every machine (`monitor/<host>_gpu.csv`).

### Timeout records of the configuration with cached timeouts

The records come from the decomposition logs of the main configuration's shards of the timing run (warm and cold),
before the configuration with cached timeouts runs. The main configuration logs per-level trials only for exported
assets; for a failed materialization it keeps the request, the reason and the wall time.

1. `derive_timeout_consults.py` (CPU only, no CoACD) replays every materialization of one shard in the run's order
   against the shard's post-run geometry cache, with `affordcraft/build.py`: a level in the post-run cache loads from it
   (its recorded seconds are charged to the budget clock when the run computed it); a level absent from it can only
   have timed out, so the replay charges the level's cap + 5.2 s (the join wait after a CoACD timeout) without
   waiting. Each replayed outcome is compared with the logged one; the timed-out consults are written per
   materialization.
2. `build_timeout_records.py` keeps only materializations whose replay reproduces the log; each timed-out consult gives
   a lower bound of the cap it exceeded (the level's full cap when the modelled remaining budget was at least the full
   cap + 15 s, else min(full cap, remaining - 15 s); bounds below 8 s give nothing); per (cache key, level) the largest
   bound is the record's `limit_seconds`, `elapsed_seconds` = bound + 5.2 s; levels with an audited result in any warm
   shard's post-run cache get no record.

The paper's records: `analysis/results/campaign_cached_timeouts/timeout_records.jsonl` (687 records; level 0: 103,
1: 59, 2: 169, 3: 214, 4: 142; 549 at the level's full cap). `make_timing_run.py inputs` uses them by default.

### Entry points

```bash
export TIMING_ROOT=$AFFORDCRAFT_RUNS/timing_run
T=evaluation/timing
# run root: inputs, warm snapshot list and plan; one definition of scripts/freeze_experiment.py per configuration
# (written with the configuration's switch: none, --selection-checks, --cache-timed-out-levels)
python $T/make_timing_run.py --root $TIMING_ROOT inputs --subset subset_200_inputs.json --manifest input_manifest.jsonl \
    --geometry-cache <geometry cache of the main campaign> --index <visual index of the main campaign> \
    --locks main=<definition> --locks selection_checks=<definition> --locks cached_timeouts=<definition>
python $T/make_timing_run.py --root $TIMING_ROOT lanes
python $T/make_timing_run.py --root $TIMING_ROOT partcrafter-replay <registered PartCrafter subset run>
for m in physx-anything pact trellis2 partcrafter; do
  python $T/make_timing_run.py --root $TIMING_ROOT configure $m <configuration.json of the registered $m run>
done
python $T/make_timing_run.py --root $TIMING_ROOT kit
# jobs: queue/jobs.tsv (id kind a1 a2 a3 class isaac machines after); class 5090 or pro6000, isaac 1 = needs Isaac Sim
python $T/plan_timing_jobs.py $TIMING_ROOT --cold-machines <machine>,<machine>
# one job of queue/jobs.tsv on one GPU, by any scheduler that keeps the rules of plan_timing_jobs.py:
bash $T/run_timing_job.sh <id> <kind> <a1> <a2> <a3> <gpu>
# after every machine's JSON, log and monitor files are in the run root:
python $T/summarize_timing_run.py --root $TIMING_ROOT [--gate-machines <machine> ...]
```

Timeout records from a run of the main configuration (then `make_timing_run.py ... inputs --replan --timeout-records
<out>/timeout_records.jsonl` before the shards of `cached_timeouts` start):

```bash
for reg in warm cold; do
  for d in $TIMING_ROOT/affordcraft_${reg}_cache/shard*/; do
    k=$(basename $d)
    python $T/derive_timeout_consults.py $d $TIMING_ROOT/affordcraft_${reg}_cache/cache-$k \
        $([ $reg = warm ] && echo $TIMING_ROOT/inputs/warm_levels.txt || echo -) <derive dir>/$reg/$k
  done
done
python $T/build_timeout_records.py <derive dir> $TIMING_ROOT <out>
```

Environment: `TIMING_ROOT`; `TIMING_PYTHON` (reads `inputs/plan.json`, default `python3`); AffordCraft:
`AFFORDCRAFT_SELECTOR_PYTHON` (runs `run_pipeline.py` and the visual index build), `AFFORDCRAFT_RUNTIME_PYTHON` (shard
preparation, gate, one-time summaries), `AFFORDCRAFT_ISAAC_PYTHON` (`kit` step: finds the `isaacsim` package; or
`--isaacsim-package`), `TIMING_KITEXP=0` (stock Kit experience instead); gate jobs: `GATE_MAT_SLOTS`, `TIMING_MACHINE`
(name of the `gates/` folder, default the host name); geometry calibration: `AFFORDCRAFT_PREBUILD_SCRIPT`,
`AFFORDCRAFT_PREBUILD_CODE`, `AFFORDCRAFT_PREBUILD_LOGS` (the library pre-build script, the code it builds with, its
per-item logs); external methods: the variables of the 32-input run, plus `PHYSX_ANYTHING_INPUT_SET` (input-set label of
the PhysX-Anything lane records, which also read the registered subset at `$AFFORDCRAFT_RUNS/inputs/subset_200_inputs.json`,
`baselines/physx_anything/common.py`). `run_timing_job.sh` sets `TIMING_GPU_RULE=allocation` and, for PAct,
`TIMING_SAMPLE=<run root>/inputs/sample.json`. A job whose `after` job ran on another machine needs that job's output
under the same path (one run root visible on every machine, or a copy).

### Run root and outputs

- `inputs/`: `sample.json`, `input_manifest.jsonl`, `locks_<configuration>.json`, `warm_levels.txt`, `plan.json`
  (configurations with their switches and labels, regimes, lane count, warm snapshot, timeout records).
- `<label>/` per configuration and regime, label `affordcraft[_<configuration>]_<regime>_cache` (`affordcraft_warm_cache`,
  `affordcraft_cold_cache`, `affordcraft_selection_checks_warm_cache`, `affordcraft_selection_checks_cold_cache`,
  `affordcraft_cached_timeouts_warm_cache`): `prep-shard<k>.json` (checks, snapshot, timeout records, GPU, CPU model,
  cgroup limits, load), `cache-shard<k>/`, `shard<k>/` (the pipeline's output, `per_input.jsonl`), `shard<k>.wall.json`,
  `shard<k>.log`. A re-run of the inputs an aborted shard left without a record runs as one shard under a new shard
  number (`run_timing_shard.sh ... <inputs json>`).
- `<method>/`: `code/`, `configuration.json`, `lane_assignment.json`, `lane-<k>/` (cases, `lane.wall.json`; PhysX-Omni
  `rep.wall.json`, `geo.wall.json`, `interrupted/` for outputs of an attempt that ended without a wall record).
- `gates/<machine>/<method>[-upright]/cases/`, `gates/<machine>/done/<job>.done` (job record: cases, slots, start/end,
  load), `gates/cache-<machine>/`, `gates/cache-up-<machine>/`.
- `onetime/index/wall.json`, `onetime/geocalib/summary.json`; `kitexp/`; `monitor/<host>_gpu.csv`;
  `queue/jobs.tsv`, `queue/refused.log`, `queue/STOP` (ends the retry wait).
- `summary/timing_summary_<stamp>.json` (and `_latest`): per AffordCraft label the counts, phase-group medians, E2E
  median/mean/P95, GPU minutes per pass, shard walls with monitor peaks, cache use and the per-input rows; per external
  method the aggregate of `evaluation/aggregate/aggregate_external.py` (counts, stage medians, timing, per-input rows)
  plus lane walls, gate job hours and the upright check; one-time costs; GPU memory peaks per machine.
- `summary/per_input.jsonl`: one row per method or configuration and input (the format of
  `analysis/results/timing_run/per_input.jsonl`); `summary/one_time.json` (the format of
  `analysis/results/timing_run/one_time.json`).

### Per-input rows

AffordCraft rows (`method` = the label of the configuration and regime):

| Field | Meaning |
|---|---|
| `method`, `input_id` | label (`affordcraft_cached_timeouts_warm_cache` is the AffordCraft row of Table 1), input |
| `cpu` | CPU type of the machine that ran the input's shard, from its preparation record (`Zen 3` / `Zen 4`; null for other CPUs) |
| `status`, `physical_pass` | final status and gate outcome of the input (`per_input.jsonl` of `run_pipeline.py`) |
| `articulated_joints` | movable joints of the selected asset of a physical pass (`selected_asset.expected_joint_axes_world`), else 0 |
| `total_wall_seconds` | E2E wall time of the input |
| `groups` | seconds per phase group: perception = grounding + retrieval + multimodal_ranking; adaptation = asset_construction + repair; validation = construction_physics + final_physics |
| `cache` | geometry-cache use of the construction attempts: `materializations` (attempts with an asset), `level_trials` (decomposition levels tried for a collision piece), `from_cache`, `built`, `built_seconds` |

The first record per input in shard order counts; rows are in subset order.

External-method rows (`method` = method id; fields of `aggregate_external.py summarize`, gate verdicts from
`gates/<machine>/<method>[-upright]/cases`):

| Field | Meaning |
|---|---|
| `stage1`, `stage1_seconds`, `stage1_infra` | the method emitted an output; seconds of its stages (PhysX-Omni: representation); infrastructure failure |
| `capacity_exhausted` | a memory-guard verdict that stayed blocked after the retries |
| `export` | an export reached the gate (PhysX-Omni: after geometry + export) |
| `geometry_seconds`, `geometry_infra_failure` | PhysX-Omni geometry + export stage (null for the other methods) |
| `native_status`, `native_pass`, `native_failure_reasons`, `native_gate_seconds` | gate of the method's own export |
| `adapted_status`, `adapted_pass`, `adapted_failure_reasons`, `adapted_materialize_seconds`, `adapted_gate_seconds` | our materialization of the output and its gate |
| `movable_joints`, `peak_gib` | movable joints of the export; largest GPU memory peak of the method's stages (GiB) |
| `gate_stage`, `stages` | gate tree that gave the verdict; per-stage seconds (PhysX-Omni geometry stages prefixed `geometry_`) |
| `e2e_native_seconds` | method stages + native gate (0 for the gate when the native condition does not apply) |
| `e2e_adapted_seconds` | method stages + materialization + adapted gate |

`analysis/results/timing_run/per_input.jsonl` holds these rows from the paper's runs: the main configuration (warm,
cold), selection checks (warm), cached timeouts (warm) and the five external methods; the configuration with cached
timeouts ran as its own run root with the same inputs, warm snapshot and rules. `one_time.json` holds the visual index
times, the geometry calibration, the pre-build totals and the warm snapshot's level count and build hours.

Execution details of the paper's run: the 16 cold shards first started with the stock Kit experience were re-run from
empty caches with the physics-only experience; the first attempts are in no row.

## Memory run

### Protocol

- **Inputs**: the 32-input sample of the clean timing run (`sample32.json`; sha256
  `c4a2d8bfac3c166ad62a440fd3a09206f912401fc8591ca62ddcafc4da6d33c4` for the paper's paths; ids in `sample32_ids.json`)
  as the run's input set. Lanes of 8 inputs: sample index i -> lane i % 4 for the external methods and warm shard
  i % 4 for AffordCraft.
- **Jobs** (`plan_timing_jobs.py --no-cold --generation-only`, 32 jobs): the 4 warm shards of each AffordCraft
  configuration (`main`, `selection_checks`, `cached_timeouts` with its timeout records; the warm snapshot of the
  200-input run) and one job per lane of PhysX-Anything (stage A and stage B), PAct, TRELLIS.2, PartCrafter (VLM part
  count replayed) and the PhysX-Omni representation stage. No gates, no PhysX-Omni geometry stage (its peak comes from
  the 32-input clean timing run), no one-time costs. Jobs run with `run_timing_job.sh` and the drivers of the 200-input
  run.
- **Machine**: one machine, at most one job per GPU and nothing else on the machine. `start_memory_run.sh` refuses to
  start while a GPU compute process exists or a process outside the run root has more than 200 MB RSS, records the
  machine (`machine.json`) and starts the sampler. The paper's run: 8 RTX 5090 32 GB, AMD EPYC 7V13 (Zen 3), cgroup
  limit 245.8 cores.
- **Sampler** (`sample_memory.py`): every 1 s the used memory of every GPU and the memory of every compute process on
  it (NVML; nvidia-smi when NVML cannot be read); every 2 s RSS and VmHWM of every process in the tree of every
  running job, PSS (`smaps_rollup`) every 10 s, the 1-min load and the cgroup memory and CPU counters; every 30 s the
  processes outside the job trees with more than 200 MB RSS and the GPU compute processes outside them (none in the
  paper's run). A job's tree is its runner `run_timing_job.sh` and the runner's descendants; the runner writes
  `queue/running/g<gpu>.<job id>` (its pid and the job kind) while the job runs. PSS divides a shared page among the
  processes that map it, so it also depends on the jobs running at the same time.
- **Per-input peaks** (`summarize_memory_run.py`): the window of an input is [mtime of `cases/<id>/result.json` -
  `total_wall_seconds`, that mtime] for AffordCraft; `timing.json` `started` + `total_seconds` for TRELLIS.2 and
  PartCrafter; `official_attempt-001_started.json` `started_utc` + `total_seconds` for PAct; `started.json` `utc` +
  `total_runtime_seconds` for the PhysX-Omni representation; for PhysX-Anything two windows, stage A from the last part
  line of `vlm_stage.log` before the input's first one (for the first input: the 'model loaded' line) to the input's
  last part line, and stage B from `geom_started.json` over the decoder, split, export and manifest seconds. Inside the
  window(s): the largest sum of RSS and of PSS over the job's tree, the largest GPU memory of the tree's processes on
  the job's GPU, the largest used memory of that GPU. An input shorter than the 2-s process cadence can have no process
  sample (host memory null; two AffordCraft inputs of 2.8 s and 2.9 s in the paper's run).
- **Resource table** (`tables_main.py`, `memory()`): GPU memory = the largest `card_gib` of the 32 inputs, host memory =
  the largest `pss_gib`; the AffordCraft column uses `affordcraft_cached_timeouts_warm_cache`.

### Entry points

```bash
export TIMING_ROOT=$AFFORDCRAFT_RUNS/memory_run
T=evaluation/timing
python $T/make_timing_run.py --root $TIMING_ROOT inputs --subset <clean timing run>/inputs/sample32.json \
    --subset-sha256 <sha256 of that file> \
    --input-set "memory run: the 32-input sample of the clean timing run (inputs/sample.json), subset order" \
    --manifest input_manifest.jsonl --geometry-cache <geometry cache of the main campaign> \
    --index <visual index of the main campaign> \
    --locks main=<definition> --locks selection_checks=<definition> --locks cached_timeouts=<definition>
python $T/make_timing_run.py --root $TIMING_ROOT lanes
python $T/make_timing_run.py --root $TIMING_ROOT partcrafter-replay <registered PartCrafter subset run>
for m in physx-anything pact trellis2 partcrafter; do
  python $T/make_timing_run.py --root $TIMING_ROOT configure $m <configuration.json of the registered $m run>
done
python $T/make_timing_run.py --root $TIMING_ROOT kit
python $T/plan_timing_jobs.py $TIMING_ROOT --no-cold --generation-only
bash $T/start_memory_run.sh $TIMING_ROOT
# every job of queue/jobs.tsv on its own GPU of this machine, at most one job per GPU:
bash $T/run_timing_job.sh <id> <kind> <a1> <a2> <a3> <gpu>
# after the last job:
kill $(cat $TIMING_ROOT/monitor/sampler.pid)
python $T/summarize_memory_run.py --root $TIMING_ROOT
```

Environment: that of the 200-input run; `AFFORDCRAFT_RUNTIME_PYTHON` runs the sampler (with `pynvml`; without it the
sampler reads nvidia-smi). `summarize_memory_run.py --partial` summarizes while jobs still run.

### Run root and outputs

- The run root of the 200-input run (`inputs/`, the three warm labels, `<method>/`, `kitexp/`, `queue/`), plus
  `machine.json`, `monitor/memory-<machine>-<start unix>.jsonl` (sampler; `sample_memory.py --machine`, default the
  host name), `monitor/start.log`, `monitor/sampler.log`, `monitor/sampler.pid` and `queue/running/` (one marker per
  running job).
- `summary/memory_summary.json`: per method or configuration the statistics (n, mean, median, p95 by linear
  interpolation, max) of the per-input time and peaks; per job the wall time, the fixed overhead (wall - sum of the
  input times), the peaks over the job's wall window, the largest VmHWM and the load per core (mean 1-min load / cgroup
  cores); the inputs without process samples; the per-input records (lane, job, windows, sample counts, peaks); for
  PhysX-Anything the inputs with only one of their two windows; the machine record and the first 20 foreign-process
  lines; the span of the jobs (first start, last end, GPU hours).
- `summary/memory_per_input.jsonl`: one row per method or configuration and input (the format of
  `analysis/results/memory/per_input.jsonl`).

### Per-input rows

| Field | Meaning |
|---|---|
| `method` | AffordCraft label (`affordcraft_warm_cache` = main, `affordcraft_selection_checks_warm_cache`, `affordcraft_cached_timeouts_warm_cache`) or method id (PhysX-Omni: representation stage) |
| `input_id` | input; rows are in sample order |
| `seconds` | AffordCraft: `total_wall_seconds` (first record per input in shard order); external methods: the per-case seconds of `aggregate_external.py` (`collect_generic`; PhysX-Omni: `collect_omni` of `summarize_timing_run.py`) |
| `rss_gib`, `pss_gib` | largest sum of RSS / PSS over the job's process tree inside the input's window(s), GiB |
| `own_gpu_gib` | largest GPU memory of the tree's processes on the job's GPU inside the window(s), GiB |
| `card_gib` | largest used memory of the job's GPU inside the window(s), GiB |

A peak is null when the window has no sample (or the input has no window).

In the paper's run, the TRELLIS.2 export watchdog of the registered run stopped the first attempt of one input after
3,644 s; its second attempt ran through (2,155 s, the time of its row; the stopped attempt counts only in the lane's
wall time).

## Changes from the executed versions

### 32-input run

- Drivers: absolute paths and interpreters became the variables above; the per-lane temporary and pip-cache directories
  of the executed machines were dropped (PartCrafter and TRELLIS.2 keep their per-lane `TMPDIR`); lane tags no longer
  contain the run's internal name; the two PhysX-Omni runners and workspaces must be given (no default). The drivers
  are shared with the 200-input run: they source `timing_common.sh`, whose default rule is the executed check of this
  run (1 GiB, exit code 3); the PAct driver reads its sample from `TIMING_SAMPLE` (default `inputs/sample32.json`); the
  PhysX-Anything driver exports `PHYSX_ANYTHING_RUN` (the run's `physx-anything/`, read by the wrapper's `common.py`).
- `prepare_affordcraft_shard.py`: the campaign geometry cache is an argument / `AFFORDCRAFT_GEOMETRY_CACHE`; the cold
  cutoff keeps its value (unix time of the start of the main campaign's first worker).
- `summarize_clean_timing.py`: paths became options (`--root`, `--campaign-per-case`, `--campaign-aggregate`); the gate
  worker directories are listed with `--gate-workers` in precedence order (default: sorted names; the executed version
  listed its three gate workers in a fixed order, which matters only if an input was gated twice); the monitor file of
  a worker is found through the host recorded in its wall file (the executed version mapped shards and lanes to machine
  names with a table); `--finalization` passes a cutoff record to the aggregator (in the executed run the record was
  present and changed no verdict of the sample: `capacity_exhausted` = 0 for every method); labels and device notes
  without internal run or machine names.
- `setup_timing_run.py` keeps two parts of the executed setup script: the lane partition and the PartCrafter replay
  (replay table and replay runner; the expected hashes of the manifest and the sample are options). The rest of that
  script copied the registered runs' wrapper code and rewrote their configurations for this run root; it is described
  above instead. The sample file and size are module settings (`SAMPLE_FILE`, `N_SAMPLE`) that `make_timing_run.py`
  sets for the 200-input run.
- Not included (orchestration): the gate dispatcher (assigned batches of four cases to gate workers, copied case
  directories between machines, collected results), the per-machine gate loop, chain scripts that sequenced drivers on
  particular GPUs, the monitor script (its measurement is the nvidia-smi command above), the result-copy script, the
  stop script of warm shard 3, the TRELLIS.2 export watchdog of the registered run (same export-timeout rule as there),
  and the PhysX-Omni native-manifest writer run before gating (the one of the registered PhysX-Omni run, `baselines/`).

### 200-input run

- All scripts: absolute paths, interpreters, user and machine names became the variables and arguments above; the
  scripts run from the repository (the executed run root held a copy of its scripts); output directories and summary
  keys are named by configuration and regime.
- Configurations: the executed run used one code tree per configuration (the main campaign's code; the selection-study
  code with `--variant full`; for cached timeouts a copy of the main code whose build module cached timed-out levels);
  the repository has one code tree with the switches of `ConstructionPolicy`. Locks come from a definition of
  `scripts/freeze_experiment.py` per configuration (executed: the main campaign's lock list, and the file hashes of the
  selection-study code archive).
- Timeout records: installed into each warm shard's copy by `scripts/install_timeout_records.py` from the JSONL file
  (executed: hard links of the derived record files, each checked against a sha256 list). The published records equal
  the executed ones apart from the `source` label and two evidence fields, which `build.py` does not read.
- `make_timing_run.py`: steps `inputs` (configurations and timeout records as options, manifest copied into the run
  root), `lanes`, `partcrafter-replay` (both through `setup_timing_run.py`), `configure` (copies `baselines/<method>`;
  PhysX-Anything is pointed at the run through `PHYSX_ANYTHING_RUN` instead of an edited `common.py`), `kit` (the
  executed Kit file; only its comments and description differ). Not included: the copy of the run's scripts into the run
  root, the gate replay check (below), the copy of the physics control results of the main campaign machine.
- `plan_timing_jobs.py`: machines of the empty-cache shards on the command line (executed: a machine table with roles);
  `--configurations` selects configurations; an `a3` column; no gate replay job.
- `run_timing_job.sh`, `timing_common.sh`: the executed exclusivity check, retry and stop file; no copying between
  machines; the PhysX-Omni stage records and partial outputs as in the executed drivers.
- `prepare_timing_shard.py`: configurations instead of code versions; the third cache state of the executed script
  (precompute levels only) is not included.
- `run_timing_gate_job.sh`: the gate code of `evaluation/gate/` (see its README) and `regate_upright.py`; no copying of
  case directories from the producing machine.
- `measure_one_time_costs.sh`: the pre-build script, its code tree and logs are variables; output keys name the index
  the runs use and the pre-build's own logs.
- `summarize_timing_run.py`: writes `summary/per_input.jsonl` and `summary/one_time.json` itself (executed: exported
  from the summary afterwards, with the CPU type taken from a machine table; the CPU type from the preparation records
  gives the same value for all 1,600 rows of that export, and the export of those rows from the executed summary is
  byte-identical to the published file); `--gate-machines` (default: sorted names, as executed); monitor files by host;
  the upright check compares `up_rule.json` with the repository's `upaxis_rule.json`; the aggregator's finalization rule
  is off (executed: every gate tree of this run was exempted from it, the same effect); not included: comparisons with
  the campaign records, the early as-read gate jobs of the three Y-up methods (in no table), the estimate of a third
  cache state, the per-machine hardware table.
- `derive_timeout_consults.py`: `--code` (default this repository) instead of a code-tree argument; it sets
  `CACHE_TIMED_OUT_LEVELS` so that `build.py` uses its budget clock (the executed build module always did); stand-ins
  and outputs unchanged.
- `build_timeout_records.py`: writes `timeout_records.jsonl` in the published format; the warm shards' caches are found
  through the run root; the estimate of the configuration's run time from the main configuration's rows is not
  included.
- Not included: machine setup and checks, copying between machines, model downloads, the per-GPU queue worker (claims,
  phases, CPU binding), stop/requeue/status scripts, the monitor script, progress views, the TRELLIS.2 export watchdog,
  the gate replay check against campaign verdicts (15 cases), the cost summary of the run (cost per pass, caps,
  amortization; the paper's numbers come from `analysis/`), and the checks and reports that compared the configuration
  with cached timeouts with the main configuration (replay of the records, input-by-input identity, timing reports).

### Memory run

- `sample_memory.py`: a job is the running marker of `run_timing_job.sh` and its tree is the runner and its
  descendants (executed: markers `g<gpu>.<job id>.<phase>` of the per-GPU queue worker in a state directory outside
  the run root; tree = the descendants of that GPU's worker without the worker, i.e. the job script and its
  descendants); job lines carry `kind` and the runner pid as `root` (executed: `phase` and the worker pid); the file
  and the start line name the machine given by `--machine` (executed: the machine's name file); `pynvml` from the
  running Python (executed: a fallback path into another environment). Cadences, the other fields, the nvidia-smi
  fallback and the foreign-process rule are unchanged.
- `start_memory_run.sh`: the two refusal checks and the machine record of the executed start script (`machine.json`;
  executed: a per-machine record that also listed the terminal sessions), then the sampler. Not included: the check of
  the machine's setup record, the start of the queue workers and of the per-machine monitor.
- `summarize_memory_run.py`: lanes, shards, configurations and labels from `plan.json` (executed: 4 lanes and shards
  and directories named by code version, fixed in the script); `--root`, `--partial`; writes
  `summary/memory_per_input.jsonl` itself (executed: exported from the summary afterwards, `methods[*].inputs` with the
  five fields and the method names above; that export of the executed summary through this writer is byte-identical to
  `analysis/results/memory/per_input.jsonl`). Not included: the comparison of each input's time with the 200-input
  run (ratios on the same machine and on all machines) and the Markdown report.
- Jobs: `plan_timing_jobs.py --generation-only` and `make_timing_run.py inputs --input-set` were added for this run;
  `run_timing_job.sh` writes the running marker. Executed: a copy of the 200-input run's job harness whose per-GPU
  queue workers took the jobs in order of estimated duration, longest first (here the scheduler decides the order).
- Not included: copying the run root and code to the machine, the watchers that polled the machine (job ends, foreign
  processes, missing workers) and the TRELLIS.2 export watchdog (as in the timing runs).

## Provenance

### 32-input run

| Original file | Published path | sha256 of the original |
|---|---|---|
| ct72_sample.py | evaluation/timing/select_sample.py | c802d2fdf5534eabfcb9842720136088bccdb4ad90faeca3ae2453ab069bfe3e |
| sample32.json | evaluation/timing/sample32_ids.json (ids only) | c4a2d8bfac3c166ad62a440fd3a09206f912401fc8591ca62ddcafc4da6d33c4 |
| ct72_prep.py | evaluation/timing/prepare_affordcraft_shard.py | 696ea4c863d7b9938c2b09d131346d1fee5e19ef76260b44c60890bc67a2a6d2 |
| ct72_ours.sh | evaluation/timing/run_affordcraft_shard.sh | 5e41b361927c0fe85445ffd76ed84f6c4f984fc38922871ae4779be3f3422a1e |
| ct72_ours_rerun.sh | evaluation/timing/run_affordcraft_rerun.sh | d58b76a559f41d369e09b60445b5f2fa0fdef15c00baad550a482e6c54b81776 |
| ct72_pa.sh | evaluation/timing/run_physx_anything_lane.sh | 73b5d1c96077e2c21e33bd249cd113caa8f4bcda3223b297ba258d7bcfe4eecb |
| ct72_pact.sh | evaluation/timing/run_pact_lane.sh | 08dde0994341df513c1569e9de1caf32e82d117e949b467e8e795af301ee015b |
| ct72_pc.sh | evaluation/timing/run_partcrafter_lane.sh | d5288af1fc4af849381261156c526cc5ba2fbb9340a0fa516bc9113f3470c883 |
| ct72_t2.sh | evaluation/timing/run_trellis2_lane.sh | b5095602f24b039623e032ba71f806871184f77e6c184acfde179ff6b80095ff |
| ct72_omni_rep.sh | evaluation/timing/run_physx_omni_representation.sh | 16ff4c0e4e5c8542bc0f29f2e053964ae8995f7650b42e9c5fd0f9ac37f4368e |
| ct72_omni_geo.sh | evaluation/timing/run_physx_omni_geometry.sh | e537a963cb23f9e43b2449cd9e82dc35d2f754d128f0ff8cb365e86dd6227de4 |
| ct72_setup.py (lane partition, PartCrafter replay) | evaluation/timing/setup_timing_run.py | ad1e4b22f72e31a55ce03fdf9c6688b3cc8de98f5f7d24cb667fb06fc342ec3e |
| ct72_summarize.py | evaluation/timing/summarize_clean_timing.py | 28ca958e60f7025d6af8048c7432bceb13c62d985725aea16e8c05d05ee2a9ad |

### 200-input run

| Executed file (role) | Published path | sha256 of the executed file |
|---|---|---|
| run setup (inputs, lanes, method configurations) | evaluation/timing/make_timing_run.py | e4970f25ff70c547a6e0fadbfaceb6ff9d992716bfe8c8e9d85e6eed1b577922 |
| physics-only Kit experience | evaluation/timing/make_timing_run.py (`kit`) | 0351c2537a788e8f021059dfd63ede23dd3792f139c4c73f19cfe3616fe6d1c8 |
| job list | evaluation/timing/plan_timing_jobs.py | e9eeac2031314553e3835b4cee8f8cde896cb00a02048e4d5055fbdba62985ba |
| job runner | evaluation/timing/run_timing_job.sh | 02098c610487042b0da75334e56bddf450027a48fff8fc6745f82798b12d076c |
| shared shell functions | evaluation/timing/timing_common.sh | f12c706a4c768df93641f3a5327cdf3031e40dc484a3b4f9468058728fb44f5a |
| AffordCraft shard runner | evaluation/timing/run_timing_shard.sh | 9732a59c7fc5348e94a14f13b1a0608f6c026a38fc7dff944d06ef5383520d79 |
| AffordCraft shard preparation (run of the configuration with cached timeouts) | evaluation/timing/prepare_timing_shard.py | f2c08f5f2a1f73ef3e6dae999b67a8bb2cc2fddad48860e176cc5cc6cf4c4a6f |
| AffordCraft shard preparation (run of the other configurations; the same without timeout records) | evaluation/timing/prepare_timing_shard.py | 3c6273746a61d3f4c77db5121db7423aaabd6113fac2294a600709eda2a42c2e |
| gate job | evaluation/timing/run_timing_gate_job.sh | 7da7fa9627d93c7a1d42337252dedc697e642baca6101eae53902301e9591c66 |
| one-time costs | evaluation/timing/measure_one_time_costs.sh | 418a622fd0a1b58f1008c9efe4805e4bd862692eb0c1d5cf660cb7ca7f2bfca3 |
| summarizer | evaluation/timing/summarize_timing_run.py | 8571433e441132a77d4167faecd9cd24bb5c9d83cce0866bfa359b54dfcc4d7d |
| PhysX-Anything lane driver | evaluation/timing/run_physx_anything_lane.sh | 8064bd46aba3821483522eba67502f987458c795c04aeb77e4bf929594c4dcd7 |
| PAct lane driver | evaluation/timing/run_pact_lane.sh | 4dd97dcb451e1ba07f3c0d44763fb158d5120b65ecb8f6644fde91d1023f3597 |
| PartCrafter lane driver | evaluation/timing/run_partcrafter_lane.sh | fb7eab75fa4ea7949fb79b7f50dc3405ba551e592d72bbe8c62eeab46efffcca |
| TRELLIS.2 lane driver | evaluation/timing/run_trellis2_lane.sh | 5fc22bd4dfd5f4b67360eb004e367d9dd9f68328e8ec94252f36854d497c74cc |
| PhysX-Omni representation driver | evaluation/timing/run_physx_omni_representation.sh | 5f8d74e7ec47038528c0e778fde63d8b11e3bd47895113565aa3fd1741075fcb |
| PhysX-Omni geometry driver | evaluation/timing/run_physx_omni_geometry.sh | 280a527f8d4141b9f98da7aa38b442c22d92a23af4101bde09eec2abb77d17c0 |
| timeout-record derivation | evaluation/timing/derive_timeout_consults.py | 76d824218bf65b668c8535803f39b37ffa667fbc7f31ffe0649f8d2ee73f4c57 |
| timeout-record builder | evaluation/timing/build_timeout_records.py | 103391d090d2f22eee5e315f772d76244255ddf9e7bda55b43c34112e90946bc |

### Memory run

| Executed file (role) | Published path | sha256 of the executed file |
|---|---|---|
| process sampler | evaluation/timing/sample_memory.py | 930174a5da7f658d121bf3aba8ee8f45fee2e87265031792434455fded95f9ef |
| summary | evaluation/timing/summarize_memory_run.py | 122fbe90423c85f491701f785f1cb681e27ec34e7a6cb05916a9e2044bdb2b28 |
| start script (refusal checks, machine record) | evaluation/timing/start_memory_run.sh | 0a54fdb1073518df2e2f3a9a83f26633b6716e7280f4a023d10f05f23052fa77 |
| 200-input summarizer (per-input records, PhysX-Omni representation) | evaluation/timing/summarize_timing_run.py | 8571433e441132a77d4167faecd9cd24bb5c9d83cce0866bfa359b54dfcc4d7d |

The jobs ran a copy of the 200-input run's job runner and drivers (table above).
