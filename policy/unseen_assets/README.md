# unseen_assets/ -- policy study on unseen library assets

Does a policy head trained on more of the method's assets succeed more often on library assets it has never seen, and does
it matter that the training assets are the ones the method chose rather than random library entries of the same category
and mechanism?

Paper: Appendix "Additional policy studies", paragraph "Unseen library assets"; tables "Success on held-out library assets"
and "All heads on held-out library assets"; summarised in Section "Manipulation with constructed assets". The modules shared
with the held-out-object study (`../heldout_objects/`) live in this folder.

## Design

- **Assets**: every asset the method delivered that passed the physics gate, one per library entry (`pass_assets.json`),
  minus the development entries. Three task types: close a door (vertical hinge), close a drawer, push a rigid object into a
  marked goal region; one task per asset, made by fixed geometric rules (`task_rules.py`): operated part, workcell fit
  (uniform scale <= 1), front turned to the robot.
- **Split**: entries whose retrieval-index preview features have a cosine similarity above 0.9 form clusters (single
  linkage); whole clusters go to the held-out side in sha256 order until each type has at least 20 held-out assets
  (door 43 training / 27 held-out, drawer 42 / 22, pushing 67 / 20 tasks).
- **Admission**: 3 teacher episodes per asset (seeds 10000-10002); an asset is admitted when at least 2 succeed.
- **Heads**: the head of the composed-scene study (`../scenes/vla_head/`: frozen OpenVLA-OFT features, two camera
  streams, recurrent head, 24,000 steps, final checkpoint); one multi-task head per (draw, level). Levels N = 1, 5, 10, 20,
  40 training assets per type (all admitted ones where fewer), 3 draws (random asset orders from sha256, nested sets).
  Primary curve: 120 teacher demonstrations per type, split evenly over the N assets. Secondary curve (draw 0 only):
  10 demonstrations per asset. Untrained reference: the N = 40 head of draw 0 at its initial weights.
- **Evaluation**: every admitted held-out asset from 3 initial states (seeds 900000-900002); tick budget per type
  max(300, 1.5 x p95 of the passed admission episodes), at most 600. No checkpoint or episode is selected on held-out data.
- **Control**: each admitted training asset is paired with a random library entry of the same category and mechanism, built
  by the same builder with the size estimate that asset got and turned into a task by the same rules (`control_entries.py`);
  its match is the first such entry the teacher admits. Same demonstrations per asset, heads, held-out tasks and tick
  budgets (primary curve only).
- **Statistics**: render failures are left out of the denominators (and also reported counted as failures). Primary
  contrasts: N = 40 minus N = 1, and the method minus the control at N = 40, paired over held-out assets (bootstrap
  interval, sign-flip test, Holm over the two).

Result in the paper: 46.5% of the episodes with up to 40 training assets per type against 28.7% with one (difference 17.8
points, 95% interval 11.8 to 23.7, Holm-corrected p = 0.0002); with the control's entries 49.4% at 40 (difference -3.0
points, -9.1 to 2.8, Holm-corrected p = 0.36).

Development entries: `task_rules.DEV` lists 34 entries, those of the single-asset tasks and of the composed scenes. 28 of
them are in the pool of delivered assets and are removed there (the 28 entries named in the paper); the other 6 are not in
the pool.

## Files

| File | Role |
|---|---|
| `study_paths.py` | locations and interpreters, from environment variables (both studies) |
| `inventory_assets.py` | pools: `pass_assets.json` (delivered assets) and `gt_candidates.json` (PartNet-Mobility doors and drawers, used by `../heldout_objects/`) |
| `usd_describe.py` | joints, semantics and bounds of a USD asset (needs `pxr`) |
| `near_duplicates.py` | retrieval-index similarity and same-mesh tables |
| `task_rules.py` | part rules, workcell fit, development entries (`DEV`) |
| `make_tasks.py` | task table and training / held-out split; `--bake` writes the rescaled USDs |
| `task_from_entry.py` | the task of one library entry by the rules of `make_tasks.py` (used by the controls) |
| `check_task_from_entry.py` | check: `task_from_entry.py` reproduces every task of the table |
| `exclusions.py` | every pool entry without a task and the rule that left it out |
| `builder_runs.py` | builder runs with a load record; which failed builds count (both studies) |
| `control_entries.py` | control candidates, their builds and tasks |
| `run_study.py` | driver: bake, admission, plan, demonstrations, dataset, heads, evaluation, summary |
| `study_common.py` | stages shared by both studies: Isaac workers, teacher top-up, dataset, features, heads, policy services, statistics |
| `worker.py` | one Isaac worker: runs a shard of episodes through `teacher_runner.py` |
| `teacher_runner.py` | Isaac Sim 5.1 episode runner: scripted teacher (door, drawer, push primitives) or policy mode |
| `task_table.py`, `task_eval.py` | task table loader and independent success check of the runner |
| `train_head.py` | trains one head on a list of cached episodes |
| `serve_multihead.py` | policy service holding many heads on one GPU |

## Pipeline

Interpreters: `RT=$AFFORDCRAFT_RUNTIME_PYTHON` (trimesh, numpy, `pxr`), `R=$POLICY_STUDIES_ROOT`. The drivers start Isaac
workers with `AFFORDCRAFT_ISAAC_PYTHON` and feature caching, training and policy services with `OPENVLA_OFT_PYTHON`.

```bash
# 1. pools: delivered assets (main campaign first) and PartNet-Mobility door/drawer candidates
$RT inventory_assets.py $R/pools --inputs <main campaign inputs.json> --source main=<per-case records glob> [--source ...]
# 2. task table and split, rescaled USDs; reports
$RT make_tasks.py $R/pools/pass_assets.json $R/tasks --bake --heldout 20 --cluster-tau 0.9
$RT exclusions.py
$RT check_task_from_entry.py
# 3. method arm (or: run_study.py all, which runs admit to summary)
$RT run_study.py bake --gpus 0
for s in admit plan demos dataset train specs eval summary; do
  $RT run_study.py $s --gpus 0,1,2,3,4,5,6,7 --isaac-per-gpu 6
done
# 4. control: candidates and their tasks, then the same stages with --arm ctl (admit builds more candidates when needed)
$RT control_entries.py $R/unseen_control --workers 4
for s in admit plan demos dataset train eval summary; do
  $RT run_study.py $s --arm ctl --gpus 0,1,2,3,4,5,6,7 --isaac-per-gpu 6
done
```

Thread settings of the reported heads and evaluations: `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` = 8.

## Data layout (`$POLICY_STUDIES_ROOT`)

```
pools/pass_assets.json, pools/gt_candidates.json
tasks/            task table (tasks.json, task_meta.json with the split), baked/ rescaled USDs, exclusions_by_entry.json
unseen/           method arm: admission, plan.json, teacher/, dataset, heads/, eval/, summary.json; ctl/ = control arm
unseen_control/   control candidates: build requests, builds, inventory/, slot state, tasks.json, task_meta.json
heldout/          held-out-object study (see ../heldout_objects/README.md); partnet_mesh_hash.json
```

## Environment variables

| Variable | Meaning (default) |
|---|---|
| `AFFORDCRAFT_RUNS` | run root (`runs`) |
| `POLICY_STUDIES_ROOT` | data of both studies (`$AFFORDCRAFT_RUNS/policy_studies`) |
| `AFFORDCRAFT_PROJECT_ROOT` | asset sources; relative catalog paths resolve here (`workspace`) |
| `AFFORDCRAFT_CATALOG` | library catalog (`$AFFORDCRAFT_PROJECT_ROOT/catalog/catalog.json`) |
| `AFFORDCRAFT_INDEX` | visual retrieval index: `candidate_ids.json`, `features.npy` (`$AFFORDCRAFT_PROJECT_ROOT/index/visual-large-001`) |
| `PARTNET_MOBILITY_DATASET` | PartNet-Mobility `dataset/` folder (`$AFFORDCRAFT_PROJECT_ROOT/partnet-mobility/dataset`) |
| `POLICY_MESH_HASH` | same-mesh table of `../heldout_objects/mesh_hash.py` (`$POLICY_STUDIES_ROOT/heldout/partnet_mesh_hash.json`) |
| `POLICY_BASE_CONFIGURATION` | head configuration of the composed-scene study (`$AFFORDCRAFT_RUNS/scenes_vla/vla/training_configuration.json`) |
| `FRAMEWORK_LABEL` | label recorded as `scene_framework` in a head configuration, as `../scenes/post_train.sh` (`framework_v20`) |
| `AFFORDCRAFT_RESCALE_USDA` | uniform USD rescaling helper, called as `HELPER SRC SCALE DST` (`rescale_usda.py`) |
| `AFFORDCRAFT_FRANKA_USD` | flattened local copy of the Isaac Sim Franka USD (`franka_flat.usd`) |
| `AFFORDCRAFT_RUNTIME_PYTHON` | interpreter for builds and CPU stages (current interpreter) |
| `AFFORDCRAFT_ISAAC_PYTHON` | Isaac Sim 5.1 interpreter (`python`) |
| `AFFORDCRAFT_SELECTOR_PYTHON` | interpreter that serves the method's selector (`../heldout_objects/run_method.py`) (current interpreter) |
| `OPENVLA_OFT_PYTHON` | OpenVLA-OFT environment: feature cache, training, policy services (`python`) |
| `POLICY_BUILD_NICE` | nice level of a builder process (19) |
| `POLICY_BUILD_PRIORITY` | `1`: builds run above every other job's CPU priority and count as calm |
| `POLICY_TASK_TABLE` | set by `worker.py` for `teacher_runner.py` (task table of the shard) |

`teacher_runner.py` also reads `SR_*` switches (diagnostics of the runner); none is set in the study.

## External dependencies

- Isaac Sim 5.1 (teacher runner and workers), with a flattened Franka USD.
- OpenVLA-OFT and its checkpoint, through the head code of `../scenes/vla_head/` (`build_dataset.py`, `pipeline_steps.py`,
  `cache_features.py`).
- The method package of this repository: `scripts/materialize_asset.py` (builder) and `affordcraft/` (request contracts,
  installation evidence).
- Python packages: numpy, trimesh, `pxr` (USD), torch.

## Changes from the executed version

- Paths: machine paths became environment variables (`study_paths.py`) or command-line arguments; default input and output
  locations follow the data layout above.
- Names: files, functions, variables and some options, output keys, output file names and log text use neutral names; hash
  keys, task ids and data ids are unchanged, so draws, splits and orders are the same.
- Removed operational code: waits for free GPU memory before starting workers, services and feature shards; builder slots,
  start gate and out-of-memory priority of build processes; out-of-memory guards and layout step-downs; splitting one
  evaluation across several processes; stop files; deployment, copying and backup steps.
- Not included: sweeps that ran episodes again after infrastructure faults (episodes cut by a wall-clock timeout, at most
  three times; episodes whose recorded error was a camera-annotator or policy-service out-of-memory error, once). In the
  reported runs these episodes were run again; a fresh run records them as they end.
- Builder: builds call this repository's `scripts/materialize_asset.py`; the load record of a build is written as
  `build_record.json`.
- Heads: `train_head.py` shuffles the asset order once before the round-robin over assets; the reported heads were trained
  this way.
- The episode runner is published as the generated file; the generator is not.
