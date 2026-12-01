# heldout_objects/ -- policy study on held-out objects

Is a policy trained on the method's asset for an object it has never seen (built from a photograph of that object) better
on the object itself than one trained on a random library entry of the same category and mechanism, or on an external
method's asset?

Paper: Appendix "Additional policy studies", paragraph "Held-out objects"; tables "Held-out simulated objects: policy
success" and "Held-out simulated objects: asset errors"; summarised in Section "Manipulation with constructed assets". The
modules shared with the unseen-asset study are imported from `../unseen_assets/` (see its README for the shared files and
the environment variables).

## Design

- **Objects**: PartNet-Mobility entries with a door or drawer that the part rule can use (door: vertical hinge; drawer:
  horizontal slide), outside the development entries and outside every library entry the method delivered, taken in
  sha256 order within category quotas (`select_objects.py`). First set: 15 objects. Second set: 50 objects, quotas in
  proportion to the first set's composition, from the candidates the first selection did not try
  (`second_set_candidates.py`). Together: storage furniture 7 + 26, tables 3 + 13, refrigerators 2 + 9, microwaves 3 + 2.
- **Size**: the median of the method's confident (>= 0.65) size estimates for the category on the main campaign's
  photographs, times a fixed log-uniform factor in [0.8, 1.25] per object; every source of an object shares the scale that
  fits the object to the workbench.
- **Photographs**: the object's own textured mesh rendered from a viewpoint, background and lighting unlike the library
  previews (`render_inputs.py`).
- **Retrieval exclusions**: the object, entries with the same mesh, and every entry whose preview feature has a similarity
  above 0.9 to it (0.8 in a sensitivity run) (`method_inputs.py`, `mesh_hash.py`).
- **Method**: this repository's `affordcraft/` package in the configuration of Appendix "Selection with more to check":
  `ConstructionPolicy(selection_checks=True)` (task verification, per-input time budget, movable parts shown to the selector;
  every other field at its default, `cache_timed_out_levels=False`). One run with the category-only instruction (`ours`) and
  one naming the part (`ours_part`); `_t080` runs with the stricter exclusion (`run_method.py`).
- **Sources per object**: `gt` (the object itself, upper bound), `ours`, `ours_part`, `ours_t080`, `ours_part_t080`, the
  control `rand1est` / `rand1estp` (the first random entry of the same category and mechanism, outside the exclusions, built
  with the method's size estimate from that photograph under the same instruction and with the method's scaling rule;
  `control_entries.py`), `rand1` (same entry at the category median size), `rand1def` (same entry in library units), and on
  the first set the external methods (PAct, PhysX-Anything). Identical sources share one head (`same_as`).
- **Policy**: 20 teacher demonstrations per source task (seeds 20000 onward, at most 40 attempts); one head per source (the
  head of the composed-scene study, 8,000 steps, final checkpoint), evaluated on the object's own task from 10 initial
  states (seeds 910000-910009), tick budget 1.5 x p95 of the object's passed teacher episodes (300 to 600). A source without
  a policy (no part of the needed kind, no asset, or no teacher success) counts as 10 failures.
- **Statistics**: paired by object; 95% interval from resampling objects, sign-flip test, Holm over the two instructions
  (`ours - rand1est`, `ours_part - rand1estp`); per set and over all 65 objects (`pooled_contrasts.py`, with a Stouffer
  combination of the two sets as a check). Sensitivity: without the four first-set objects also used to tune the teacher,
  the stricter exclusion, render failures counted as failures.
- **Category-random control**: per object, the first entry of its category (any mechanism) that builds, in sha256 order,
  with the method's size estimate, the same tasks, demonstrations, training and evaluation as the control; built with the
  decomposition level caps x1.25 and a 2,500 s budget (`materialize_longer_caps.py`), for this control only. Its heads and
  the method and control heads of the first set are evaluated in one stage (`category_random_eval.py`).

Results of the study: with the category-only instruction, 34.9% (method) and 36.6% (control) of the episodes on all 65
objects, differences +18.0, -7.6 and -1.7 points on the set of 15, the set of 50 and all 65 (Holm-corrected p = 0.27, 0.61
and 1.0); category-random entries 7.1%, the method's assets 34.8% when evaluated alongside them (difference +27.7 points,
95% interval 15.9 to 40.0, sign-flip p < 0.001); the held-out object itself 64.5%.

## Files

| File | Role |
|---|---|
| `select_objects.py` | held-out objects, their metric-size builds, the random same-category entries; `gt.json` |
| `second_set_candidates.py` | candidate list and quotas of the second set |
| `mesh_hash.py` | same-mesh table of PartNet-Mobility (`partnet_mesh_hash.json`) and duplicate report |
| `render_inputs.py` | photographs of the objects (nvdiffrast), then the method inputs |
| `method_inputs.py` | method inputs per object and instruction, with the retrieval exclusions |
| `run_method.py` | the method on the inputs, library minus each input's exclusions |
| `control_entries.py` | control builds `rand1est` / `rand1estp` |
| `source_tables.py` | per-object sources, asset errors (`metrics`) and the policy task table (`tasks`) |
| `run_study.py` | driver: rebuild, render, method runs, controls, metrics, tasks, admission, demonstrations, dataset, heads, evaluation, summary |
| `pooled_contrasts.py` | the two sets alone and pooled (`pooled_summary.json` in the second set's root) |
| `paper_numbers.py` | numbers of the two tables over 15, 50 and 65 objects, from the two summaries |
| `category_random.py` | category-random control: pools, draw and builds, tasks |
| `materialize_longer_caps.py` | the builder with the five level caps x1.25 (category-random control only) |
| `category_random_eval.py` | one evaluation stage: category-random heads of both sets, first-set method and control heads again |
| `category_random_analysis.py` | method minus category-random entry per set and pooled; longer-caps sensitivity; secondary items |
| `category_random_interval.py` | category-random success over 65 objects with the per-source interval of `paper_numbers.py` |
| `category_random_skips.py` | the main contrast without the objects whose draw skipped an entry |
| `category_share.py` | expectation for a category-only draw from the category shares; `--reevaluated-first` takes the first set's method success from the re-evaluation of the category-random evaluation (the basis of that comparison) instead of the first set's own evaluation; with it the difference at the expected share is +22.7 points, the paper's number |
| `part_kind_split.py` | category-random control split by whether the drawn entry has a part of the needed kind (13 of the 65 objects, against 54 for the method's assets), with both sources' success on those objects (35.4% and 24.6%) and on the others; the method's success on the first set is that of the re-evaluation, as in the paper's paragraph |
| `external_methods.py`, `external_gate.py`, `run_external_generation.sh`, `run_external_gates.sh` | external methods on the first set's photographs: run root, generation, adapted gate, status |

## Pipeline

`RT=$AFFORDCRAFT_RUNTIME_PYTHON`, `R=$POLICY_STUDIES_ROOT`, `F=$R/heldout/first`, `S=$R/heldout/second`,
`C=$R/heldout/category_random`. The pools (`$R/pools/`) come from `../unseen_assets/inventory_assets.py`.

```bash
# 0. same-mesh table (read through POLICY_MESH_HASH)
$RT mesh_hash.py $R/heldout/partnet_mesh_hash.json
# 1. first set: selection and builds, then the stages of the driver
$RT select_objects.py $F --campaign-records <per-case records of the main campaign> --workers 2
$RT run_study.py rebuild --gpus 0 --root $F          # builds that failed without counting, built again
$RT run_study.py render --gpus 0 --root $F           # HELDOUT_RENDER_PYTHON
$RT run_study.py affordcraft --gpus 0,1,2,3 --root $F  # four method runs (AFFORDCRAFT_SELECTOR_PYTHON)
for s in controls metrics tasks admit demos dataset train specs eval summary; do
  $RT run_study.py $s --gpus 0,1,2,3,4,5,6,7 --root $F
done
# 2. second set: candidate list, selection, the same stages
$RT second_set_candidates.py $R/heldout/second_candidates.json --first $F/gt.json --tried $F/gt_before_rebuild.json
$RT select_objects.py $S --candidate-list $R/heldout/second_candidates.json --workers 2
#    then run_study.py rebuild ... summary with --root $S, as above
$RT pooled_contrasts.py $F $S
$RT paper_numbers.py $F $S
# 3. category-random control
$RT category_random.py pools $C/pools.json --first $F --second $S
for v in first second; do
  $RT category_random.py build $C/$v --set $v --workers 32
  $RT category_random.py tasks $C/$v --set $v
  for s in admit demos dataset train; do $RT run_study.py $s --gpus 0,1,2,3,4,5,6,7 --isaac-per-gpu 2 --root $C/$v; done
done
OMP_NUM_THREADS=8 $RT category_random_eval.py run --service-gpus 0,1,2 --isaac-layout 3:3,4:3,5:3,6:3,7:3
$RT category_random_analysis.py
$RT category_random_interval.py $C/summary.json $F $S
$RT category_random_skips.py $C/summary.json
$RT category_share.py $F $S                        # or with --reevaluated-first $C/summary.json
$RT part_kind_split.py $C/summary.json $F $S
# 4. external methods on the first set: a timing run root of evaluation/timing/ with physx-anything/ and pact/ configured
#    and kitexp/ written (make_timing_run.py configure, kit); the lane drivers of evaluation/timing/ then run on $F/ext/run
$RT external_methods.py setup $F --timing-run <timing run root>
bash run_external_generation.sh $F 0,1,2,3
$RT external_methods.py grounding $F
bash run_external_gates.sh $F 0 1
for s in metrics tasks admit demos dataset train eval; do $RT run_study.py $s --arm ext --gpus 0,1,2,3 --root $F; done
```

Thread settings of the reported category-random run: `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` = 8 for
admission, demonstrations, training and evaluation, 16 for the dataset stage.

## Data layout (`$POLICY_STUDIES_ROOT/heldout/`)

```
partnet_mesh_hash.json
first/, second/     gt.json (objects, random entries, near-duplicates), builds/, inventory/, photos/ (renders and method
                    inputs), affordcraft_run*/ (method runs), controls.json, asset_metrics/, tasks/, teacher/, dataset/,
                    heads/, eval/, summary.json, summary_per_gt.json; first/ext/ = external methods (run/ = run root of
                    the lane drivers: inputs/, physx-anything/, pact/, kitexp/; gates/, lists/, grounding_heldout.json,
                    status.json)
category_random/    pools.json; first/, second/ (randcat.json, builds/, inventory/, tasks/, teacher/, dataset/, heads/);
                    eval/, eval_tasks.json, eval_jobs.json, summary.json
```

## Environment variables

Those of `../unseen_assets/README.md`, plus:

| Variable | Meaning (default) |
|---|---|
| `HELDOUT_RENDER_PYTHON` | interpreter with torch, nvdiffrast and trimesh for `render_inputs.py` (`$AFFORDCRAFT_RUNTIME_PYTHON`) |
| `POLICY_TIMING_RUN` | default of `external_methods.py --timing-run`: run root of the timing run of `evaluation/timing/` |
| `TIMING_ROOT`, `TIMING_GPU_RULE`, `TIMING_SAMPLE` | set by `run_external_generation.sh` for the lane drivers: `ext/run`, `allocation` (skip a lane with a wall record, exit 75 while the GPU is not free), `ext/run/inputs/sample.json` |
| `PHYSX_ANYTHING_RUN`, `PHYSX_ANYTHING_INPUT_SET` | set by `run_external_generation.sh`: `ext/run/physx-anything` and the input set of `ext/run/inputs/plan.json` |
| `PACT_LANE_RUNNER` | set by `run_external_generation.sh`: `ext/run/pact/code/lane_runner.py --run-id <run_id of pact/configuration.json>` |
| `GATE_MAT_SLOTS` | builder slots of the gate pipeline (set by `run_external_gates.sh`, default 4) |
| `EXP_PATH` | Kit experience of the gates (set by `run_external_gates.sh` to `ext/run/kitexp`, the timing run's physics-only experience) |

The lane drivers also read their own variables (interpreters, checkpoints, official code; `evaluation/timing/README.md`).
The PhysX-Anything lane record reads `$AFFORDCRAFT_RUNS/inputs/subset_200_inputs.json`
(`baselines/physx_anything/common.py`).
| `AFFORDCRAFT_BUILD_THREADS` | builder threads of the method runs (set to 8 by `run_study.py affordcraft`) |

## External dependencies

- Isaac Sim 5.1 (teacher, evaluation, gates) and OpenVLA-OFT (heads), as in `../unseen_assets/`.
- The method package of this repository: `affordcraft/` (grounding, retrieval, selection, build, repair, physics gates),
  `scripts/materialize_asset.py` (builder); the Qwen3-VL selector and the visual index of the main campaign.
- PartNet-Mobility (`PARTNET_MOBILITY_DATASET`), torch + nvdiffrast + trimesh for the renders.
- External methods: the lane drivers of `evaluation/timing/` (`run_physx_anything_lane.sh`, `run_pact_lane.sh`,
  `timing_common.sh`), the gate pipeline `evaluation/gate/external_gate_pipeline.py`, and a timing run root from which
  `external_methods.py setup` copies `physx-anything/code` and `pact/code` (the wrappers of `baselines/`), their
  `configuration.json`, and `kitexp/`.

## Changes from the executed version

- Paths: machine paths became environment variables (`../unseen_assets/study_paths.py`) or command-line arguments; inputs
  that were read from fixed locations (the two sets' roots, the main campaign's per-case records, the timing run) are
  arguments. The renderer's default GPU is 0.
- Names: files, functions, variables, options, output keys, output file names and log text use neutral names; the two sets
  are tagged `first` and `second` in outputs (the sort order of object keys is the same, so resampling draws are the same);
  hash keys, task ids and data ids are unchanged.
- Method: this repository's package with `ConstructionPolicy(selection_checks=True)`; the run records the policy's fields
  (two more than the executed method version, which had these settings built in).
- Method inputs: `target_noun` is the object's catalog category, as for the second set; the first set's executed inputs
  carried the instruction noun there.
- External methods: the published lane drivers (`evaluation/timing/`) and gate (`evaluation/gate/`) run on the run root that
  `external_methods.py setup` writes; the run root and input set of PhysX-Anything and PAct's run name reach the code as
  `PHYSX_ANYTHING_RUN`, `PHYSX_ANYTHING_INPUT_SET` and `lane_runner.py --run-id`, instead of edits of the copied code. The
  input manifest is `inputs/input_manifest.jsonl`, the name `run_pact_lane.sh` reads. The PhysX-Anything lane record names
  the registered subset file of `$AFFORDCRAFT_RUNS/inputs/`, where the executed record named this run's sample.
- Category-random builder: the level caps x1.25 are applied in memory before the repository's builder runs, instead of a
  copy of the builder code with the caps edited; the build record names this builder.
- Second-set candidates: the composition of the first set is read from its `gt.json`; checks of the executed values (quotas
  23 / 10 / 7 / 10, 213 / 43 / 31 / 4 candidates) are not in the code.
- Removed operational code: waits for free GPU memory, builder slots and start gate, out-of-memory guards and layout
  step-downs, a load sampler, comparison of source files with another copy, a builder smoke test, deployment, copying and
  backup steps.
- Not included: sweeps that ran episodes again after infrastructure faults (wall-clock timeouts; camera-annotator or
  policy-service out-of-memory errors). In the reported runs these episodes were run again; a fresh run records them as
  they end.
