# task_readiness/actuation/ -- actuation test

Purpose: test in simulation whether the movable parts of every accepted asset move and can be opened and closed by an
arm (paper appendix "Task readiness: human annotation and actuation test", paragraphs "Actuation test" and
"Results"; the Moves, Opens and Ready columns of the task-readiness table). The test runs in the gate's simulator (Isaac
Sim 5.1, the asset's own support and mounting) on every accepted asset with a movable joint, in two stages.
All thresholds and rules are in `criteria.json`.

## Protocol

**Stage 1: joint actuation** (`stage1_joint_actuation.py`). The USD is opened as the physics worker opens it (session
layer only, the asset's floor and support role, dt = 1/120 s) and settles for 1 s. Each enabled revolute or prismatic
joint (at most 32 per asset, largest moving part first; continuous joints and ranges over 360 deg within +-90 deg of the
start) is driven by a PhysX acceleration-type position drive with gravity compensation to its upper and then its lower
limit and back (120 deg/s or 0.3 m/s, 0.5 s hold at each end) while the other joints hold. A joint **moves** if the
simulation stays finite, it sweeps at least 80 % of its limit range, and the grounded side shifts by at most 5 cm and
5 deg; it is **clean** if the new penetration of the moving part into the rest of the asset (point in convex hull on the
collision hulls, against the rest state) stays within 2 cm; its travel is **enough** if it then sweeps at least 30 deg or
5 cm. Ranges below 0.5 deg / 0.5 mm are not driven.

**Stage 2: opening and closing with the gripper attached to the handle by a ball joint** (`stage2_open_close.py`).
Tested joints (`select_stage2_joints.py`): every joint that moves in stage 1, has finite limits and can open by at least
20 deg or 5 cm from its stage-1 rest position (a rest within 0.5 deg / 1 mm of a limit counts as at the limit; 1e-6
margin), up to six per asset, largest moving part first. A fixed-base Franka Panda stands outside the region the part
sweeps; the gripper centre is attached to the handle by a ball joint (position only; hand and fingers do not collide with
the asset, the other arm links do); a free-standing asset is held at its start pose. Up to three stances are tried, each
only if the IK arm poses at the start, middle and end of the path keep every arm link clear of the asset (Lula collision
spheres against the asset's collision hulls); an attempt whose gripper point is more than 2 cm off the handle after a
0.5 s settle is not counted. The arm follows the joint's own path under closed-loop IK (every 0.1 s, at most 0.06 rad per
step, the arm's own gains and torque limits) and takes the next step once the hand is within min(2 cm, 0.2 r) of its
target (r: handle distance from the axis; 2 cm for prismatic) and the joint has caught up. Stroke: a revolute part opens
by the smallest of the remaining travel to its limit, 90 deg, and the angle over which the handle moves 0.40 m; a
prismatic part by the remaining travel up to 0.40 m. **Success**: at least 80 % of the stroke opened and a return to
within 20 %. A diverged simulation is its own outcome (`sim_diverged`, not successful). In a stage-2 record, `status: ok`
only means that an attempt ran; the result is the `success` field. `no_reachable_placement` (no stance passes),
`no_valid_start` (every stance found starts off the handle) and `stroke_too_small` (opening stroke below the threshold:
not tested, outside the denominators) are separate statuses; `actuation_common.outcome` maps a record to its outcome.

**Scored joint.** The reference part is the part labeled in the photograph by the human annotation. Our assets: the
joints whose moving link carries a PartNet semantic label with a word of that part (`words()` of
`affordcraft/mechanism.py`, option words in `criteria.json`); external assets: the joints the annotators marked. Stage 1
scores "a joint of the reference part moves"; stage 2 scores "a joint of the reference part opens and closes" for doors,
drawers, lids, screens and sashes. Secondary metrics (all joints, main joint, per asset, per input) are in the
summaries.

**Tuning assets.** The thresholds of stage 1 were set on 160 assets and the protocol of stage 2 on 45 assets; every rate
is reported with and without them (`--tuning-runs`: the output directories of those assets).

## Files

| File | Content |
|---|---|
| `criteria.json` | thresholds and rules of both stages, reference part, reporting |
| `stage1_joint_actuation.py` | stage 1 (Isaac Sim 5.1) |
| `select_stage2_joints.py` | stage-2 jobs from stage-1 records |
| `stage2_open_close.py` | stage 2 (Isaac Sim 5.1) |
| `actuation_common.py` | sha256 of `criteria.json`, outcome of a stage-2 record, record loader |
| `summarize_stage1.py`, `summarize_stage2.py` | per-method summaries (JSON and Markdown) |
| `summarize_stage2_table1.py` | stage 2 on the assets of the Table 1 run |
| `table1_ready.py` | per delivery of the 200-input annotation set: stage-1 and stage-2 results, for the Ready column |

The selection and summary scripts refuse a criteria file whose sha256 differs from `CRITERIA_SHA256` in
`actuation_common.py` (the bytes of `criteria.json` with LF line endings).

## Running

```bash
A=evaluation/task_readiness/actuation
# stage 1: one process per GPU (or more), each taking every n-th job
$AFFORDCRAFT_ISAAC_PYTHON $A/stage1_joint_actuation.py --jobs jobs.jsonl --output $AFFORDCRAFT_RUNS/actuation/stage1 \
    --scratch /tmp/actuation --gpu 0 --worker 0 --workers 1
python $A/select_stage2_joints.py --run $AFFORDCRAFT_RUNS/actuation/stage1 --jobs jobs.jsonl --out stage2_jobs.jsonl
# stage 2
$AFFORDCRAFT_ISAAC_PYTHON $A/stage2_open_close.py --jobs stage2_jobs.jsonl --output $AFFORDCRAFT_RUNS/actuation/stage2 \
    --scratch /tmp/actuation --gpu 0 --franka $AFFORDCRAFT_FRANKA_USD
# summaries
python $A/summarize_stage1.py --runs $AFFORDCRAFT_RUNS/actuation/stage1 --jobs jobs.jsonl --inputs inputs.json \
    --coverage coverage.json --not-tested not_tested.json --tuning-runs <tuning stage-1 dirs> --tuning-ignore-methods pact \
    [--photo-labels photo_labels.jsonl --joint-ids joint_ids.jsonl --catalog $AFFORDCRAFT_CATALOG] --out stage1_summary
python $A/summarize_stage2.py --runs $AFFORDCRAFT_RUNS/actuation/stage2 --jobs stage2_jobs.jsonl \
    --stage1-runs $AFFORDCRAFT_RUNS/actuation/stage1 --stage1-jobs jobs.jsonl --inputs inputs.json --not-tested not_tested.json \
    --tuning-runs <tuning stage-2 dirs> --tuning-ignore-methods pact [--photo-labels ... --joint-ids ... --catalog ...] \
    --out stage2_summary
python $A/summarize_stage2_table1.py table1_stage2_jobs.jsonl table1_stage2 main=<stage-2 dir>[,<dir>...]
python $A/table1_ready.py --master <annotation set> --per-case <Table 1 run per-input records> --photo-labels ... \
    [--joint-ids ...] --table1-method <its method label> --stage1-runs ... --stage1-jobs ... --stage2-runs ... \
    --stage2-jobs ... --not-tested ... [--stage1-tuning-runs ... --stage2-tuning-runs ... --tuning-ignore-methods pact] \
    [--table1-stage1-runs ... --table1-stage1-jobs ... --table1-stage2-runs ... --table1-stage2-jobs ...] \
    [--added-stage1-runs ... --added-stage1-jobs ... --added-stage2-runs ... --added-stage2-jobs ...] \
    [--render-indexes ...] --out <dir>
```

A process that crashes on a job can be started again on the same output directory: finished jobs are skipped, and a
job that took the process down twice is recorded as `process_crash`. `--gpu` is Kit's active GPU (also the PhysX device
unless `--physics-gpu` names another CUDA device); `--kit-arg=--/path=value` passes a Kit setting. `--limit N` runs the
first N jobs; stage 2 `--debug` keeps the per-tick tracks of every attempt; `--ik-cap 10000` gives the second line of
`criteria.json` (`reporting.search_cap`). Stage-2 output directories given in order to the summaries: a later record
replaces an earlier one.

## Inputs

- Stage-1 jobs, one JSON object per line: `method`, `source_id`, `usd` (local path of an accepted USD; `.zst`
  is decompressed with `zstd` into `--scratch`), `sha256` (of the decompressed USD; checked), optional `condition`,
  `category`, `support_role`, `candidate_id` (library entry of our assets), `ref_joints` (joint prim names of the
  reference part: always tested). Stage-2 jobs (`select_stage2_joints.py`) add `joint`, `main`, `moving_size_m`,
  `opening_stroke`.
- Summaries: `inputs.json` of the annotation set (`{"inputs": [{input_id, target_noun, subset200}]}`), coverage
  (`{"methods": {method: {articulated_passes, missing_ids: [{source_id}]}}}`), not-tested lists (`{method: [source_id]}`:
  accepted articulated assets whose USD was not available), photograph labels (`{input_id, target_ok, part, part_text,
  motion}` per line), the annotators' joint ids (`{method, input_id, joint_ids}` per line), the library catalog
  (`semantic_parts` and source URDF of our entries).
- `table1_ready.py`: the annotation set (`subset200_ids.txt`, `deliveries.jsonl` with method label, input, render key,
  USD, candidate id; `inputs.json`), the Table 1 run's per-input records (`input_id`, `usd_sha256`,
  `selected_asset.expected_joint_axes_world`), the record directories above, optional render indexes of a GIF renderer
  (`{usd, status, gif, joints}` per line; the first index listing a USD wins).

## Outputs

- Stage 1: `<output>/results_w<k>.jsonl` (one record per asset: status, per joint `status`, `sweep_fraction`, `swept`,
  drifts, contacts, `interference_new_m`, `start`, limits, `moving_size_m`; `main_joint`), `<output>/assets/<method>/
  <source_id>.json` (the record plus body poses at rest and at the stroke ends of the rendered joints, joint metadata).
- Stage 2: `<output>/results_w<k>.jsonl` (one record per joint: `status`, `success`, `open_fraction`,
  `remaining_after_close`, `diverged`, stroke and its cap, handle and radius, stance search counters (`ik_checks`,
  `search_at_2000`), `attempts`, `uncounted_attempts`, `rest_below_threshold`, `code`, `code_sha256`, `criteria`).
- Summaries: `<out>.json`, `<out>.md`. `table1_ready.py`: `<dir>/table1_actuation.jsonl` (per delivery:
  `record_source`, `stage1_record`, `joints` with `moves`, `stage2_tested`, `stage2` outcomes, `tuning_stage1`,
  `tuning_stage2`, `ours_ref_joints`, `gif_joints`) and `<dir>/table1_actuation_summary.json`; the scoring of the human
  annotation reads `table1_actuation.jsonl` for the Moves, Opens and Ready columns.

Numbers on the records of the paper's run: `summarize_stage2.py` gives per joint 1,101/1,147 for our assets (96.0 %;
95.9 % without the tuning assets), at least one joint per asset 96.4 % (96.3 %), per input 33.2 % of the 2,000 inputs
and 30.0 % of the 200-input subset (28.9 %), and the rates of the other methods; `summarize_stage2_table1.py` gives 61 of
62 assets and 84 of 86 joints for the assets of the Table 1 run.

## Environment

Isaac Sim 5.1 python (`AFFORDCRAFT_ISAAC_PYTHON`; numpy, scipy, PyYAML) for the two stages, with `zstd` on the path for
compressed USDs; stage 2 also needs `AFFORDCRAFT_FRANKA_USD` (flattened local copy of the Isaac Sim Franka USD; or
`--franka`) and reads Lula's Franka description and collision spheres from the Isaac Sim installation. The selection
and summary scripts run with any Python 3 with numpy (`AFFORDCRAFT_RUNTIME_PYTHON`); the reference-part metrics import
`affordcraft.mechanism` from this repository and read the catalog (`AFFORDCRAFT_CATALOG` or `--catalog`).

## Changes from the executed version

- All scripts: comments, docstrings and printed text in English; Markdown reports translated; option names and some
  record keys and status values renamed to the stage names and terms used here (meaning unchanged); formatting with
  black.
- `stage1_joint_actuation.py`: a start-up re-launch with a preloaded file-watch library, specific to the executed
  machines (it ran only when that library sat next to the script), is removed; the articulation's scene name changed.
- `stage2_open_close.py`: the Franka USD path became `--franka` / `AFFORDCRAFT_FRANKA_USD`; the same start-up re-launch
  is removed; the session-layer prim names of the robot, the hold joint and the attachment changed; the `code` and
  `criteria` fields name the published files. In the paper's run most stage-2 records were written by a version of this
  script that differed in two points: it checked eligibility again from its own settled start (status
  `stroke_too_small`, not counted) and its stance search stopped at a fixed 2,000 IK checks. The 24 joints that this
  check left untested were then run with this script, whose records replace the earlier ones. The line with up to
  10,000 IK checks used `--ik-cap 10000` (for joints first run by the earlier version, that version with the same
  option).
- `select_stage2_joints.py`, the summaries and `table1_ready.py`: the criteria file is checked against the sha256 of
  `criteria.json` (the executed scripts compared it with a separately recorded hash); `--criteria` defaults to
  `criteria.json` next to the scripts. The asset order of the stage-2 job list keeps its salt so that job lists are
  identical.
- `actuation_common.py`: the executed module also held an earlier outcome rule, used only to compare the two; it is
  left out. `summarize_stage2.py` and `summarize_stage2_table1.py` no longer tabulate outcomes under that earlier rule
  next to the published one.
- Summaries: `words()` is imported from `affordcraft/mechanism.py` of this repository (same function and word tables as
  the executed method code).
- `table1_ready.py`: run directories, the Table 1 run's method label and condition, the catalog and the render indexes
  became options (the executed script had them as constants); a rewrite of USD path prefixes between machines is
  removed (only `.zst` is stripped); a comparison of the stage-1 rules with an earlier criteria file is removed.
- `criteria.json`: the thresholds and rules of the executed criteria file, keys renamed (`stage1_joint`,
  `stage1_metrics`, `stage2`, `part_option_words`); its history and the option texts shown to the annotators are left
  out; the stage-2 numbers (in the executed file only in the rule texts) are also listed in `stage2.thresholds`, and the
  time limits are stated.
- Not included: the job-list builders (they read the run directories of the paper's runs), launch and chain scripts
  (GPU and memory guards, CPU pinning, restarts, monitors), the renderer of the measured-motion GIFs shown to the
  annotators, failure audits, comparison and report scripts.

## Provenance

| Published file | sha256 of the executed file |
|---|---|
| `stage1_joint_actuation.py` | c58b970b8812267ed934ec98b7a7e86268414f1d9acfcb022e3401f7ad3f20a1 (also run: 73cd4d22ce00aaffb827e90c9f95f80f909c8a321b05f69259af6982df54b150, identical except the `--physics-gpu` and `--kit-arg` options; the first run over all accepted assets used a version without the `ref_joints` job field, whose jobs listed no reference joints) |
| `stage2_open_close.py` | cf4c3c5d518761718791a78a03849e9819543c6a77ee71db670e3cc789bf6789 (earlier version: 739e4961c1be4d2bf69fc529f75c19c80938e79b9578039c5ea484dfe6696c92; with the cap option: 848a6de0195c7f5d422c43f696c976fd7cd022d3b04e430ca959659e7e535a27) |
| `select_stage2_joints.py` | cab13b4c702784b4b002bf755832b3fd2a71c0bcc4d76307ee6c932ba08a2091 |
| `actuation_common.py` | be2c4347d0b0a201060b09ed4f9881ece6593f9616e623bde4a94b06e3e9b1fb |
| `summarize_stage1.py` | 206e79f4fbb180aa514ccb9887bc38adad957560726ab1a190e7b273751256d6 |
| `summarize_stage2.py` | 75b042152a17d981f45a4073eb8dfd81e48a3faef3d7862c9e9e15b747ce7b8d |
| `summarize_stage2_table1.py` | cca11e2e2f1d002af61c971833ec55c423d1fe1d90cb99a47a3d1fece6315d57 |
| `table1_ready.py` | b79f902e47a17672b2662c9ef8a38577366a7963dd31d4b78e8a23acd5929f34 |
| `criteria.json` | 5c2b423941c956e8fc93ecbb730226d1b07d966d8fea5f3c179cf0209762dfc6 |

On the records of the paper's run, the selection, the summaries and `table1_ready.py` give the same output as the
executed scripts, apart from the renamed keys, the criteria hash and the removed comparison with the earlier rule.
