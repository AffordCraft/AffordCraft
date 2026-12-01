# realrobot/ -- asset-to-motion conversion of the real-robot runs

Purpose: turn the asset the method built from an object's photograph into the numbers a robot program needs to open the
object's door or drawer or to pick the object up, and put them next to the same numbers measured on the real object
with a tape (gt). The paper's real-robot runs (Section 4.5 and the appendix "Real-robot experiments") use seven objects:
two drawer units (A and B), a storage cabinet, a mug, a bowl, a plate and a basket, in the four conditions below. The
robot control program that executes these numbers on the arm, the teaching of the object pose and the measuring and
checking tools are not part of this repository.

## What the conversion computes

`asset_to_motion.py` reads the asset data of each object (`<id>__ours.json` + `.npz`: the joints of the delivered asset
and its surface points with normals and link index; metres, z up) and writes one task file per object and condition.

- Joint choice (`nfrlib/register.py`): the joints the asset marks as carrying the instructed part and motion; when
  several do, the one at the instructed position (`part_position`: left or right as seen facing the front, top or
  bottom). Two words, e.g. "top right": the first word keeps the parts level with the extreme one (within max(3 cm,
  10 % of the object's height for top/bottom, width for left/right)), the second picks among those. No measurement of
  the real object is used.
- Object frame (`nfrlib/params.py`, `AssetModel.anchor`): seen from the side the part faces; x out of the front face
  (the most populated 1 cm slab of front-facing points), y to the right of a viewer facing it, z up; task numbers are
  given relative to the handle.
- Door (revolute joint): hinge side, handle-to-hinge distance (radius), depth of the axis behind the handle, opening
  axis, axis tilt from vertical, maximum opening (the joint range; 90 deg when the asset records none).
- Drawer (prismatic joint): opening direction and its angle to the face normal, maximum travel (the joint range;
  0.30 m when the asset records none).
- Pick, from the surface points: width along the finger closing direction (`close_along`: the narrow or the long side),
  height, open top (no broad surface over the middle above 0.6 of the rim height), wall thickness at the rim,
  footprint, and a side handle (`handle_numbers`: a part sticking out of the body on one side over at most 100 deg,
  with a gap to the body in at least three layers). `pick_plan` turns these numbers into the grasp with the `pick`
  section of `grasp_rule.json`: a body grasp up to 65 mm width, else a rim grasp of an open container with a known wall,
  else a handle grasp (handle thickness + 40 mm within the 85 mm opening, handle centre at most 5 cm below the top),
  else no grasp. The table applies the same rule to the tape measurements (gt row).
- Conditions (the paper's names in brackets):
  - `ours` (As built): the delivered asset as built.
  - `ours_scaled` (Scaled; `--scaled`): the delivered asset scaled uniformly so that its largest dimension equals the
    object's measured one.
  - `cross` (Other's; `--cross`): the delivered asset of another object of the same part group (the next member; see
    Scaling rules), scaled likewise to this object's measured largest dimension. In the runs the two drawer units use
    each other's asset; the storage cabinet is the only door and has no `cross`.
  - For `ours_scaled` and `cross` the asset's `asset_only_scale` is multiplied by k, and then the same code as for
    `ours` runs with the object's own entry of `objects.json`.
  - `gt` (Measured): no task file. The robot program takes the numbers of the object's `gt` entry in `objects.json` in
    place of the asset's: a drawer's travel (pulled straight out along the face normal); a door's hinge side,
    handle-to-hinge distance, depth of the axis behind the handle and largest opening angle (axis vertical); a pick's
    width, height, open top and wall thickness, with the same grasp rule. The tape measurements include no handle, so
    in this condition the mug is grasped at the rim. The `gt` row of `tasks_table.md` shows these numbers and, for a
    pick, the grasp the rule gives.

## Files

| File | Content |
|---|---|
| `asset_to_motion.py` | the conversion: task files and `tasks_table.md` |
| `nfrlib/params.py` | asset data loader (`AssetModel`, `Joint`), object frame |
| `nfrlib/register.py` | joint choice from the instruction |
| `nfrlib/geometry.py` | transforms and vectors |
| `grasp_rule.json` | `pick`: grasp rule read by `pick_plan`; `task`, `safety`, `success`: settings of the robot program in the runs (door opened by min(60 deg, maximum opening) at 4 deg/s, drawer by min(0.15 m, maximum travel) at 0.02 m/s, 2 s hold, 0.08 m retreat; commands at 50 Hz, stop above 25 N or 4 cm tracking error; a door or drawer succeeds when opening and closing complete without a stop and at least 80 % of the target opening is reached) |
| `scaling.py` | scale file of `ours_scaled` |
| `scaling_rule.json` | the scaling rule, copied into every scale file |
| `cross_rule.py` | cross file of `cross`: part groups, partners and k; the rule text is written into every cross file |
| `tests/` | tests on synthetic data |

## Running

```bash
R=realrobot
# scale file of ours_scaled: measured outer sizes + per-input records of the pipeline run on the objects' photographs
python $R/scaling.py --records per_input.jsonl --measured sizes.json --out scale.json
# cross file of cross: part groups and the asset data of their members
python $R/cross_rule.py --spec cross_spec.json --out cross.json
# task files and table (--partner-dir: the folders that hold the partners' asset data)
python $R/asset_to_motion.py --params asset_data --objects objects.json --out tasks --scaled scale.json \
    --cross cross.json --partner-dir asset_data other_asset_data
# tests
python -m pytest realrobot/tests
```

## Inputs

- Asset data, per object: `<id>__ours.json` (schema `affordcraft-asset-params/1`: `object_id`, `units` (m), `up`
  (+z), `asset_only_scale`, `bbox`, `vertex_extent`, `link_names`, `points_file`, `source` (`candidate_id`,
  `grounding.category`) and `joints`: per joint `name`, `type` (revolute, prismatic), `axis`, `origin` (a point on the
  axis), `open_sign`, `open_range` (rad or m), `part_label`, `matches_instruction`, `usable_range`, `handle` (`point`,
  `long_axis`, `source`), `outward_normal`, `moving_links`) and `<id>__ours.npz` (`points` and `normals` N x 3,
  `link` index into `link_names`, `handle` per-point mask, not read here). Optional `export_manifest.json`
  (`{"objects": [{"id", "conditions": {"ours": {"status", "failure"}}}]}`): an object without an asset gets a task file
  that declines with the reason. The exporter that writes these files from a delivered asset is not part of this
  directory.
- `objects.json`: `{"objects": [{"id", "task": "door" | "drawer" | "pick", "part_position", "close_along": "narrow" |
  "long" (picks, default narrow), "gt": {...}}]}`; gt of a door: `hinge` (left, right), `handle_to_hinge`,
  `axis_depth` (m), `max_open_deg`; of a drawer: `max_travel` (m); of a pick: `width`, `height` (m), `container`,
  `wall` (m or null). Other fields are ignored here.
- `scaling.py`: measured outer sizes (`{"source": "...", "objects": {"<id>": {"width", "depth", "height"}}}`, m) and
  the per-input records of the pipeline run on the objects' photographs (JSON lines with `input_id` = prefix + object
  id (`--id-prefix`, default `franka_`), `status`, `selected_asset`, `grounding.size_m`, `failure_reason`; a later
  record of an input replaces an earlier one).
- `cross_rule.py`: `{"groups": [{"name", "members": [{"id", "photo", "params", "measured_max_m", "measured_source"}]}]}`
  (`photo`: file name of the object's photograph, which orders the members; `params`: path of the member's
  `<id>__ours.json`; `measured_max_m`: the largest measured outer dimension, m).

## Outputs

- `<out>/<id>__ours.json`, `<id>__ours_scaled.json`, `<id>__cross.json`. Door: `joint`,
  `part_label`, `handle_source`, `front_face` (width, height, depth), `axis_from_handle`, `open_axis`, `max_open_deg`,
  `hinge`, `handle_to_hinge`, `axis_depth`, `axis_tilt_deg`. Drawer: `joint`, `part_label`, `handle_source`,
  `front_face`, `open_dir`, `max_travel`, `tilt_deg`. Pick: `width`, `height`, `container`, `wall`, `footprint`, `top`,
  `rim`, `middle_spread`, `handle` (`found`, `reason`, `angle_deg`, `thickness`, `r_center`, `z_center`, `height`,
  `depth`, `layers_with_gap`, `points`). Every file has `task` and `source` (`kind`, `candidate_id`, `category`);
  scaled and cross files add `source.scaled_to_measured` (`measured_max_m`, `estimated_max_m`, `k`, `rule_sha256`: the
  sha256 of the scale or cross file), cross files also `source.partner` (the object whose asset it is). A declined file
  has `declined: true` and `reason`. Lengths in metres, directions in the object frame.
- `<out>/tasks_table.md`: per object the rows of each condition and the gt row (numbers and the grasp the rule gives).
- Scale file (`schema: scaled-rule/1`): `rule`, `measured_source`, `objects` (`id`, `delivered`, `on_robot`,
  `measured_m`, `measured_max_m`, `estimated_max_m`, `k`; `record` for an object without a delivered asset).
- Cross file (`schema: cross-rule/1`): `rule`, `groups` (`name`, `order`), `objects` (`id`, `group`, `photo`,
  `measured_max_m`, `measured_source`, `partner`, `partner_photo`, `partner_params_file`, `partner_candidate_id`,
  `partner_extent_m`, `k`; `partner: null` and `note` for the only object of a group).

## Scaling rules

`ours_scaled` (`scaling_rule.json`): every length of the delivered asset is multiplied by k = the largest measured outer
dimension / the largest dimension of the size estimate the asset was built to (`grounding.size_m`); directions and
angles stay. The delivered asset's largest extent equals that estimate (checked within 1 mm when the task files are
made), and `asset_to_motion.py` recomputes k from the asset data and stops if it differs from the listed k by more than
5e-4. Joint choice, object frame and grasp rule are those of `ours`; no per-axis scaling, no volume matching, the other
measured numbers stay for gt.

`cross` (`cross_rule.py`, rule text in every cross file): part groups of the same part type and motion (doors and lids
also the same measured hinge side), members sorted by the file name of their photograph; each object takes the
delivered asset of the next member (the last one the first one's), with k = its own largest measured dimension / the
largest extent of that asset. `asset_to_motion.py` checks the extent within 1 mm and k within 5e-4 as for
`ours_scaled`. A group of one object gets no `cross`. In the runs the two drawer units form one group, so each uses the
other's asset; the storage cabinet is alone in its group.

## Tests

`python -m pytest realrobot/tests` (or each file as a script); all five pass. Synthetic data only.

| Test | Checks |
|---|---|
| `test_pick_numbers.py` | nine pick shapes (cup, bowl, plate, basket, tape roll, pen holder, apple, orange, banana; sizes of real objects, walls guessed) as surface points at a random yaw: the grasp from the points equals the grasp from the true sizes (offset and opening within 6 mm) |
| `test_handle.py` | handle finder and grasp order on mugs with and without a handle (open, closed top, tapered), a closed box and a plate with two loop handles; the nine shapes keep their grasp |
| `test_part_position.py` | joint choice with one- and two-word positions on door layouts; one word = the extreme handle on 500 random layouts |
| `test_scaled.py` | `--scaled` on synthetic asset data (two-drawer unit, cabinet door, bowl, closed can, an object without an asset): k = 1 gives the `ours` numbers; k = 0.5 halves every length (rim, wall, width and height of a container within 10 %) and keeps directions, angles, joint choice and flags; `--scaled` leaves the `ours` files and table rows unchanged |
| `test_cross.py` | `cross_rule.py` and `--cross` on synthetic asset data (three drawer units of different sizes, one with its asset data in another folder, and a cabinet door alone in its group): partners in the order of the photo file names, k = measured largest dimension / the partner's largest extent; each cross file has the numbers of the partner's asset scaled by k (the partner's `ours_scaled` file for that k); no `cross` for the cabinet, only the cross file for the object whose asset data is in the other folder; `--cross` leaves the `ours` and `ours_scaled` files and table rows unchanged; a wrong k or partner extent, or a partner file in none of the `--partner-dir` folders, stops the conversion |

## Environment

Python 3 with numpy; pytest for the tests. All paths are command-line arguments.

## Changes from the executed version

- `asset_to_motion.py` (the task-file script of the runs): `pick_plan` and `HANDLE_MAX_DEPTH` are copied from the robot
  program, from which the executed script imported them (code unchanged; the program's handle-tilt constant, unused
  here, is left out); the robot program's folder (`objects.json`, configuration) as input became `--objects` and
  `--rule`, the folder of `nfrlib` is the script's own and `--out` is required; table text, help and docstrings in
  English. The branch that also wrote a left-right mirrored copy of a door whose hinge side differs from the measured
  one is left out; none of the paper's runs used it.
- `nfrlib/params.py`: schema identifier renamed to `affordcraft-asset-params/1`; the model built from tape
  measurements and the left-right mirror of a model (used by the robot program and the previews) are left out.
  `nfrlib/geometry.py`: only the helpers used here. `nfrlib/register.py`: docstring.
- `grasp_rule.json`: the `pick`, `task`, `safety` and `success` sections of the robot program's configuration;
  connection, impedance, gripper, repeat and path settings are left out.
- `scaling.py`: the writer of the scale file. The per-input records are given as files (the executed writer searched a
  run folder), the input-id prefix became `--id-prefix` (default as in the runs), the rule text comes from
  `scaling_rule.json`, the schema identifier became `scaled-rule/1`, and a free-text description field is dropped.
- `scaling_rule.json`: the rule text of the scale file, without the parts about the preview renderer and the order of
  steps.
- `cross_rule.py`: the writer of the cross file. The schema identifier became `cross-rule/1` and a free-text
  description field is dropped; in the rule text the script name is the one of this directory, the fields of the
  object's entry are those of `objects.json` here, and the sentence about the preview renderer is left out; help and
  docstring.
- `tests/`: `test_scaled.py` ran on exported assets of earlier pipeline runs and compared with an earlier output folder;
  it now builds synthetic asset data and compares with a run without `--scaled`. `test_part_position.py` imports
  `nfrlib` from this directory (the executed test took its folder as an argument). `test_pick_numbers.py`,
  `test_handle.py` and `test_part_position.py` print the same lines as the executed tests apart from two relabelled
  lines. `test_cross.py` is new: the executed code had no test of `cross`.
- Not included: the robot control program (teaching, motion, gripper and safety code), the measuring and checking
  tools, previews and the simulation runner, the exporter of the asset data, object lists, the scale and cross files of
  the runs, photographs, logs, videos, meshes, asset data and trial tables.

On the asset data of the seven objects, `asset_to_motion.py` with scale files written by `scaling.py` and the cross
file written by `cross_rule.py` gives the 16 task files used in the runs (7 `ours`, 7 `ours_scaled`, 2 `cross`) with
the same numbers (within 1e-9). Two differences remain: `rule_sha256`, as the scale and cross files are new files; and
a `handle` entry (`found: false`) that it adds to the six files of the bowl, the plate and the basket. Their task files
in the runs were written before the side-handle step (`handle_numbers`) was added to the script, and their rim grasp
does not read the entry.

## Provenance

| Published file | sha256 of the executed file |
|---|---|
| `asset_to_motion.py` | 7790072cd46347b47f85c711cf5b02d5763df66c5dc7b7b0032f57b6cb3be87e; `pick_plan` from the robot program 6ffd71e43f9268edf425e1c1f3f57986611a68d9fe8d31a622e4cae29289aef7 (the same function as in 0db2983cd66038f6c75011ba316442b1ee2ea69679687ebbfdd3a906ea784374) |
| `nfrlib/params.py` | 97207558290230267438977a960f235351786f57c60cc54fa1482ecedf52ad1f |
| `nfrlib/register.py` | 0644e8a7db8a7fedb856c03609abb325f765d0c39117ee734e924903c12fb676 |
| `nfrlib/geometry.py` | 203fb09284568604b69a9305e602491a8f016ba9e6b2fd17bf6b880ad5bbfcae |
| `grasp_rule.json` | bed06a7493f36e3e385b8ceba4012e188ee081198209e5bb653b1da92e01a98c (sections) |
| `scaling.py` | 19502efb5a983ea4160bf36a13cd780565e715289f17959c45a85264c7b3b264 |
| `cross_rule.py` | 2dad0c9e77d97b090215963c76031ce8e59e4bfa7bbe10b008d51df994d95bd3 |
| `tests/test_pick_numbers.py` | 930b7de92e336be23bfad5e19ef92b885e42af5bb7b5a9b50a5dd6e88056fa24 |
| `tests/test_handle.py` | 0b580c05150230da300e07436b5c4d83cccb18b32685a38ee02a27d4a61345a6 |
| `tests/test_part_position.py` | 2089adfd010c46320a86cae3b01b963ecbffd5e5e1a569fb9d897d3126063347 |
| `tests/test_scaled.py` | 3b8346f82b75d009fca44b10e8de87c24cb5db282efa5cf390ef2a48e00756b7 |
| `tests/test_cross.py` | none (new) |
