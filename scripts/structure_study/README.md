# Structure of the first choice on held-out objects

Appendix, paragraph "Structure of the first choice" and Table "Structure of the first choice". Within the requested
category, does the selector's first choice match the structure of the photographed
object (numbers of movable doors, drawers and lids with each joint type) more often than retrieval order's first
choice?

565 PartNet-Mobility library entries with at least one door, drawer or lid (up to 40 in each of 20 categories) are
rendered as photographs. For each object, the object itself, every entry whose index preview similarity to it exceeds
0.9 and every entry with the same geometry are removed from the library. The method's search runs on each photograph in
the selection-study configuration up to its first construction; nothing is built. Compared per object: the selector's
first choice (the first candidate it accepts) against the first retrieved entry, or, with task verification in both
arms, the first retrieved entry that meets the requirement. Instructions: category only; the part named (the object's
most numerous part among door, drawer and lid, phrased as in the part-specified setting) without and with task
verification; the part phrase reworded beyond the word lists of task verification (three fixed rewordings per named
part and motion, none of which verification reads). Exact McNemar tests paired by object; a missing first choice counts
as a mismatch.

## Results

`python scripts/structure_study/analyze.py summary` (standard library only) reads the two recorded row files, the object
list and the rewordings, and prints:

| Instructions | Same entry | Structure: selector | retrieval | p | Named part: selector | retrieval | p | Missing first choices |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Category only | 301 | 350 (61.9 %) | 345 (61.1 %) | 0.64 | -- | -- | -- | 30 / 29 |
| Part named, verification off | 285 | 342 | 339 | 0.83 | 481 (85.1 %) | 451 (79.8 %) | <0.001 | 38 / 38 |
| Part named, verification on | 324 | 346 | 364 | 0.036 | 490 | 499 | 0.022 | 45 / 45 |
| Part reworded, verification off | 275 | 338 | 339 | 1.0 | 472 (83.5 %) | 448 (79.3 %) | 0.0012 | 38 / 38 |

Also printed: discordant pairs (structure 39 vs 34 with category-only instructions; named part 41 vs 11, 2 vs 11 and
38 vs 14), the selector's first choice among the first five retrieved for 532 of the 535 objects where it makes one, no
named-part discordant object of the reworded instructions in the Door category, the joint types behind the named-part
discordance with verification (hinged lids for 8 objects named "lift off its lid", 5 of them toilets; sliding doors for
3 objects named "open its door"; retrieval order with the other joint type for 2), the named classes (240 doors, 278
lids, 47 drawers), and the expected structure match of a random entry of the object's category after the removal
(34.3 %). `--out results.json` writes every metric (full signature, part-class sets, L1 distances with sign tests,
objects where both first choices exist, per category, per named part, per rewording, grounding replies).

## Files

| File | Purpose | Environment |
|---|---|---|
| `structure.py` | structure signature of a library entry, main part and the two instruction templates (shared) | - |
| `near_duplicates.py` | near-duplicate removal: index similarity and same-geometry table | numpy |
| `photo_render.py` | renderer of the photographs | PyTorch, trimesh, Pillow, nvdiffrast, one CUDA GPU |
| `make_objects.py` | object list (`data/inputs/structure_objects_565.json` for the library of the paper) | runtime |
| `render_objects.py` | photographs and the category-only and part-named input lists | runtime with nvdiffrast |
| `make_reworded_inputs.py` | vocabulary check of the rewordings and the reworded input list | any (numpy) |
| `select_first_choice.py` | the method's search up to its first construction, with the removal | selector |
| `analyze.py` | per-object rows from the run records, and every comparison from the rows | any; `summary`: standard library |
| `test_structure_study.py` | synthetic tests (`python -m unittest discover -s scripts/structure_study`) | numpy, Pillow |

`near_duplicates.py` and `photo_render.py` hold the near-duplicate rules (with the same-geometry table) and the renderer
of the held-out-object study: the same functions as in `policy/heldout_objects/`, with unchanged logic and constants.
Here the index and table locations are set by `near_duplicates.configure()`, the renderer is a function, and its
photographs are named `<cid>.png`.

Recorded results (`analysis/results/structure_study/`), one row per object in the order of the object list:

- `first_choice.jsonl`: category-only and part-named instructions. `S`, `T`: selector's and retrieval order's first
  choice with category-only instructions; `Su`, `Tu`: part named, without verification; `Sv`, `Tv`: part named, with
  verification (null: no first choice). `gt_signature`: the object's structure signature; `main_part`: the named part
  and motion; `cat_reason`, `part_reason`: how the search ended; `cat_pool`, `part_pool`: pool sizes; `cat_ceiling`,
  `cat_ceiling_ddl`: the pool holds an entry with the object's full / door-drawer-lid signature; `S_rank`: position of
  `S` in the pool; `wtv_used`, `wtv_present`: the run with verification found no pooled entry with the named part, and
  the run without verification has the input; `done_cat`, `done_part`: a record exists.
- `first_choice_reworded.jsonl`: reworded instructions. `S`, `T`, `reason`, `pool`, `S_rank` as above; `localized`,
  `operated_part`: grounding reply; `op_names_class`: the reply's operated part names the class; `rank_calls`:
  selector calls; `normalized`: a selector reply needed normalisation; `template`: the rewording; `seconds`: wall time.
- In both, `entries` gives the catalog category and structure signature of every first choice in the row.

## Pipeline

Run from the repository root. `R=$AFFORDCRAFT_RUNS/structure_study`; the visual index is the one of
`docs/running.md` (step 1).

```bash
R=$AFFORDCRAFT_RUNS/structure_study
# 1. objects (catalog, visual index, same-geometry table; the table is computed from the PartNet-Mobility folder when missing)
python scripts/structure_study/make_objects.py --index runs/index/dinov2 --mesh-hash $R/mesh_hash.json \
    --output $R/objects.json            # --partnet $AFFORDCRAFT_PROJECT_ROOT/partnet-mobility/dataset (default)
# 2. photographs (GPU; shards may run in parallel), then the input lists
for i in 0 1 2 3; do python scripts/structure_study/render_objects.py objects $R/objects.json $R/photos --gpu 0 --shard $i/4; done
python scripts/structure_study/render_objects.py inputs $R/objects.json $R/photos
# 3. reworded inputs: vocabulary check, then the input list
python scripts/structure_study/make_reworded_inputs.py check --objects $R/objects.json \
    --rewordings data/inputs/structure_rewordings.json --catalog $AFFORDCRAFT_CATALOG --out $R/reworded_check.json
python scripts/structure_study/make_reworded_inputs.py inputs --objects $R/objects.json \
    --rewordings data/inputs/structure_rewordings.json --part-inputs $R/photos/inputs_part.json \
    --out $R/inputs_reworded.json
# 4. first choices (selector environment; resumable)
S="$SELECTOR scripts/structure_study/select_first_choice.py --index runs/index/dinov2 --gpu 0"
$S --inputs $R/photos/inputs_cat.json --output $R/runs/category --variant full
$S --inputs $R/photos/inputs_part.json --output $R/runs/part --variant full
$S --inputs $R/photos/inputs_part.json --output $R/runs/part_unverified --variant without_task_verification \
    --only-failure-reason required_mechanism_not_in_candidate_pool --records $R/runs/part/per_input.jsonl
$S --inputs $R/inputs_reworded.json --output $R/runs/reworded --variant full
# 5. rows (catalog and asset sources: task verification of the pool), then the comparisons
python scripts/structure_study/analyze.py rows --objects $R/objects.json --category $R/runs/category \
    --part $R/runs/part --part-unverified $R/runs/part_unverified --out $R/first_choice.jsonl
python scripts/structure_study/analyze.py reworded-rows --objects $R/objects.json --runs $R/runs/reworded \
    --out $R/first_choice_reworded.jsonl
python scripts/structure_study/analyze.py summary --rows $R/first_choice.jsonl \
    --reworded-rows $R/first_choice_reworded.jsonl --objects $R/objects.json --out $R/results.json
```

Without arguments, `analyze.py summary` reads `analysis/results/structure_study/` and the object list and rewordings in
`data/inputs/`. The reworded instructions name nothing task verification reads, so their run with variant `full` takes
the selector's first choice without verification (asserted by `analyze.py reworded-rows`). Several record files of
one condition (for example runs on subsets via `--only`) can be given to `--runs`, comma-separated.

Inputs and outputs:

| Step | Reads | Writes |
|---|---|---|
| `make_objects.py` | catalog, visual index (`candidate_ids.json`, `features.npy`), PartNet-Mobility folder | object list, same-geometry table |
| `render_objects.py` | object list, PartNet-Mobility folder | `shard_<i>/{gt.json, <cid>.png, photos.json}`, `inputs_cat.json`, `inputs_part.json`, `photos_all.json` |
| `make_reworded_inputs.py` | object list, `data/inputs/structure_rewordings.json`, catalog, `inputs_part.json` | check result, `inputs_reworded.json` |
| `select_first_choice.py` | input list, visual index, catalog, models | `per_input.jsonl`, `process_<launch>.json`, `runtime_<launch>/model_calls/` |
| `analyze.py` | object list, run records, catalog and asset sources (rows); rows (summary) | row files; results JSON |

Environment variables (`affordcraft/paths.py`, `docs/setup.md`): `AFFORDCRAFT_PROJECT_ROOT` (asset sources; the
PartNet-Mobility folder defaults to `$AFFORDCRAFT_PROJECT_ROOT/partnet-mobility/dataset`), `AFFORDCRAFT_CATALOG`,
`AFFORDCRAFT_MODELS` (or `AFFORDCRAFT_QWEN3_VL`, `AFFORDCRAFT_DINOV2`) for `select_first_choice.py`, and
`AFFORDCRAFT_RUNS` in the commands above.

Fixed hash salts (kept from the recorded runs so that the same objects, rewordings and views result): the object order
within a category is sha256('S3:' + cid) (`make_objects.ORDER_SALT`); the rewording of an object is
int(sha256('S7:' + cid), 16) % 3 within its named part and motion (`make_reworded_inputs.REWORDING_SALT`); the camera
side, azimuth and elevation of a photograph come from sha256 of 'L-photo-side:', 'L-photo-az:' and 'L-photo-el:'
followed by the cid (`photo_render.py`).

## Selection configuration

`select_first_choice.py` runs `affordcraft.search.BudgetedConstruction` with `ConstructionPolicy(variant=...,
selection_checks=True)` and the method's `RuntimeBackend(..., variant=..., selection_checks=True)`; a subclass removes
the input's `heldout_exclude` from retrieval and raises `MethodFailure("stopped_at_first_construction")` at the first
construction. With `selection_checks=True` the package takes the same decisions as the selection-study code that
produced the recorded first choices: every branch that code added is conditioned on the switch (task verification for
variant `full` and none for `without_task_verification`; each candidate's movable parts and the two prompt sentences
about them for the selector; the per-input time budget of 1,800 s checked before each build; the retrieval details in
the record), and with the switch on each of them runs as in that code. The other differences do not change a decision:
locations come from environment variables, the record's `policy` has two more fields (`selection_checks: true`,
`cache_timed_out_levels: false`), and relative URDF paths of the catalog resolve against `AFFORDCRAFT_PROJECT_ROOT` (the
recorded runs used absolute paths, for which the result is the same).

## Changes from the executed version

- Selection: this repository's package with `selection_checks=True` instead of a separate copy of the selection-study
  code (see above). The GPU is chosen by index (`--gpu`, as `scripts/run_pipeline.py`) instead of by device id, and
  the wait for free GPU memory before each input is left out; neither changes a first choice. `process_<launch>.json` no
  longer records the code archive hash. The inputs of the run without task verification are chosen with
  `--only-failure-reason` / `--records` instead of a run script.
- Names: input ids `object_<cid>` and `reworded_<cid>`, the failure reason `stopped_at_first_construction`, the record
  fields `selection_variant`, `runtime_dir` and `model_call_range`, the input-list field `dataset`, notes and printed
  text, and the field names of the vocabulary check output, carry neutral names; the recorded rows use the same failure
  reason. Every other value of the recorded rows is as executed.
- Analysis: the two executed analysis scripts (category-only and part-named instructions; reworded instructions) are
  merged into `analyze.py` with unchanged definitions and statistics; from the recorded rows it reproduces every
  comparison in the result files of the two scripts. The rows carry `entries` (category and signature of each first
  choice, from the catalog), so the summary needs no catalog; the summary lists each condition with the union of the
  metrics of the two scripts, and adds the expected match of a random entry, the first-five count and the discordance
  breakdowns that separate descriptive scripts computed. The template of a reworded object is read from
  `structure_rewordings.json` instead of a separate assignment file.
- `make_objects.py` writes the description of `data/inputs/structure_objects_565.json` instead of its docstring, with
  JSON indentation 2 as that file, and computes a missing same-geometry table itself (the same computation as the
  held-out-object study's mesh hashing).
- Renderer: a function instead of a script, photographs named `<cid>.png`, default GPU 0; the input lists of the
  held-out-object study, which its script wrote and the executed wrapper switched off, are not part of it.
- `make_reworded_inputs.py`: one input list (no per-GPU shards), and a check that each reworded instruction equals the
  object's row in `structure_rewordings.json`; the vocabulary check reads that file instead of a separate template
  file.
- Left out: the scripts that launched, watched and recorded the runs, the contact sheets for viewing the photographs,
  the render check, the replay checks of the selection tool against reference records, and the integrity checks of the
  run records against the input lists (they read the per-input records, which are not included).
