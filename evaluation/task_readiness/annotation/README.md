# task_readiness/annotation/ -- scoring of the human annotation

Purpose: score the human labels of task readiness on the 200-input subset: agreement of the annotators, task correctness
per reading, Table 1 Corr. and Ready, every column of the task-readiness table, the re-asked items, the pairwise preference
and the source guess. The annotation protocol is in `protocol.md`. Every item, with the photograph, renderings and
measured motion shown to the annotators, is in `analysis/results/task_readiness/items/` and `media/` (see
`items/README.md`); the annotation page itself is not part of this repository. Only the Python standard library is
needed. The labels and the annotation set are in `analysis/results/task_readiness/`, the actuation rows in
`analysis/results/actuation/table1_actuation.jsonl`.

## Entry points

From the repository root, on the published files:

```bash
S=evaluation/task_readiness/annotation/score.py; T=analysis/results/task_readiness
ACT=analysis/results/actuation/table1_actuation.jsonl
# agreement before adjudication, one stage at a time (photo, asset, range, pair, guess)
for st in photo asset range pair guess; do python $S agreement --merged $T/${st}_merged.json --out agreement/; done
# task correctness per method, scope and reading; Table 1 Ready; paired comparisons; re-asked items; pairwise preference; source guess
python $S report --master $T --photo $T/photo_merged.json --asset $T/asset_merged.json --range $T/range_merged.json \
    --pair $T/pair_merged.json --guess $T/guess_merged.json --default-reading $T/default_reading.json \
    --actuation $ACT --out report/
# Table 1 Corr./Ready and the task-readiness table (200 inputs, photo reading), open range checks as bounds
python $S ready --master $T --photo $T/photo_merged.json --asset $T/asset_merged.json --range $T/range_merged.json \
    --actuation $ACT --no-gif $T/parts_without_motion.jsonl --no-gif-as-insufficient --out ready.json
# per method and input: accepted, task-correct, task-ready (analysis/results/task_readiness/per_input.jsonl)
python $S per-input --master $T --photo $T/photo_merged.json --asset $T/asset_merged.json --range $T/range_merged.json \
    --actuation $ACT --no-gif $T/parts_without_motion.jsonl --no-gif-as-insufficient --out $T/per_input.jsonl
# the published items and images against the labels
python evaluation/task_readiness/annotation/check_items.py --dir $T
```

`report` without `--range` leaves the strict reading and Ready empty; without `--actuation` it has no Ready column.
`--labels <annotator id>` scores one annotator's answers instead of the final labels. `--table1-method` (default
`affordcraft-table1`) names AffordCraft's run of Table 1 in the deliveries. The tables of the paper are written by
`analysis/tables/tables_main.py` (Table 1 Corr. and Ready, from `per_input.jsonl`) and
`analysis/tables/tables_task_ready.py` (the task-readiness table, from the files above).

## Input formats

Annotator ids are free strings; the published labels use `annotator_1`, `annotator_2`, `annotator_3`. The adjudicator's
answers are the `final` answers of the adjudicated items.

### Merged labels, `<stage>_merged.json`

```
{"stage": "photo" | "asset" | "range" | "pair" | "guess",
 "annotators": [<annotator id>, ...],
 "items": {<item id>: {"key": {...},                       # what was shown, per stage below
                       <annotator id>: {answers} | null,   # one entry per annotator; null: not answered
                       "pair": [<id>, <id>],               # three annotators only: the two who labelled the item
                       "final": {answers} | null,          # agreed answer, or the adjudicator's answer
                       "status": "agree" | "adjudicated" | "disagree" | "single" | "missing" | "anchor" | "anchor_incomplete"}}}
```

`status` `anchor`: a re-asked item (key `anchor_of`), compared with the same annotator's earlier answer, never
adjudicated and never used as a label. Automatic answers: `na` (the question did not apply) and `skip` (skipped after an
earlier answer). Other item fields (for example the list of questions answered differently, or who adjudicated) are not
read.

| Stage | `key` fields read | Answers |
|---|---|---|
| photo | `input_id` | `target`: `ok` / `wrong` / `unclear`; `part`: `door`, `drawer`, `lid`, `screen`, `sash`, `button`, `wheel`, `handle`, `knob`, `other`, `none` (no part needs to move), `na`; `part_text` (name of an `other` part); `motion`: `revolute` / `prismatic` / `none` / `unsure` / `na` |
| asset | `input_id`, `render_key` (the asset), `package_id` (labelling round), `checks` (`[{k, key, refs: [{source: photo / instruction / default, motions: [accepted joint types]}]}]`, one per part to find), `legend` (`[{type}]`, one per coloured part), `legend_joints` (USD joint names per coloured part), `deliveries` (`[{method}]`), `anchor_of`, `anchor_from`, `replaces`, `target_noun` | `category`: `yes` / `no` / `unsure`; per check `k`: `part_<k>`: `L<i>` (coloured part i of the legend) / `none` / `unsure` / `skip`, `motion_<k>` (moves plausibly): `yes` / `no` / `unsure` / `skip`; `structure`: `same` / `similar` / `different` / `na` (neither has movable parts) / `skip` |
| range | `input_id`, `render_key`, `check_key` (the part), `legend_index` (the coloured part asked about), `package_id` | `range`: `yes` (sufficient) / `no` / `unsure` |
| pair | `input_id`, `pair_source`, `a` and `b` (`{condition, render_key}`), `instruction_part` | `pref`: the condition of the preferred asset / `both` / `neither` |
| guess | `methods` (methods that delivered the asset); `input_id` and `render_key` name the item | `guess`: `library` / `generated` / `unsure` |

Labelling rounds (`package_id`) of the published labels: `asset-01`, `asset-02` (the second round also re-asks
first-round items), `range-01`, `range-02`.

### Master directory (`--master`)

- `inputs.json`: `{"inputs": [{"input_id", "target_noun", "subset200": bool, "pi118": bool, "instruction"}]}` (`pi118`:
  one of the 118 inputs with a part-specified instruction).
- `deliveries.jsonl`: one row per delivered asset: `method`, `track` (`full2000`, `subset200` or `pi118`), `input_id`,
  `render_key`, `instruction_part` (`{part, motion, phrase}` or null), `up_rule_sha256` (PAct, TRELLIS.2 and
  PartCrafter: their deliveries count only when gated with the native up axis, i.e. when this field holds the sha256 of
  the up-axis rule; `evaluation/gate/upaxis_rule.json`), optional `provisional` (rows marked true are ignored).
- `subset200_ids.txt`: the 200 input ids of the subset (also read by `evaluation/task_readiness/actuation/table1_ready.py`).
- `summary.json` (optional): its `up_axis` entry is copied into the report.
- `g_pairs.jsonl` (pairwise preference): `pair_source`, `input_id`, `a`, `b` (`{condition, render_key}`),
  `instruction_part`, optional `provisional`.

Method ids: `affordcraft` is AffordCraft's run of the submission, `affordcraft-table1` its run of Table 1,
`affordcraft-abl-full`, `affordcraft-abl-no-selector`, `affordcraft-abl-no-task-condition` and `affordcraft-abl-clip`
the module study of Table 2, `affordcraft-<setting>-<gpu>-<run>-<condition>` the selection study (setting, GPU, run and
condition as in `analysis/results/selection_study/cases.jsonl`); ids that start with `affordcraft` are AffordCraft's.
The external methods: `physx-anything`, `physx-omni`, `pact`, `partcrafter`, `trellis2`, `articulate-anything`,
`gpt6-astra-agent`. Pair sources: `module_study` (full method against the variant without the selector, Table 2),
`selection_study_category_only_200_rtx5090` (the selector against retrieval order on the 200 category-only inputs),
`selection_study_part_specified_118_a100`, `selection_study_part_specified_118_rtx5090` (the selector against retrieval
order with verification on the 118 part-specified inputs, per GPU type), `selection_study_full_vs_module_study_full` (the
full method of the two studies).

### Default reading (`--default-reading`)

`{"categories": {<target noun>: {"options": [{"part", "motion"}, ...]}}}`: a category with options needs a movable part.

### Actuation rows (`--actuation`)

`table1_actuation.jsonl` of `evaluation/task_readiness/actuation/table1_ready.py`: one JSON line per delivery, the
actuation test joined to the deliveries. Fields read: `method`, `input_id`; `record_source` (`not_tested`: the asset was
not available to the test; the input leaves the Ready denominator); `stage1_record` (the first stage has a record);
`stage1_infrastructure` (that record ended in an infrastructure failure); `joints` (`{<joint>: {"moves": bool}}`, first
stage); `stage2_tested` (joints the second stage ran); `stage2` (`{<joint>: outcome}`, second stage: `success`, a failure
reason, `infrastructure` or `not_tested_stroke`, the last two not counted); `ours_ref_joints` (AffordCraft's assets: the
joints whose moving link carries the PartNet label of the photographed part); `tuning_stage1`, `tuning_stage2` (the asset
belongs to the set the stage was tuned on).

### Parts without a measured motion (`--no-gif`)

One JSON line per part: `input_id`, `render_key`, `check_key`. With `--no-gif-as-insufficient` they count as an
insufficient range (the three buttons whose joint limits span less than 0.5 deg or 0.5 mm).

## Outputs

- `agreement`: `<stage>_agreement.json`: `fields.<question>.{all, manual}.{n, agree, kappa}`; with three annotators
  `pooled: fleiss` and `pairs.<id|id>`; `derived` (photo: target visible, needs a movable part; asset: part found or not,
  same colour when both found, joint type of the chosen part; range: sufficient against the rest); range: `by_package`
  (per labelling round); pair: `by_pair_source` (the same structure per comparison); `status`; `anchors` (per round and
  annotator: kappa between the earlier and the later answer and the share of yes, per question).
- `report`: `report.json`, `report.md`: `methods` (one row per method, scope and reading: task-correct over all inputs,
  over the inputs that need a part and among the passed assets, Wilson 95 % intervals, strict, verdict counts;
  `table1_ready` on the subset rows of the photo reading: `ready`, `stage1_moves`, `stage2_opens`, each also without
  the tuning set, and the reasons `stage1_why`, `stage2_why`), `paired` (exact McNemar p and Newcombe interval per comparison), `anchors`, `g_preference`
  (four outcomes, Wilson intervals, binomial test on the two preferences), `source_guess` (per annotator).
- `ready`: per method `corr_all`, `corr_movable`, `corr_per_delivered`, `part_*`, `joint_*` (`[k, n, %]`), `range_column`,
  `ready` and `ready_without_stage2_tuning_set` (`[lower, upper]`), `ready_share_per_input`, `ready_share_per_accepted_asset`,
  `open_by_state`; the paired comparison of the first method with the best other method (all inputs, inputs that need a
  part) and with every other method; `open_checks`.
- `per-input`: one JSON line per method and input of the subset: `method` (ids of the Table 1 generator:
  `affordcraft` for the run named by `--table1-method`, `physx-anything-v0.1`, `physx-omni-v0.1`, `pact-v0.1`,
  `partcrafter-v0.1`, `trellis2-4b-v0.1`, `articulate-anything-v0.1`, `gpt6-astra-agent-v0.1`), `input_id`, `accepted`
  (the method delivered an accepted asset), `task_correct`, `task_ready` (null where the actuation test leaves the input
  out; open range checks count as insufficient, as for Ready). The share of accepted assets that are task-ready counts
  the accepted assets with a non-null `task_ready`.

## Changes from the executed version

- Not included: merging the raw exports of the annotation page with the private package keys, building the adjudication
  packages, the timing of the annotators, and the export of label files for the other analyses. The agreement part of the
  merge is the `agreement` command and reads the merged labels; its output is the same as the merge's.
- `agreement` adds agreements that had no saved generator: the joint type of the chosen part (asset), sufficient against
  the rest overall and per labelling round (range), and the whole agreement per comparison (pair; the module study's 57
  pairs: Cohen's kappa of their two annotators).
- `ready` combines the step that computed Ready, the Range column and the ready shares with open range checks as bounds
  (it now calls the Table 1 Ready of `report` directly instead of reading `report.json`) and the per-method summary of
  Table 1 (Corr. over three denominators, Part, Joint, paired comparisons; final labels only). The part that wrote label
  files for the selection study is not included. `per-input` writes the per-input outcomes of the same computation for the
  Table 1 generator.
- The method id of AffordCraft's run of Table 1 is the option `--table1-method`; the actuation rows are read with
  `--actuation`. `load_deliveries` accepts the sha256 of `evaluation/gate/upaxis_rule.json` besides that of the rule file
  of the evaluated runs.
- The actuation rows are read with the field names of `table1_actuation.jsonl` (`record_source`, `stage1_record`,
  `stage1_infrastructure`, `stage2_tested`, `stage2`, `tuning_stage1`, `tuning_stage2`), and the two stages of the
  actuation test are named `stage1` and `stage2` in the outputs (`stage1_moves`, `stage2_opens`, `stage1_why`,
  `stage2_why`, `ready_without_stage2_tuning_set`, the reasons `part_does_not_move_in_stage1`,
  `stroke_below_20deg_5cm_in_stage2`, `stage2_failed`). Further renamed outputs: `b_results` -> `actuation_results`,
  `table1_b` -> `table1_ready`, `j_share_per_input`, `j_share_per_accepted_asset` -> `ready_share_per_input`,
  `ready_share_per_accepted_asset`, `score_py_equals_lower_bound` -> `report_ready_equals_lower_bound`,
  `mcnemar_exact_p_score_py` -> `mcnemar_exact_p_rounded`; the paired roles are `module_study_full_vs_no_selector`,
  `submitted_run_vs_external`, `table1_run_vs_external`, `table1_run_vs_submitted_run`. Removed from the report: the
  per-row code and hardware tags, the date of the default reading and the notes on exports without timing.
- Published labels: annotator, labelling-round, method, condition and pair-source ids renamed to the neutral ids above;
  only the fields read here are kept, plus the answers; names of `other` parts without their translation.
- Published items (`analysis/results/task_readiness/items/`): the item fields of the annotation packages with part names
  as the part keys of the labels and package and annotator ids renamed as for the labels; the page text left out; the
  images byte for byte. `check_items.py` has no executed original; it checks the items and images against the labels.
- Report text in English; formatting with black.

## Provenance

| Original file | Published as | sha256 of the original |
|---|---|---|
| score.py (newest of nine versions) | `score.py` (`agreement`, `report`) | 1e4154647cc7f297375f5f7234c190276a5972fb4f943a2769a1fe2542b80b37 |
| after_range.py | `score.py ready` | 55967efbe58dd47ce969132d70026e1e4b7d63dedc25692a60c24786891b9c06 |
| per-method summary of Table 1 | `score.py ready` (Corr., Part, Joint, paired comparisons) | a85c192df5844526fb416a3d840e397d0659693ea26072baa3c18cbc2c1caf62 |
