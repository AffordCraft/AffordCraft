# analysis/results/actuation/ -- records of the actuation test

Records of the two-stage actuation test (`evaluation/task_readiness/actuation/README.md`): stage 1 drives every joint
of an accepted asset (one record per asset), stage 2 opens and closes a joint with the arm (one record per joint). One
directory per batch of tested assets:

| Directory | Tested assets |
|---|---|
| `main_test/` | The accepted assets with a movable joint of the complete run on the 2,000 inputs without cached timeouts (ours, 1,132 assets), and those of PhysX-Anything (327), PhysX-Omni (327) and PAct (320, native up axis turned upright) on the 2,000 inputs and of Articulate-Anything (70, adapted path) and the agent (54) on the 200-input subset, each method's assets as accepted when the jobs were made. |
| `table1_run/` | The 102 assets with a movable joint that the run of Table 1 (timed-out decompositions cached) delivered on the 200-input subset with a USD different from the main test's; its 4 other assets with a movable joint there are main-test USDs (same sha256), its other 62 accepted assets there have no movable joint. |
| `added_test/` | 28 accepted assets of the external methods on the 200-input subset that have no job in the main test (adapted path; PhysX-Anything 6, PhysX-Omni 8, PAct 2, the agent 12). |
| `tuning/` | The assets on which the stage-1 thresholds (160 assets) and the stage-2 protocol (180 joints of 45 assets) were set; the summaries also report every rate without them. |

Files: `stage1/results_w0.jsonl`, `stage2/results_w0.jsonl` (records), `stage1_jobs.jsonl`, `stage2_jobs.jsonl` (the
jobs of the batch); `main_test/coverage.json` (accepted assets with a movable joint per method), `main_test/
not_tested.json` (accepted assets whose USD was not available: none); `inputs.json` (the 2,000 inputs: `input_id`,
`target_noun`, `subset200`). In a records file a later record of a key replaces an earlier one, as the summaries read
them: in `main_test/stage2`, 22 joints have a second record (see below).

Fields: as written by the scripts (`evaluation/task_readiness/actuation/README.md`, Outputs), except:
- `code_sha256` of a stage-2 record: the first 16 hex digits of the sha256 of the script version that wrote it (that
  README, Provenance): 739e4961c1be4d2b (earlier version, most records) or cf4c3c5d51876171 (`stage2_open_close.py`;
  the 22 + 2 joints the earlier version left untested and the added test); the `criteria` field is not included;
- `condition` of the run of Table 1: `table1_run`;
- jobs: `method`, `source_id`, `sha256` (of the USD), `condition`, `support_role`, `expected_joint_axes_world`,
  `rotation` (PAct turned upright), `subset`; ours also `candidate_id`, `category`, `motion_family`, `operated_part`;
  stage-2 jobs also `joint`, `main`, `moving_size_m`, `opening_stroke`; no USD paths;
- `tuning/`: the fields of the earlier script versions that wrote them.

## Summaries

From the repository root:

```bash
A=evaluation/task_readiness/actuation; R=analysis/results/actuation
python $A/summarize_stage2.py --runs $R/main_test/stage2 --jobs $R/main_test/stage2_jobs.jsonl --inputs $R/inputs.json \
    --not-tested $R/main_test/not_tested.json --stage1-runs $R/main_test/stage1 \
    --stage1-jobs $R/main_test/stage1_jobs.jsonl --tuning-runs $R/tuning/stage2 --tuning-ignore-methods pact \
    --out stage2_summary
python $A/summarize_stage1.py --runs $R/main_test/stage1 --jobs $R/main_test/stage1_jobs.jsonl --inputs $R/inputs.json \
    --coverage $R/main_test/coverage.json --not-tested $R/main_test/not_tested.json --tuning-runs $R/tuning/stage1 \
    --tuning-ignore-methods pact --out stage1_summary
python $A/summarize_stage2_table1.py $R/table1_run/stage2_jobs.jsonl table1_stage2 main=$R/table1_run/stage2
```

- `stage2_summary`: our assets 1,101 of 1,147 joints (96.0%), at least one joint of 665 of 690 assets (96.4%), per
  input 665 of 2,000 (33.2%) and 60 of the 200-input subset (30.0%), 4 diverged joints, and the other methods' rates
  on `main_test`; the paper prints the joint and per-input rates (task-readiness appendix, "Results").
- `stage1_summary`: the first-stage rates of every method (not printed in the paper).
- `table1_stage2`: 84 of 86 joints, 61 of 62 assets of `table1_run` (not printed in the paper).

## Actuation rows of the annotation set

`table1_actuation.jsonl` (829 lines, one per delivery of the 200-input annotation set in `../task_readiness/`) holds the
rows of `evaluation/task_readiness/actuation/table1_ready.py` with `--table1-method affordcraft-table1
--table1-condition table1_run --tuning-ignore-methods pact`, without USD and GIF fields, and
`table1_actuation_summary.json` its summary without record directories and GIF counts;
`evaluation/task_readiness/annotation/score.py` reads the rows for Ready in Table 1 and the actuation columns of the
task-readiness table. The join needs the delivered USD paths and sha256, the joint axes of the selected asset in the
per-input records of the run of Table 1, and the library's part metadata and asset files, which are not published, so
the joined rows are provided directly; rerunning `table1_ready.py` on the records in this directory gives the same rows
except `ours_ref_joints` (107 rows), `usd_match` (354 rows) and `articulated` (4 rows). In the rows, `articulated`
equals `articulated` of `../campaign_cached_timeouts/per_input.jsonl` for all 168 accepted deliveries of the run of
Table 1.
