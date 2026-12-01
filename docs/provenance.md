# Provenance of the method code

The package and scripts are the frozen code of the paper's runs. Python files were reformatted with black (line length
120; black verifies that the syntax tree is unchanged), and only the changes listed below were made: absolute paths,
interpreters and host-specific defaults became environment variables (`affordcraft/paths.py`), comments that named
internal code versions were reworded, the code of two further configurations was added behind two switches that are
off by default (see Configurations), and infrastructure was left out (job queues and controllers, service units,
deployment, registration and verification of our campaigns, manuscript tools). No setting, threshold, seed, prompt or
decision rule was changed.

## Code versions

- **One-factor-study code**: the package in this repository with both switches off. It ran the paired one-factor
  study (Table 2).
- **Main-campaign code**: ran the 2,000-input campaign whose deliveries the asset figures and the policy studies on
  library assets use, and the cluttered-image experiment. With one changed build module it also ran the configuration
  of Table 1 (see Configurations). The files below differ only by the machinery of the study conditions: the
  `variant` switch (default `full`) with one branch per removed component, the CLIP encoder of the encoder-replacement
  condition, and the variant field of the frozen definition. With `variant="full"` both versions build the same
  prompts and take the same decisions.

| File | sha256 (main-campaign code) | sha256 (one-factor-study code) |
|---|---|---|
| `method/affordcraft/backend.py` | `cda71bcefa83b5b127682d9f6cff0fb9e02eb357a6ae1221463a219e69a2b34a` | `14222b4668b3db45ee716118c881b38476933cb53883ca1d4bf71dbbafd89c06` |
| `method/affordcraft/catalog.py` | `4145fa21a351ed1e0eacc9757dc48d526173ff027587fe5da28351b04348c112` | `1f6f8cb6458e5241ca2ac699e0a170559cc8576c0197d9b7b878998dc754b86e` |
| `method/affordcraft/contracts.py` | `b74558651bf4f9aa63007487af4c8ce0accf687fc97e93108cae3d4be878c9f4` | `a2258b074879222fa427bbaadd468f3ccfc4151c88611af731819a662688caff` |
| `method/affordcraft/search.py` | `8633bff5927d1c0413c38ac88c1f758bca20b031288b3925c2162ad46af678ef` | `6a39c510ef0ee2e919a579032e6ee67fe852df7b7c870a585ec1440a974eefb3` |
| `method/affordcraft/vision.py` | `518014ab96d30f5b8e3e4a2a3c194e4a70175f6957c8f13a75116a3bc63f19f9` | `082877c99f3d2132f8c727e7d91f3446d841bfa59ef39222ab53b4e078ca8eb0` |
| `tools/build_visual_index.py` | `8f42b4cde448c9188dd2bfa4afd436deb7ae666a58432ec163646d3bc519c6a8` | `4c44b30248515fe9c9af91fa9a9c49caa29d95d64d0afe6f032fd804d75123ef` |
| `tools/materialize_asset.py` | `0fcd720ba2737b5c1cdb35a42ed5b2ff89859df92d355668227abf67461c02f7` | `7e59a680e84645da9e889d5b76b1f27b9cf117a5c850c753005456d56f36d2d1` |
| `tools/run_pipeline.py` | `9716ac40cc7d92d4115686ef8283d21f183da24707bf8a9dba8de47d69ecb9f9` | `a7125b4b4f235af8c1bf94b60e486875f1770bc1231b3ddb6be7a9e6912edbf2` |

Result files and the analysis scripts refer to the two versions by their internal labels `formal-code-009` (main
campaign) and `formal-code-010` (one-factor study).

- **Second detection pass**: `scripts/detect_scene_objects.py` re-detected the 18 cluttered images on which the first
  pass (the main-campaign detection routine) failed; see `docs/running.md`, step 6.

## Configurations

Two fields of `ConstructionPolicy` (`affordcraft/contracts.py`) select the configuration. Both default to off, which
is the one-factor-study code; `scripts/freeze_experiment.py --cache-timed-out-levels` / `--selection-checks` record
them in the frozen definition, from which `scripts/run_pipeline.py` reads them.

| Configuration | Switch | Executed code it reproduces | Runs |
|---|---|---|---|
| One-factor study | none | one-factor-study code | Table 2 |
| Cached timeouts | `cache_timed_out_levels=True` | main-campaign code with the build module below | AffordCraft row of Table 1 |
| Selection checks | `selection_checks=True` | selection-study code (two trees, below) | selection study |

- **Cached timeouts** (`affordcraft/build.py`, `scripts/materialize_asset.py`): a decomposition level that times out
  is stored as a timeout record with its cap and elapsed seconds; a later request for that level at the same or a
  shorter cap returns the timeout at once and charges the wait it replaces to the construction budget. The executed
  tree is the main-campaign code with `method/affordcraft/build.py` replaced (sha256 below); the main-campaign and
  one-factor-study versions of that file are identical.
- **Selection checks** (`affordcraft/mechanism.py`, `affordcraft/search.py`, `affordcraft/vision.py`,
  `affordcraft/catalog.py`): task verification of the part and motion the instruction names, each candidate's movable
  parts and two prompt sentences for the selector, a per-input time budget checked before each build, and the
  conditions of the selection study (`SELECTION_CHECK_VARIANTS`; they are refused without the switch). The study ran
  on two trees: the second added five conditions (the two remaining cells of the mechanism-removed setting, the
  image-only selector and the second label shuffle) and left every earlier condition unchanged.

Each switch was compared on CPU with its executed tree (scripted candidate pools, selector prompts and metadata,
retrieval calls, condition memberships, label-shuffle draws and decomposition-level steps): with the switch on, the
package takes the same decisions and writes the same records as the executed code; with it off, the same as the
one-factor-study code. `tests/test_cached_timeouts.py`, `tests/test_selection_conditions.py` and
`tests/test_task_verification.py` are the contract tests of the two switches.

sha256 of the executed files (original, unformatted) that differ from the one-factor-study code:

| File | Cached timeouts | Selection checks, first tree | Selection checks, second tree |
|---|---|---|---|
| `method/affordcraft/backend.py` | `cda71bcefa83b5b127682d9f6cff0fb9e02eb357a6ae1221463a219e69a2b34a` | `e97b429917383e94c1cdff3bd8ce1cd9c135eeba06edce7a75e1f51703d8827e` | `f16a2e566a91f307bdc787921bdb668b734db72a87de36088ec7d14b9f6eb90d` |
| `method/affordcraft/build.py` | `b5a96baf340bf09cc294eac9c14f7b2c6535bd18860a38492cd1164151f936b5` | (one-factor-study file) | (one-factor-study file) |
| `method/affordcraft/catalog.py` | `4145fa21a351ed1e0eacc9757dc48d526173ff027587fe5da28351b04348c112` | `ac28a9b450e3cdb2c526eaa4782125da8ce9df4cbb82a4ffaebbda3e94c72437` | `ac28a9b450e3cdb2c526eaa4782125da8ce9df4cbb82a4ffaebbda3e94c72437` |
| `method/affordcraft/contracts.py` | `b74558651bf4f9aa63007487af4c8ce0accf687fc97e93108cae3d4be878c9f4` | `337c2d3e8f5ea060f87c3efd4633aa2ee503e24e6976690714e5f482ade16e07` | `bc84d35b682d9efa42e87aa01298f020dcea2245fa1415c58034611644a7df9f` |
| `method/affordcraft/mechanism.py` | (absent) | `0995c7d0d4b7f85b072fd28f4d3b68eac1e3fb796d54e2bc98c3488187f0b1b6` | `0995c7d0d4b7f85b072fd28f4d3b68eac1e3fb796d54e2bc98c3488187f0b1b6` |
| `method/affordcraft/search.py` | `8633bff5927d1c0413c38ac88c1f758bca20b031288b3925c2162ad46af678ef` | `a4b43085a0d1bacfee8ce74ad2946b2e13834ffc1e50148fdd74a3425a8ed396` | `a4b43085a0d1bacfee8ce74ad2946b2e13834ffc1e50148fdd74a3425a8ed396` |
| `method/affordcraft/vision.py` | `518014ab96d30f5b8e3e4a2a3c194e4a70175f6957c8f13a75116a3bc63f19f9` | `2695c929d2d9b130d1b18aa80fa46ff795e1773e6674fc3740953393689dc5f2` | `af1212736512e1d5777febabe110420f92b4bbf61b1e2971d404d07042143966` |
| `tools/build_visual_index.py` | `8f42b4cde448c9188dd2bfa4afd436deb7ae666a58432ec163646d3bc519c6a8` | (one-factor-study file) | (one-factor-study file) |
| `tools/materialize_asset.py` | `0fcd720ba2737b5c1cdb35a42ed5b2ff89859df92d355668227abf67461c02f7` | (one-factor-study file) | (one-factor-study file) |
| `tools/run_pipeline.py` | `9716ac40cc7d92d4115686ef8283d21f183da24707bf8a9dba8de47d69ecb9f9` | (one-factor-study file) | (one-factor-study file) |

The cached-timeouts column repeats the main-campaign files of the first table, with the one replaced build module.

## Files

sha256 of the original (unformatted) file of the frozen tree.

| Published file | Original file | sha256 of the original | Changes besides formatting |
|---|---|---|---|
| `affordcraft/__init__.py` | method/affordcraft/__init__.py | `af1019da341282bdc54c124fb28608f8b6ec08f7b20693f62a10a851d1e9c4c0` | docstring |
| `affordcraft/backend.py` | method/affordcraft/backend.py | `14222b4668b3db45ee716118c881b38476933cb53883ca1d4bf71dbbafd89c06` | model, catalog and interpreter paths from `paths`; comments; the two switches (see Configurations) |
| `affordcraft/build.py` | method/affordcraft/build.py | `f1cbe6de58957aaf0f6d0702ce6817ad7f718d91cecac110e9fe2b1025dd01a4` | comments; the timeout records of the cached-timeouts build module (off by default) |
| `affordcraft/catalog.py` | method/affordcraft/catalog.py | `1f6f8cb6458e5241ca2ac699e0a170559cc8576c0197d9b7b878998dc754b86e` | the selection study's label shuffle and mechanism-removed library (used only by its conditions) |
| `affordcraft/contracts.py` | method/affordcraft/contracts.py | `a2258b074879222fa427bbaadd468f3ccfc4151c88611af731819a662688caff` | comments; the two switch fields and the selection-study conditions |
| `affordcraft/execution.py` | method/affordcraft/execution.py | `667075d1e1158964287975fe367c996f04873c2274fe25d08bd46ef911ce7863` | health-check script path (`scripts/`) |
| `affordcraft/mechanism.py` | selection-study trees: method/affordcraft/mechanism.py | `0995c7d0d4b7f85b072fd28f4d3b68eac1e3fb796d54e2bc98c3488187f0b1b6` | docstring; relative URDF paths resolve against the project root (`paths`) |
| `affordcraft/paths.py` | (new) | - | locations and interpreters from environment variables |
| `affordcraft/physics.py` | method/affordcraft/physics.py | `a6af2f0860a5a0b7f72e6c5235cad8b1ea5f10059bcfcd03b446e97b4dcd6c7d` | - |
| `affordcraft/search.py` | method/affordcraft/search.py | `6a39c510ef0ee2e919a579032e6ee67fe852df7b7c870a585ec1440a974eefb3` | task verification, abstention and the time budget of the selection checks (only with that switch) |
| `affordcraft/source_parser.py` | method/affordcraft/source_parser.py | `24cdda775fcee4f41d632611f100ede5a57c522f777d4d8705a44038940aa427` | batch command line of the earlier standalone importer removed (not used by the method); docstring |
| `affordcraft/vision.py` | method/affordcraft/vision.py | `082877c99f3d2132f8c727e7d91f3446d841bfa59ef39222ab53b4e078ca8eb0` | the selector's movable parts and two prompt sentences, and the image-only selector (only with selection checks) |
| `scripts/build_visual_index.py` | tools/build_visual_index.py | `4c44b30248515fe9c9af91fa9a9c49caa29d95d64d0afe6f032fd804d75123ef` | package import path; model, catalog paths from `paths`; default GPU 0 |
| `scripts/calibrate_vision.py` | tools/calibrate_vision.py | `7d35801e2e98cdbb261a04c0f0981b5a671554dff6361839cd0133a3dd8b7d4c` | package import path; checkpoint from `paths`; default GPU 0 |
| `scripts/check_retained_invariance.py` | detection pass 2: tools/check_retained_invariance.py | `3053486bae4bd292a460ea4534fa9c06cef6951e26e46614b2b826f0fa685d63` | package import path; checkpoint from `paths`; docstring; default GPU 0 |
| `scripts/coacd_health.py` | tools/coacd_health.py | `382fc0af13ed78c8e259105863a76d165fae442cdc3463eff80d2d823c33cad0` | - |
| `scripts/detect_scene_objects.py` | detection pass 2: tools/detect_scene_objects.py | `3aa4e2ef3ee529175e54d58253549fbdad2c8d2e573dfbb03963f11d60e845c4` | package import path; checkpoint from `paths`; docstring; default GPU 0 |
| `scripts/evaluate_scenes.py` | tools/evaluate_scenes.py | `eaec8bb8c30cfccb568f6bc46d764735a189fecd06ef31779af37898e5a3f99d` | - |
| `scripts/export_final_results.py` | tools/export_final_results.py | `a52fd56330681e694935a939b4bbc49e601c48b2fa9715d16043ca759a73f36d` | - |
| `scripts/freeze_experiment.py` | tools/freeze_experiment.py | `d7bd606bb4545ad3c9dce8f5d2938417158ac5b96366b958d9b16bd984ea9be6` | calibration evidence as arguments; lock set = this repository and the model files; options `--variant`, `--shard-count`, `--cluttered` write the fields the study registrations wrote; `--cache-timed-out-levels`, `--selection-checks` |
| `scripts/make_physics_fixtures.py` | tools/make_physics_fixtures.py | `429ac2b2e10cabb20c1899262dbfebbb7be6368119df440ff3787c43da8582f1` | - |
| `scripts/materialize_asset.py` | tools/materialize_asset.py | `7e59a680e84645da9e889d5b76b1f27b9cf117a5c850c753005456d56f36d2d1` | package import path; comment; cached timeouts on when the request asks for them |
| `scripts/merge_shards.py` | (new) | - | merges the final shard attempts (reproduces the verified per-case file of the main campaign exactly) |
| `scripts/physics_worker.py` | tools/physics_worker.py | `b04a1deb83a192555b5db9e96817f63e56a2e565a3a0596e22a27f4f86ae4978` | package import path; default GPU 0 |
| `scripts/prepare_calibration.py` | tools/prepare_calibration.py | `30461763d973cb27928ea59a503e349743e12ae11b7c50b2530af25299af3952` | manifest, catalog and project root as arguments |
| `scripts/prepare_inputs.py` | (new) | - | builds the runnable manifests from `data/inputs` (replaces three campaign-specific preparation scripts; same output format) and the two input files of the external-method wrappers (byte-identical to the manifest of the paper when the images lie at the same relative paths); the part-specified and reworded input lists of the selection study (`part`) |
| `scripts/run_physics_job.py` | tools/run_physics_job.py | `0c5aa6a3a70db22fbf04e422c95f75f9af1e1691c3a815e50db27aab30ca99e5` | Isaac interpreter from `paths`; worker path; default GPU 0 |
| `scripts/run_pipeline.py` | tools/run_pipeline.py | `a7125b4b4f235af8c1bf94b60e486875f1770bc1231b3ddb6be7a9e6912edbf2` | package import path; project root and runtime interpreter from `paths`; default GPU 0; calibration options for the two switches, which reach the backend |
| `tests/test_cached_timeouts.py` | (new) | - | contract tests of the timeout records |
| `tests/test_code005.py` | tests/test_code005.py | `a8baa66033b69c3c2da652f2b3a96c4f07b2923dab0586571d92d67de0ad46f2` | package import path |
| `tests/test_contracts.py` | tests/test_contracts.py | `192c61d44b3e2ea3713c3d0cfea64fa3bd645ffa32aabdfae3574169867e4b58` | package import path |
| `tests/test_detection.py` | detection pass 2: tests/test_detection011.py | `6895c29ebafe8b3bb639e5db945cc75bc95d4ba13269c392b508c3702cd051be` | import path; docstring |
| `tests/test_geometry.py` | tests/test_geometry.py | `433473913819996bb1fa8aff88efe5bc1fb18142fac4d430ab326a05010e9b70` | package import path |
| `tests/test_selection_conditions.py` | selection-study trees: the two test files of the conditions | `e3155d05d5101bcabd5ec72e29cb1b72cd0d8c9fe11536c0f586cd3d3676c7b5`, `641f8ccbced0a16f677020dc44298a6edf10a799ff64b043d662eb258b77936e` | merged; policies with selection checks; the second file's four tests regrouped as five |
| `tests/test_task_verification.py` | selection-study trees: the task-verification tests | `d7560cfd8cd9d90026eb10442f4763f0f65b0b877b5bfa0b8215fd035541a965` | policies with selection checks; two tests added (relative URDF paths; the one-factor-study configuration has no selection checks) |
| `tests/test_recovery.py` | tests/test_recovery.py | `089265f9970b91141e9862d8ea340cc3d89d70b7285e0f850f8d5bb316e68094` | package import path; folder names |
| `tests/test_variants.py` | tests/test_variants.py | `af92a8aa46aaf85eef5ce9ee485f5cdbbf81d7de9cc239755f2900341fef895b` | package import path; folder names |

Not published from the frozen trees: the campaign queue, controllers and job runner (`campaign.py`, `controller_*.py`,
`job_runner.py`, `supervise_pipeline.py`, `launch_formal.py`, `interrupt_owned_run.py`, `cancel_owned_calibration.py`),
deployment and snapshot tools (`deploy.py`, `bootstrap_remote.py`, `sanitize_snapshot.py`, `record_index_process.py`),
campaign registration and verification (`register_recovery*.py`, `verify_campaign.py`, `verify_study_014.py`,
`validate_recovery.py`), development probes (`calibrate_geometry_005.py`), an earlier scene-construction entry point
superseded by `run_pipeline.py --scene-mode` (`run_scene_construction.py`), the input-preparation scripts replaced by
`prepare_inputs.py` (`make_subset_inputs.py`, `make_category_inputs.py`, `prepare_scene_inputs.py`), and manuscript
tools (`compile_paper.py`, `render_paper_review.py`, `draw_method.py`, `run_tests.py`).

## Other folders

The provenance of the evaluation, policy, structure-study and real-robot code is in each folder's README (section
"Provenance": the executed file and its sha256 for every published file, and the changes made): `evaluation/README.md`,
`evaluation/timing/README.md`, `evaluation/task_readiness/annotation/README.md`,
`evaluation/task_readiness/actuation/README.md`, `evaluation/aggregate/counting_rules.md`, `policy/single_asset/README.md`,
`policy/scenes/README.md`, `policy/unseen_assets/README.md`, `policy/heldout_objects/README.md`,
`policy/stronger_learners/README.md`, `scripts/structure_study/README.md`, `realrobot/README.md`, `analysis/README.md`.
