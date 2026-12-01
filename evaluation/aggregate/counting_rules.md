# Counting rules: external rows with the native up axis

These rules turn the per-case records of `evaluation/gate/regate_upright.py` into the verdicts of PAct, TRELLIS.2,
PartCrafter, PhysX-Anything and PhysX-Omni in Table 1 and in the table of external rows with the native up axis.
`regate_collect.py` applies them; its docstring gives the input formats.

## Native up axis

- PAct, TRELLIS.2 and PartCrafter export meshes with the Y axis up; PhysX-Anything, PhysX-Omni, Articulate-Anything and
  the agent export Z-up. `evaluation/gate/upaxis_rule.json` turns the first three by +90 deg about the X axis and leaves
  the others as they are.
- The rotation is applied once to the whole parsed tree of the export, before the native USD and the URDF candidate are
  written, in both conditions. Every case records the sha256 of the rule file, the method and the rotation
  (`up_rule.json`).
- PAct is gated again in both conditions, TRELLIS.2 and PartCrafter in the adapted condition (they declare no density or
  mass, so they have no native verdict).
- Gated again with the up axis as read (track `as_read`, no rotation), a sample of cases shows whether the gate
  reproduces the submitted verdicts (`as_read_same_pass`, `as_read_equal`).

## Inputs gated again

- PAct, native condition: every input with an export.
- PAct, TRELLIS.2 and PartCrafter, adapted condition: every input whose submitted build was completed or ended on a
  resource (decomposition budget, build time limit, memory guard).
- Every method: the inputs whose submitted verdict was an infrastructure failure, and the inputs whose submitted build
  exhausted its decomposition budget. PhysX-Anything and PhysX-Omni read the up axis correctly; their other inputs keep
  the submitted verdict.

## Verdicts kept from the submission

- An input whose submitted adapted build failed on the geometry of its mesh keeps its submitted verdict: the adaptation
  decomposes each part in its own frame, so the rotation does not change such a failure. A sample of these failures from
  the registered subset is gated again (`--rebuild-sample`); its units count with the submitted verdict, and the collector
  reports whether they fail to build again (`rebuild_check`). A sample unit whose submitted failure was a resource end
  (decomposition budget, build time limit, build killed) counts with its new verdict like any other record.
- An input without an export, or whose stored export lacks files, has no new record and keeps its submitted verdict.

## What a record counts as

Whatever the machine, the number of builds running beside it and its load:

- a gate result (pass or fail) is the method's result;
- a failed build (`construction_failed`), including a build that exhausted its decomposition budget (600 s), is a failure
  of the method;
- a build that ran past the build time limit (1,500 s: `timeout_1500s`, `TimeoutExpired`, `materialize_process_timeout_*`)
  is a failure of the method;
- a build killed by the memory limit (`materialize_process_-9`, `materialize_exit_-9`) and any other infrastructure
  failure (another `infrastructure_blocked` verdict, e.g. a failed physics worker; a `blocked` verdict whose reason is a
  host error: a missing file, a permission, memory or disk error, a failed USD post-edit) give no verdict. Export files
  missing when the case starts give no record at all.

## Rounds and attempts

- `regate_upright.py requeue` sends a case round again when its record is `infrastructure_blocked` (time-limit ends
  included) or `blocked` for a host error, and, for an input whose adapted build the submission completed, when the new
  build ended on its decomposition budget or time limit or was killed; such an input runs again with half the concurrent
  builds of the round before, never fewer than two. A build killed by the memory limit runs again with fewer builds
  beside it, down to one build alone on a machine, or on a machine with more memory. Every moved attempt is kept
  (`interrupted/<input>-infra-*` or `-resource-*`, its records renamed `*.superseded.json`).
- An input gets at most four counted attempts over all machines. An attempt counts when it ended with a verdict (a gate
  result, a failed build, a time-limit end); memory kills, other infrastructure failures and attempts lost to a machine
  fault do not count.
- The scheduling of the rounds enforces the cap; the collector reads the last record of each case
  (`cases/<input>/case_result.json`) and never the moved attempts. A case whose last record has no verdict is open: it
  never counts as a pass and is reported as `open`.
- Concurrent builds on a machine: their number times the largest peak memory measured for the method (first ten
  measured cases) stays within 85 % of the machine's memory limit, and is at most six; PAct ran two builds on machines
  where this product reached 88 % of the limit.

## Counted verdict of an input

- With a record: the record's verdict.
- A new verdict whose reason looks like a host problem (`native_export_not_loadable`, `method_exported_no_asset`, a
  missing file, a permission or memory error, a failed USD post-edit), a `blocked` or `not_run` verdict where the
  submitted one differs, a gate evaluation under 0.5 s, or a non-evaluated case under 1 s is listed under `suspect`, and
  the submitted verdict counts instead. In the paper's data this applies to one PhysX-Anything input whose exported model
  cannot be loaded (a moving body has mass and inertia below the loader's minimum): it counts as a failure in both
  conditions.
- An input whose stored export differs from the file the submission gated (`--stored-export-differs`) passes if either
  the submitted or the new verdict passes.
- Without a record: the submitted verdict.
- PartCrafter, one rigid body (track `pc_merged`): the delivered parts at rest are merged into one link without joints,
  then rotated; this condition has no submitted verdict, so an input without a record has no pass.

## Columns

All rates are passes over all inputs of the method (2,000; Articulate-Anything 200), with Wilson 95 % intervals.

- Updated: the counted verdict of every input.
- Without: the inputs affected by infrastructure failures in the submission are left out of numerator and denominator
  (`--affected`): export files missing at evaluation, an export stored in a form the gate could not read, or a build
  killed by the memory guard or past the build time limit. In the paper's data: 268 inputs (PhysX-Anything 97 in both
  conditions, TRELLIS.2 47, PAct 16 in both conditions and 69 adapted, PartCrafter 25, PhysX-Omni 14), 381 verdicts. Artic.
  uses the set of the native condition; one rigid body leaves out the 17 inputs whose export files were missing when it
  was gated.
- Submitted: the submitted verdicts.
- Bound: Updated, with every generation run that ended without an asset for reasons other than the method's output (out
  of GPU memory, errors of the model API, crashed or stalled processes; `--generation-failures`) counted as a pass. These
  runs cannot be repeated. In the paper's data: 18 runs (PAct 1, PartCrafter 1, TRELLIS.2 2, PhysX-Omni 10,
  Articulate-Anything 4); the bound applies to every column of the method, Artic. and one rigid body included.
- Artic.: passes whose asset has a movable joint (the native condition where the method has one), with the same four
  columns.
