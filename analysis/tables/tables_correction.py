"""Physical pass rates of the external methods with the inputs affected by infrastructure failures left out and with the
generation runs that ended without an asset for reasons other than the method's output counted as passes (appendix
table correction). Reads recorded results only (paths relative to --inputs):
- external/verdicts_table1.jsonl              per-input verdicts of the external methods that Table 1 uses where they
                                              replace the aggregate's (native up axis, retried infrastructure failures)
- external/aggregate_all_20260925-0913.reduced.json
                                              submitted verdicts: the per-input rows of Articulate-Anything
- external/verdicts_one_rigid_body.jsonl      per-input verdicts of PartCrafter's parts merged into one rigid body
- external/affected_inputs.jsonl              inputs whose exported files were missing or unreadable or whose build a
                                              memory guard or the build time limit stopped, per method and condition
- external/generation_failures.jsonl          generation runs that ended without an asset for reasons other than the
                                              method's output
(the last two in the formats of evaluation/aggregate/regate_collect.py, --affected and --generation-failures).
Per row: Pass as in Table 1; Without: the affected inputs left out of numerator and denominator; Bound: the generation
failures among the row's inputs counted as passes; Artic.: the passes with a movable joint in the native condition.
Writes <out>/tables/correction.tex. Edit the generator, not the numeric cells."""

import argparse, json
from collections import defaultdict
from pathlib import Path

_AP = argparse.ArgumentParser(description="Pass rates without infrastructure failures (appendix table correction)")
_AP.add_argument(
    "--inputs",
    default=str(Path(__file__).resolve().parents[1] / "results"),
    help="recorded inputs (layout of analysis/results)",
)
_AP.add_argument(
    "--out",
    default=str(Path(__file__).resolve().parents[1] / "out"),
    help="output directory (tables/, figures/, facts/, sections/)",
)
_A = _AP.parse_args()
IN = Path(_A.inputs)
OUT = Path(_A.out)
(OUT / "tables").mkdir(parents=True, exist_ok=True)
EXT = IN / "external"


def jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


MID = {
    "physx-anything": "physx-anything-v0.1",
    "physx-omni": "physx-omni-v0.1",
    "pact": "pact-v0.1",
    "partcrafter": "partcrafter-v0.1",
    "trellis2": "trellis2-4b-v0.1",
    "articulate-anything": "articulate-anything-v0.1",
}
KEY = {v: k for k, v in MID.items()}
# (method key, column of Table 1, row label of the method, label of the column); rows: the gated columns of Table 1
# with affected inputs or generation failures, and PartCrafter's parts merged into one rigid body
ROWS = [
    ("physx-anything", "native", "PhysX-Anything", "Native"),
    ("physx-anything", "adapted", "PhysX-Anything", "Adapted"),
    ("physx-anything", "artic", "PhysX-Anything", "Artic."),
    ("physx-omni", "adapted", "PhysX-Omni", "Adapted"),
    ("pact", "native", "PAct", "Native"),
    ("pact", "adapted", "PAct", "Adapted"),
    ("pact", "artic", "PAct", "Artic."),
    ("partcrafter", "adapted", "PartCrafter", "Adapted, free bodies"),
    ("partcrafter", "one_rigid_body", "PartCrafter", "Adapted, one rigid body"),
    ("trellis2", "adapted", "TRELLIS.2", "Adapted"),
    ("articulate-anything", "adapted", "Articulate-Anything", "Adapted"),
]

# ---------------------------------------------------------------- per-input verdicts: input -> (pass, movable joints)
VERDICTS = defaultdict(dict)  # (method key, condition) -> input -> (pass, movable joints)
for r in jsonl(EXT / "verdicts_table1.jsonl"):
    VERDICTS[(KEY[r["method"]], r["condition"])][r["input_id"]] = (r["pass"] is True, r["movable_joints"] or 0)
RB = EXT / "verdicts_one_rigid_body.jsonl"
if not RB.exists():
    raise SystemExit(
        "missing external/%s: the per-input verdicts of PartCrafter's parts merged into one rigid body" % RB.name
    )
for r in jsonl(RB):
    VERDICTS[("partcrafter", "one_rigid_body")][r["input_id"]] = (r["pass"] is True, r["movable_joints"] or 0)
AGG = json.load(open(EXT / "aggregate_all_20260925-0913.reduced.json", encoding="utf-8"))["methods"]
AA = AGG[MID["articulate-anything"]]["subset200"]
assert len(AA["rows"]) == AA["denominator"] == 200 and not AA["pending_ids"]
VERDICTS[("articulate-anything", "adapted")] = {
    r["source_id"]: (r["adapted_pass"] is True, r["movable_joints"] or 0) for r in AA["rows"]
}
assert sum(p for p, _ in VERDICTS[("articulate-anything", "adapted")].values()) == AA["counts"]["adapted_pass"]
for k, v in VERDICTS.items():
    assert len(v) == (200 if k[0] == "articulate-anything" else 2000), (k, len(v))

# ---------------------------------------------------------------- affected inputs and generation failures
AFFECTED = defaultdict(set)  # (method key, condition) -> inputs
for e in jsonl(EXT / "affected_inputs.jsonl"):
    for c in e["conditions"]:
        AFFECTED[(e["method"], "one_rigid_body" if e.get("track") == "pc_merged" else c)].add(e["sid"])
GENFAIL = defaultdict(set)  # method key -> inputs
for e in jsonl(EXT / "generation_failures.jsonl"):
    GENFAIL[KEY.get(e["method"], e["method"])].add(e["sid"])


def rates(k, col):
    """(Pass, Without or None, Bound or None) in percent"""
    cond = "native" if col == "artic" else col
    v = VERDICTS[(k, cond)]
    n = len(v)
    passes = {i for i, (p, mj) in v.items() if p and (col != "artic" or mj > 0)}
    r = AFFECTED.get((k, cond), set()) & set(v)
    g = {i for i in GENFAIL.get(k, ()) if i in v and i not in passes}
    assert r or g, (k, col)  # every row has affected inputs or generation failures
    return (
        100.0 * len(passes) / n,
        100.0 * len(passes - r) / (n - len(r)) if r else None,
        100.0 * (len(passes) + len(g)) / n if g else None,
    )


def f2(x):
    return "--" if x is None else "%.2f" % x


GEN = "% Generated by analysis/tables/tables_correction.py. Edit the generator, not numeric cells."
lines = [
    GEN,
    r"\begin{table}[t]",
    r"\centering",
    r"\footnotesize",
    r"\setlength{\tabcolsep}{3pt}",
    r"\caption{\textbf{Physical pass rates of the external methods} (\%). Pass: as",
    r"in Table~\ref{tab:main}; Without: leaving out the inputs with missing or",
    r"unreadable files or a stopped build; Bound: if every generation run that ended",
    r"without an asset for reasons other than its output had passed. Rows: the cells",
    r"of Table~\ref{tab:main} with such inputs or runs (--: none).}",
    r"\label{tab:correction}",
    r"\begin{tabularx}{\linewidth}{@{}X l c c c@{}}",
    r"\toprule",
    r"Method & Column & Pass & Without & Bound \\",
    r"\midrule",
]
for k, col, name, label in ROWS:
    lines.append(" & ".join([name, label] + [f2(x) for x in rates(k, col)]) + r" \\")
lines += [r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
(OUT / "tables" / "correction.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
print("wrote", OUT / "tables" / "correction.tex")
