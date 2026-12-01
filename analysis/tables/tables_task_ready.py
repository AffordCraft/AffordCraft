"""Task readiness of every method on the 200 labeled inputs (appendix table task-ready). Reads recorded results only
(paths relative to --inputs):
- task_readiness/inputs.json, deliveries.jsonl     the annotation set
- task_readiness/{photo,asset,range}_merged.json   merged human labels (final answers)
- task_readiness/parts_without_motion.jsonl        labeled parts without a measured motion (an insufficient range)
- actuation/table1_actuation.jsonl                 the actuation test per delivery of the annotation set
and scores them with evaluation/task_readiness/annotation/score.py: N, Task-correct, Part, Joint, Range and Ready as
`score.py ready` computes them, Moves and Opens as the Table 1 Ready block of `score.py report` (both stages with the
tuning set, over the inputs that need a part). Writes <out>/tables/task_ready.tex. Edit the generator, not the numeric
cells."""

import argparse, json, sys
from argparse import Namespace
from pathlib import Path

sys.dont_write_bytecode = True  # importing score.py must not write into its directory
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evaluation" / "task_readiness" / "annotation"))
import score  # noqa: E402

_AP = argparse.ArgumentParser(description="Task readiness of every method (appendix table task-ready)")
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
T = IN / "task_readiness"
ACT = IN / "actuation" / "table1_actuation.jsonl"
OURS = "affordcraft-table1"  # AffordCraft's run of Table 1 in the annotation set
ROWS = [  # method id of the annotation set, row label
    ("physx-anything", "PhysX-Anything"),
    ("physx-omni", "PhysX-Omni"),
    ("pact", "PAct"),
    ("partcrafter", "PartCrafter"),
    ("trellis2", "TRELLIS.2"),
    ("articulate-anything", "Articulate-Anything"),
    ("gpt6-astra-agent", "GPT-6 Astra agent"),
]
ARGS = Namespace(
    master=str(T),
    photo=str(T / "photo_merged.json"),
    asset=str(T / "asset_merged.json"),
    range=str(T / "range_merged.json"),
    actuation=str(ACT),
    no_gif=str(T / "parts_without_motion.jsonl"),
    no_gif_as_insufficient=True,
    table1_method=OURS,
    methods=[OURS] + [m for m, _ in ROWS],
)

# ---------------------------------------------------------------- N, Task-correct, Part, Joint, Range, Ready
READY, _ = score.ready_tables(ARGS)
NN = READY["needs_part_inputs"]
assert READY["inputs"] == 200 and not READY["open_checks"]

# ---------------------------------------------------------------- Moves, Opens (as the Table 1 Ready block of the report)
L = score.Labels(ARGS, "final")
INPUTS = {r["input_id"]: r for r in json.load(open(T / "inputs.json", encoding="utf-8"))["inputs"]}
IDS = score.scope_ids(INPUTS, "subset200")
DL = score.load_deliveries(str(T))
BRES = {(x["method"], x["input_id"]): x for x in score.jl(ACT)}
STAGES = {}
for m in ARGS.methods:
    dd = {d["input_id"]: d for d in DL if d["method"] == m and INPUTS[d["input_id"]]["subset200"]}
    v = {i: score.judge(d, L, None, "photo") for i, d in dd.items()}
    STAGES[m] = score.table1_ready(m, IDS, dd, v, L, BRES)
    r = READY["methods"][m]
    assert (STAGES[m]["ready"]["k"], STAGES[m]["ready"]["n"]) == (r["ready"][0], r["n"])  # same Ready both ways
# methods whose assets have no joints: no actuation columns
NO_JOINTS = {
    m
    for m in ARGS.methods
    if all(x.get("record_source") == "method_without_joints" for (mm, _), x in BRES.items() if mm == m)
}

# facts behind the caption: 101 inputs need a part, 71 of them a part the second stage checks; PAct leaves one input out
# of Moves and Ready (the annotators could not tell which part of its asset is the labeled one)
assert NN == 101
for m in ARGS.methods:
    if m in NO_JOINTS:
        continue
    s, r = STAGES[m], READY["methods"][m]
    left = 1 if m == "pact" else 0
    assert s["stage1_moves"]["n"] == NN - left and s["stage2_opens"]["n"] == 71 and r["n"] == 200 - left, m
    assert s["stage1_why"].get("left_out_joint_id_not_labelled", 0) == left, m


def pc(k, n):
    return "%.1f" % (100.0 * k / n)


def cells(m):
    r, s = READY["methods"][m], STAGES[m]
    n_acc = r["delivered_on_needs_part_inputs"]
    rng = r["range_column"]
    assert rng["N"] == n_acc and r["ready"][0] == r["ready"][1]
    out = [
        "%d" % n_acc,
        pc(r["corr_all"][0], r["corr_all"][1]),
        pc(r["corr_movable"][0], NN),
        pc(r["part_per_delivered"][0], n_acc),
        pc(r["joint_per_delivered"][0], n_acc),
        pc(rng["sufficient"], n_acc),
    ]
    if m in NO_JOINTS:
        out += ["--", "--"]
    else:
        out += [pc(s["stage1_moves"]["k"], s["stage1_moves"]["n"]), pc(s["stage2_opens"]["k"], s["stage2_opens"]["n"])]
    out.append(pc(r["ready"][0], r["n"]))
    return out


GEN = "% Generated by analysis/tables/tables_task_ready.py. Edit the generator, not numeric cells."
lines = [
    GEN,
    r"\begin{table}[t]",
    r"\centering",
    r"\footnotesize",
    r"\setlength{\tabcolsep}{4.5pt}",
    r"\caption{\textbf{Task readiness of every method} on the 200 labeled inputs.",
    r"Movable: the 101 inputs that need a movable part; $N$: their accepted assets;",
    r"Part, Joint, Range: shares of these; Moves, Opens: shares of the 101 and of",
    r"the 71 whose part can open (--: no movable joint); Ready: task-ready share of",
    r"all inputs.}",
    r"\label{tab:task-ready}",
    r"\begin{tabularx}{\linewidth}{@{}X r c c c c c c c c@{}}",
    r"\toprule",
    r" & & \multicolumn{2}{c}{Task-correct (\%)} & \multicolumn{3}{c}{Accepted assets (\%)} & "
    r"\multicolumn{2}{c}{Actuation (\%)} & \\",
    r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(lr){8-9}",
    r"Method & $N$ & All & Movable & Part & Joint & Range & Moves & Opens & Ready (\%) \\",
    r"\midrule",
]
for m, label in ROWS:
    lines.append(" & ".join([label] + cells(m)) + r" \\")
lines += [
    r"\midrule",
    r"\rowcolor{acPale}\textbf{\method} & " + " & ".join(cells(OURS)) + r" \\",
    r"\bottomrule",
    r"\end{tabularx}",
    r"\end{table}",
]
(OUT / "tables" / "task_ready.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
print("wrote", OUT / "tables" / "task_ready.tex")
