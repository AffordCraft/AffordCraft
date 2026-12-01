"""Structure signature of a library entry and the part a part instruction names (shared by the scripts of this folder).

Structure signature: the entry's PartNet-Mobility motion annotation (catalog semantic_parts, from semantics.txt); every
moving part (joint_semantic hinge -> revolute; slider and slider+ -> prismatic; static, heavy and free parts do not move)
counted as {door, drawer, lid, other} x {revolute, prismatic}. The class comes from the label words of task verification
(affordcraft.mechanism.words: plural stripped, generic words dropped, synonyms cap/cover/flap -> lid, tray/shelf ->
drawer, hatch/gate -> door); door before drawer before lid. Entries without a source URDF or without moving parts have the
empty signature. The structure compared in the paper is the door/drawer/lid part of the signature (ddl).
Main part (named by the part instruction): the class among door/drawer/lid with the most parts (ties door, drawer, lid),
the motion most of those parts have (ties revolute); the verb is the phrase of the part-specified setting."""

import collections, sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

MOTION = {"hinge": "revolute", "slider": "prismatic", "slider+": "prismatic"}
CLASSES = ("door", "drawer", "lid", "other")
MOTIONS = ("revolute", "prismatic")
KEYS = [f"{c}:{m}" for c in CLASSES for m in MOTIONS]
VERB = {
    ("door", "revolute"): "open its door",
    ("door", "prismatic"): "slide open its door",
    ("drawer", "prismatic"): "pull out its drawer",
    ("drawer", "revolute"): "open its drawer",
    ("lid", "revolute"): "open its hinged lid",
    ("lid", "prismatic"): "lift off its lid",
}
CAT_T = "Construct an interactive simulation asset for the {} visible in this image. Preserve its mechanism and natural support conditions."
PART_T = "Construct an interactive simulation asset for the {} visible in this image so that a robot can {}. Preserve its mechanism and natural support conditions."


def klass(label):
    # The word rules of task verification; imported here so that the summary of analyze.py needs no third-party module.
    from affordcraft.mechanism import words

    w = set(words(label))
    for c in ("door", "drawer", "lid"):
        if c in w:
            return c
    return "other"


def signature(e):
    """{'<class>:<motion>': count} of the entry's moving parts; {} without a source URDF or without moving parts"""
    if not e.get("urdf"):
        return {}
    n = collections.Counter()
    for p in e.get("semantic_parts") or []:
        if isinstance(p, dict) and p.get("joint_semantic") in MOTION:
            n[f"{klass(p.get('part'))}:{MOTION[p['joint_semantic']]}"] += 1
    return {k: n[k] for k in KEYS if n[k]}


def ddl(sig):
    return {k: v for k, v in sig.items() if not k.startswith("other:")}


def main_part(sig):
    cnt = {c: sum(v for k, v in sig.items() if k.startswith(c + ":")) for c in ("door", "drawer", "lid")}
    c = max(("door", "drawer", "lid"), key=lambda x: (cnt[x], -("door", "drawer", "lid").index(x)))
    m = "revolute" if sig.get(c + ":revolute", 0) >= sig.get(c + ":prismatic", 0) else "prismatic"
    return c, m
