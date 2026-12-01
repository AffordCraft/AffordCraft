"""Task verification (selection checks): does a library entry carry the part and motion the instruction asks for?

The requirement comes only from the instruction's task clause ("... so that a robot can <verb> its <part>."): the words of
the part phrase that label moving links in the library, and the joint type the clause fixes. An instruction without a task
clause names no part and requires nothing. The grounding reply is not used: its operated part and motion are free-form
guesses (a door can come back as "handle", a hinged door as "prismatic"). An entry's mechanisms come from its own source URDF
(joint type, child link, limits) and its PartNet-Mobility semantic part labels. Entries without a source URDF have no movable
joint. Nothing here reads evaluation data."""

import json, math
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from . import paths
from .catalog import resolve

MOVING = {"revolute": "revolute", "continuous": "revolute", "prismatic": "prismatic"}
MOVING_SEMANTICS = ("hinge", "slider")
# Label tokens that name no part on their own.
GENERIC = {
    "rotation",
    "translation",
    "body",
    "base",
    "frame",
    "part",
    "parts",
    "left",
    "right",
    "upper",
    "lower",
    "front",
    "back",
    "side",
    "main",
    "small",
    "large",
    "big",
    "the",
    "a",
    "an",
    "of",
    "its",
    "object",
    "and",
    "or",
    "with",
    "to",
    "none",
    "null",
    "unknown",
    "entire",
    "whole",
    "other",
    "usb",
}
# Words an instruction may use for a catalog part label.
SYNONYMS = {
    "sash": "window",
    "pane": "window",
    "cover": "lid",
    "cap": "lid",
    "flap": "lid",
    "hatch": "door",
    "gate": "door",
    "monitor": "screen",
    "display": "screen",
    "tap": "switch",
    "castor": "wheel",
    "caster": "wheel",
    "tyre": "wheel",
    "tire": "wheel",
    "crank": "handle",
    "portafilter": "handle",
    "dial": "knob",
    "keycap": "key",
    "keyboard": "key",
    "shelf": "drawer",
    "tray": "drawer",
}
TASK_CLAUSE = "so that a robot can"
# Words of a task clause that fix the joint type; other verbs (open, press, pull, lift) fit either type.
REVOLUTE_WORDS = {
    "turn",
    "rotate",
    "swivel",
    "twist",
    "unscrew",
    "screw",
    "fold",
    "flip",
    "swing",
    "tilt",
    "pivot",
    "spin",
    "roll",
    "hinged",
}
PRISMATIC_WORDS = {"slide", "sliding"}


def words(text):
    """Lower-case content words of a part phrase, plural 's' stripped, synonyms mapped."""
    if not isinstance(text, str):
        return []
    out = []
    for w in "".join(c if c.isalpha() else " " for c in text.lower()).split():
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        w = SYNONYMS.get(w, w)
        if w not in GENERIC:
            out.append(w)
    return out


def vocabulary(entries):
    """Part words that label a moving link somewhere in the library."""
    vocab = set()
    for e in entries:
        for p in e.get("semantic_parts") or []:
            if isinstance(p, dict) and p.get("joint_semantic") in MOVING_SEMANTICS:
                vocab.update(words(p.get("part")))
    return frozenset(vocab)


def requirement(instruction, vocab):
    """What the delivered asset must move, or None when the instruction names nothing to operate.

    The clause after TASK_CLAUSE is the task. Words of the phrase after "its" that label moving links in the library require
    the joint to sit on such a link; a word the library never uses as a moving label cannot be verified, so it is recorded
    but not required. A clause word from REVOLUTE_WORDS / PRISMATIC_WORDS requires that joint type."""
    if not isinstance(instruction, str) or TASK_CLAUSE not in instruction:
        return None
    clause = instruction.split(TASK_CLAUSE, 1)[1].split(".")[0].strip().lower()
    phrase = clause.split(" its ", 1)[1] if " its " in clause else clause
    tokens = set("".join(c if c.isalpha() else " " for c in clause).split())
    motion = "revolute" if tokens & REVOLUTE_WORDS else "prismatic" if tokens & PRISMATIC_WORDS else None
    known = sorted({w for w in words(phrase) if w in vocab})
    if motion is None and not known:
        return None
    return {
        "motion": motion,
        "part_words": known,
        "task_clause": clause,
        "unverifiable_part_words": sorted(set(words(phrase)) - set(known) - REVOLUTE_WORDS - PRISMATIC_WORDS),
    }


@lru_cache(maxsize=4096)
def _urdf_joints(path):
    root = ET.parse(path).getroot()
    out = []
    for j in root.iter("joint"):
        kind = MOVING.get(j.get("type"))
        child = j.find("child")
        if kind is None or child is None:
            continue
        lim = j.find("limit")
        lo = hi = None
        if lim is not None:
            try:
                lo, hi = float(lim.get("lower")), float(lim.get("upper"))
            except (TypeError, ValueError):
                lo = hi = None
        rng = (
            math.inf
            if j.get("type") == "continuous"
            else (hi - lo if lo is not None and hi is not None and math.isfinite(hi - lo) else None)
        )
        out.append((j.get("name"), kind, child.get("link"), rng))
    return tuple(out)


@lru_cache(maxsize=4096)
def _extent(source_dir):
    try:
        b = json.loads((Path(source_dir) / "bounding_box.json").read_text())
        return max(float(b["max"][i]) - float(b["min"][i]) for i in range(3))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def mechanisms(entry, policy):
    """Movable joints of an entry with their part label and whether the range is usable."""
    urdf = (entry.get("urdf") or {}).get("path")
    # Relative catalog paths resolve against the project root, as in affordcraft/build.py.
    urdf = str(resolve(urdf, paths.PROJECT_ROOT)) if urdf else urdf
    if not urdf or not Path(urdf).is_file():
        return []
    labels = {
        p["link"]: p.get("part") for p in entry.get("semantic_parts") or [] if isinstance(p, dict) and p.get("link")
    }
    extent = _extent(entry.get("source_dir") or str(Path(urdf).parent))
    out = []
    for name, kind, link, rng in _urdf_joints(urdf):
        if kind == "revolute":
            usable = rng is not None and rng >= math.radians(policy.minimum_revolute_range_deg)
        else:
            usable = (
                rng is not None
                and rng > 0
                and (extent is None or rng >= policy.minimum_prismatic_range_fraction * extent)
            )
        out.append(
            {
                "joint": name,
                "motion": kind,
                "link": link,
                "part": labels.get(link),
                "range": None if rng is None else (rng if math.isfinite(rng) else "continuous"),
                "usable_range": usable,
            }
        )
    return out


def satisfies(entry, req, policy):
    """(ok, details): an enabled-by-source movable joint with usable range matches the required motion and part."""
    mech = mechanisms(entry, policy)
    match = [
        m
        for m in mech
        if m["usable_range"]
        and (req["motion"] is None or m["motion"] == req["motion"])
        and (not req["part_words"] or set(req["part_words"]) & set(words(m["part"])))
    ]
    return bool(match), {"matching_joints": [m["joint"] for m in match], "movable_joints": len(mech)}


def summary(entry, policy):
    """Compact movable-part list shown to the selector: [part label, motion, usable range]."""
    return [[m["part"], m["motion"], m["usable_range"]] for m in mechanisms(entry, policy)]
