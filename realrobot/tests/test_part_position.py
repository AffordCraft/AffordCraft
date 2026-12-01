"""nfrlib.register.choose_by_instruction with one- and two-word part positions on synthetic door layouts (front-face
frame = identity: y to the right of a viewer facing the front, z up). A one-word position picks the extreme handle
(one_word_reference). Positions are read at the handles: double doors have their handles a few cm apart at the seam,
so their row comes first ("top right"); a column first ("right top") only separates handles further apart than the
tolerance.

  python -m pytest realrobot/tests      or      python realrobot/tests/test_part_position.py"""

import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nfrlib.register import choose_by_instruction  # noqa: E402


class J:
    def __init__(self, name, y, z):
        self.name = name
        self.handle = np.array([0.0, y, z])
        self.origin = np.array([0.0, y, z])


class M:
    def __init__(self, joints, W=0.5, H=0.7, D=0.27):
        self.j, self.W, self.H, self.D = joints, W, H, D

    def candidates(self, motion):
        return list(self.j)

    def anchor(self, j):
        return np.eye(4), self.W, self.H, self.D


def one_word_reference(model, pos):
    """The one-word rule written out: the candidate whose handle is furthest to that side."""
    key = {"left": lambda c: c[1], "right": lambda c: -c[1], "bottom": lambda c: c[2], "top": lambda c: -c[2]}[pos]
    return min(model.candidates("revolute"), key=lambda j: key(j.handle))


def test_part_positions():
    fails = []

    def check(name, got, want):
        ok = got == want
        print(f"{'PASS' if ok else 'FAIL'} {name}: {got}" + ("" if ok else f" (want {want})"))
        if not ok:
            fails.append(name)

    # three rows of two doors meeting at the seam; the top-right handle sits 4 mm lower than the top-left one
    cab = M(
        [
            J("mid_L", -0.02, 0.35),
            J("top_R", 0.02, 0.576),
            J("bot_L", -0.02, 0.12),
            J("top_L", -0.02, 0.58),
            J("mid_R", 0.02, 0.35),
            J("bot_R", 0.02, 0.12),
        ]
    )
    pick = lambda pos: choose_by_instruction(cab, "revolute", pos)  # noqa: E731
    check("top right", pick("top right")[0].name, "top_R")
    # "right top" needs columns apart by more than the tolerance (handles at the outer edges, not at the seam)
    wide = M([J("top_L", -0.20, 0.58), J("top_R", 0.20, 0.576), J("mid_R", 0.20, 0.35), J("mid_L", -0.20, 0.35)])
    check(
        "right top (handles at the outer edges)", choose_by_instruction(wide, "revolute", "right top")[0].name, "top_R"
    )
    check("bottom left", pick("bottom left")[0].name, "bot_L")
    check("bottom right", pick("bottom right")[0].name, "bot_R")
    check("top (one word: the higher handle)", pick("top")[0].name, "top_L")
    j, info = pick("top right")
    check("top right level set", sorted(info.get("level", [])), ["top_L", "top_R"])
    check("top right tolerance", info.get("level_tol_m"), 0.07)
    j, info = pick("top middle")
    check(
        "unknown word -> first candidate",
        (j.name, info.get("note")),
        ("mid_L", "unknown part_position, first candidate"),
    )
    j, info = pick("top right left")
    check(
        "three words -> first candidate",
        (j.name, info.get("note")),
        ("mid_L", "unknown part_position, first candidate"),
    )
    one = M([J("only", 0.1, 0.2)])
    check("single candidate", choose_by_instruction(one, "revolute", "top right")[0].name, "only")
    check("no position", pick(None)[0].name, "mid_L")
    # small object: the 3 cm floor of the tolerance
    box = M([J("a", -0.03, 0.10), J("b", 0.03, 0.085), J("c", 0.0, 0.03)], W=0.16, H=0.145)
    j, info = choose_by_instruction(box, "prismatic", "top right")
    check("small object top right (3 cm floor)", (j.name, info.get("level_tol_m")), ("b", 0.03))

    # one word: the extreme handle on random layouts
    rng = random.Random(7)
    same = 0
    for t in range(500):
        js = [J(f"j{i}", rng.uniform(-0.3, 0.3), rng.uniform(0.0, 0.8)) for i in range(rng.randint(2, 7))]
        m = M(js)
        for pos in ("left", "right", "top", "bottom"):
            same += choose_by_instruction(m, "revolute", pos)[0].name == one_word_reference(m, pos).name
    check("one word = reference on 500 random layouts x 4 words", same, 2000)
    assert not fails, fails


if __name__ == "__main__":
    test_part_positions()
    print("ALL PASS")
