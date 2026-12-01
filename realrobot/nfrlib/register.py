"""Which joint of an asset the instruction refers to (the joint choice of asset_to_motion.py)."""

from .geometry import apply, inv


def choose_by_instruction(model, motion, part_position=None):
    """asset_only joint choice: the joints carrying the instructed part and motion; when several do, the one at the
    instructed position (left/right as seen facing the front, top/bottom), else the first. Two words, e.g. "top
    right": the first word keeps the parts level with the extreme one (within max(3 cm, 10 % of the object's height
    for top/bottom, width for left/right)), the second picks among those. No measurement is used."""
    cands = model.candidates(motion)
    if not cands:
        return None, dict(reason="no_joint_with_instructed_part_and_motion", candidates=[])
    info = dict(candidates=[j.name for j in cands], part_position=part_position)
    if len(cands) == 1 or not part_position:
        return cands[0], info

    def coord(j):
        T, W, H, D = model.anchor(j)
        hp = j.handle if j.handle is not None else j.origin
        return apply(inv(T), hp[None])[0]

    keys = {"left": lambda c: c[1], "right": lambda c: -c[1], "bottom": lambda c: c[2], "top": lambda c: -c[2]}
    words = str(part_position).split()
    if not 1 <= len(words) <= 2 or any(w not in keys for w in words):
        return cands[0], dict(info, note="unknown part_position, first candidate")
    if len(words) == 1:
        key = keys[words[0]]
        return min(cands, key=lambda j: key(coord(j))), info
    first, second = keys[words[0]], keys[words[1]]
    c = {j.name: coord(j) for j in cands}
    T, W, H, D = model.anchor(cands[0])
    tol = max(0.03, 0.1 * (H if words[0] in ("top", "bottom") else W))
    best = min(first(c[j.name]) for j in cands)
    level = [j for j in cands if first(c[j.name]) <= best + tol]
    return min(level, key=lambda j: second(c[j.name])), dict(
        info, level=[j.name for j in level], level_tol_m=round(tol, 4)
    )
