"""Handle finder (asset_to_motion.handle_numbers) and the grasp order body -> rim -> handle (asset_to_motion.pick_plan) on
synthetic surface points: mugs with and without a handle, open and with a closed top, a tapered mug, a closed box (corners
must not count), a plate with two loop handles, and the nine shapes of test_pick_numbers.py (their grasp must not change).

  python -m pytest realrobot/tests      or      python realrobot/tests/test_handle.py"""

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import test_pick_numbers as tp  # noqa: E402
from asset_to_motion import pick_numbers, pick_plan  # noqa: E402
from nfrlib.geometry import rot_axis  # noqa: E402


def handle_ring(rng, x0, zc, R, half, n):
    t = rng.uniform(-math.pi / 2, math.pi / 2, n)
    return np.c_[x0 + R * np.cos(t), rng.uniform(-half, half, n), zc + R * np.sin(t)]


def mug(rng0, rng, closed, handle, taper=0.0):
    P = [
        tp.cone(rng0, 0.058 - taper, 0, 0.058, 0.10, 3000),
        tp.cone(rng0, 0.054 - taper, 0.006, 0.054, 0.10, 2800),
        tp.annulus(rng0, 0.054, 0.058, 0.10, 200),
        tp.annulus(rng0, 0, 0.058 - taper, 0, 600),
        tp.annulus(rng0, 0, 0.054 - taper, 0.006, 500),
    ]
    if closed:
        P.append(tp.annulus(rng0, 0, 0.054, 0.085, 900))  # liquid-like surface 1.5 cm under the rim
    if handle:
        P.append(handle_ring(rng, 0.058, 0.055, 0.025, 0.006, 700))
    return np.concatenate(P)


def closed_box(rng):
    k = 1500
    out = []
    for s in (-1, 1):
        out.append(np.c_[np.full(k, s * 0.05), rng.uniform(-0.05, 0.05, k), rng.uniform(0, 0.08, k)])
        out.append(np.c_[rng.uniform(-0.05, 0.05, k), np.full(k, s * 0.05), rng.uniform(0, 0.08, k)])
    out.append(np.c_[rng.uniform(-0.05, 0.05, k), rng.uniform(-0.05, 0.05, k), np.full(k, 0.08)])
    out.append(np.c_[rng.uniform(-0.05, 0.05, k), rng.uniform(-0.05, 0.05, k), np.zeros(k)])
    return np.concatenate(out)


def plate_two_handles(rng0, rng):
    P = tp.plate(rng0)
    for s in (1, -1):
        t = rng.uniform(0, math.pi, 300)
        P = np.concatenate([P, np.c_[s * (0.10 + 0.012 * np.sin(t)), 0.02 * np.cos(t), np.full(300, 0.028)]])
    return P


def test_handle_finder_and_grasp_order():
    cfg = tp.cfg
    rng0 = np.random.default_rng(0)  # the generator of test_pick_numbers.py: its nine shapes first, then the mug parts
    shapes = tp.make_shapes(rng0)
    rng = np.random.default_rng(1)
    cases = [
        ("mug open + handle", mug(rng0, rng, False, True), "rim", True),
        ("mug closed + handle", mug(rng0, rng, True, True), "handle", True),
        ("mug closed, no handle", mug(rng0, rng, True, False), None, False),
        ("tapered mug closed + handle", mug(rng0, rng, True, True, taper=0.01), "handle", True),
        ("closed box (corners)", closed_box(rng), None, False),
        ("plate + two loop handles", plate_two_handles(rng0, rng), "rim", None),
    ]
    bad = []
    for name, P, want_kind, want_found in cases:
        yaw = rng.uniform(0, 2 * math.pi)
        R = rot_axis([0, 0, 1], yaw)
        got = pick_numbers(P @ R.T + [0.3, -0.2, 0.05])
        h, g = got["handle"], pick_plan(cfg, got)
        good = g["kind"] == want_kind and (want_found is None or bool(h.get("found")) == want_found)
        if h.get("found") and "mug" in name:
            d = (h["angle_deg"] - math.degrees(yaw) + 180) % 360 - 180
            good &= (
                abs(d) < 10
                and abs(h["r_center"] - 0.083) < 0.006
                and abs(h["thickness"] - 0.012) < 0.004
                and abs(h["depth"] - 0.045) < 0.006
            )
            extra = (
                f" dir err {d:+.1f} deg r {1000 * h['r_center']:.1f} mm thick {1000 * h['thickness']:.1f} mm "
                f"depth {1000 * h['depth']:.1f} mm gaps {h['layers_with_gap']}"
            )
        else:
            extra = (
                f" ({h.get('reason')})"
                if not h.get("found")
                else f" r {1000 * h['r_center']:.1f} thick {1000 * h['thickness']:.1f}"
            )
        print(f"{name:28s} handle {str(h.get('found')):5s} grasp {g['kind']}{extra} {'OK' if good else 'FAIL'}")
        if not good:
            bad.append(name)
    print("-- the nine shapes of test_pick_numbers.py: grasp unchanged")
    for name, (P, along, gt) in shapes.items():
        R = rot_axis([0, 0, 1], rng.uniform(0, math.pi))
        got = pick_numbers(P @ R.T + [0.3, -0.2, 0.0], along)
        g1, g2 = pick_plan(cfg, got), pick_plan(cfg, gt)
        same = tp.same_grasp(g1, g2)
        print(
            f"{name:10s} grasp {g1['kind']} handle {got['handle'].get('found')} ({got['handle'].get('reason')}) {'OK' if same else 'DIFF'}"
        )
        if not same:
            bad.append(name)
    assert not bad, bad


if __name__ == "__main__":
    test_handle_finder_and_grasp_order()
    print("PASS")
