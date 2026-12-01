"""pick_numbers of asset_to_motion.py on synthetic surface points of nine pick shapes (sizes of real objects, walls
guessed), turned at a random yaw: the grasp the rule gives from the points equals the grasp it gives from the true sizes.

  python -m pytest realrobot/tests      or      python realrobot/tests/test_pick_numbers.py"""

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from asset_to_motion import pick_numbers, pick_plan  # noqa: E402
from nfrlib.geometry import rot_axis  # noqa: E402

cfg = json.loads((HERE.parent / "grasp_rule.json").read_text(encoding="utf-8"))


def cyl(rng, R, z0, z1, n):
    t, z = rng.uniform(0, 2 * math.pi, n), rng.uniform(z0, z1, n)
    return np.c_[R * np.cos(t), R * np.sin(t), z]


def annulus(rng, r0, r1, z, n):
    t, r = rng.uniform(0, 2 * math.pi, n), np.sqrt(rng.uniform(r0**2, r1**2, n))
    return np.c_[r * np.cos(t), r * np.sin(t), np.full(n, z)]


def cone(rng, r0, z0, r1, z1, n):
    u, t = rng.uniform(0, 1, n), rng.uniform(0, 2 * math.pi, n)
    r, z = r0 + (r1 - r0) * u, z0 + (z1 - z0) * u
    return np.c_[r * np.cos(t), r * np.sin(t), z]


def ellipsoid(rng, a, b, c, n):
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v * [a, b, c] + [0, 0, c]


def box_shell(rng, L, Wd, H, t, n):
    out = []
    k = n // 6
    x, z = rng.uniform(-L / 2, L / 2, k), rng.uniform(0, H, k)
    for y in (Wd / 2, Wd / 2 - t, -Wd / 2, -Wd / 2 + t):
        out.append(np.c_[x, np.full(k, y), z])
    y = rng.uniform(-Wd / 2, Wd / 2, k)
    for xx in (L / 2, L / 2 - t, -L / 2, -L / 2 + t):
        out.append(np.c_[np.full(k, xx), y, z])
    out.append(np.c_[rng.uniform(-L / 2, L / 2, k), rng.uniform(-Wd / 2, Wd / 2, k), np.zeros(k)])
    rim = []
    for _ in range(k):
        side = rng.integers(4)
        if side < 2:
            rim.append((rng.uniform(-L / 2, L / 2), (1 if side else -1) * (Wd / 2 - rng.uniform(0, t)), H))
        else:
            rim.append(((1 if side == 2 else -1) * (L / 2 - rng.uniform(0, t)), rng.uniform(-Wd / 2, Wd / 2), H))
    out.append(np.array(rim))
    return np.concatenate(out)


def mug(rng):
    P = [
        cyl(rng, 0.058, 0, 0.10, 3000),
        cyl(rng, 0.054, 0.006, 0.10, 2800),
        annulus(rng, 0.054, 0.058, 0.10, 200),
        annulus(rng, 0, 0.058, 0, 600),
        annulus(rng, 0, 0.054, 0.006, 500),
    ]
    t = rng.uniform(-math.pi / 2, math.pi / 2, 600)  # handle: half ring sticking out along +x
    P.append(np.c_[0.058 + 0.025 * np.cos(t), rng.uniform(-0.006, 0.006, 600), 0.055 + 0.025 * np.sin(t)])
    return np.concatenate(P)


def bowl(rng):
    return np.concatenate(
        [
            cone(rng, 0.04, 0, 0.075, 0.075, 4000),
            cone(rng, 0.037, 0.004, 0.071, 0.075, 3600),
            annulus(rng, 0.071, 0.075, 0.075, 200),
            annulus(rng, 0, 0.04, 0, 500),
            annulus(rng, 0, 0.037, 0.004, 400),
        ]
    )


def plate(rng):
    return np.concatenate(
        [
            annulus(rng, 0, 0.07, 0, 2000),
            annulus(rng, 0, 0.066, 0.004, 1800),
            cone(rng, 0.07, 0, 0.10, 0.03, 1500),
            cone(rng, 0.066, 0.004, 0.096, 0.03, 1500),
            annulus(rng, 0.096, 0.10, 0.03, 100),
        ]
    )


def tape(rng):
    return np.concatenate(
        [
            cyl(rng, 0.0515, 0, 0.05, 2500),
            cyl(rng, 0.038, 0, 0.05, 1800),
            annulus(rng, 0.038, 0.0515, 0, 800),
            annulus(rng, 0.038, 0.0515, 0.05, 800),
        ]
    )


def basket(rng):
    P = box_shell(rng, 0.25, 0.17, 0.128, 0.004, 9000)
    t = rng.uniform(0, math.pi, 800)  # carrying handle arching over the middle, from one long side to the other
    P2 = np.c_[rng.uniform(-0.008, 0.008, 800), -0.085 * np.cos(t), 0.128 + 0.07 * np.sin(t)]
    return np.concatenate([P, P2])


def pen_holder(rng):
    P = cyl(rng, 0.0575, 0, 0.09, 6000)
    ang = np.arctan2(P[:, 1], P[:, 0])
    keep = (np.floor(ang / 0.08) % 2 == 0) | (np.floor(P[:, 2] / 0.006) % 2 == 0)  # a mesh of wires
    ring = cyl(rng, 0.0575, 0.087, 0.09, 600)
    ring_in = cyl(rng, 0.0545, 0.087, 0.09, 600)
    return np.concatenate([P[keep], ring, ring_in, annulus(rng, 0, 0.0575, 0, 800)])


def make_shapes(rng):
    """the nine shapes with their finger closing direction and true sizes, drawn from rng in a fixed order"""
    return dict(
        cup=(mug(rng), "narrow", dict(width=0.116, height=0.10, container=True, wall=0.004)),
        bowl=(bowl(rng), "narrow", dict(width=0.150, height=0.075, container=True, wall=0.004)),
        plate=(plate(rng), "narrow", dict(width=0.200, height=0.030, container=True, wall=0.004)),
        basket=(basket(rng), "long", dict(width=0.250, height=0.128, container=True, wall=0.004)),
        tape=(tape(rng), "narrow", dict(width=0.103, height=0.050, container=True, wall=0.0135)),
        pen_holder=(pen_holder(rng), "narrow", dict(width=0.115, height=0.090, container=True, wall=0.003)),
        apple=(
            ellipsoid(rng, 0.0415, 0.0415, 0.0375, 5000),
            "narrow",
            dict(width=0.083, height=0.075, container=False, wall=None),
        ),
        orange=(
            ellipsoid(rng, 0.0415, 0.0415, 0.0375, 5000),
            "narrow",
            dict(width=0.083, height=0.075, container=False, wall=None),
        ),
        banana=(
            ellipsoid(rng, 0.10, 0.015, 0.015, 5000),
            "narrow",
            dict(width=0.030, height=0.030, container=False, wall=None),
        ),
    )


def same_grasp(g1, g2):
    return g1["kind"] == g2["kind"] and (
        g1["kind"] is None or (abs(g1["dy"] - g2["dy"]) < 0.006 and abs(g1["open"] - g2["open"]) < 0.006)
    )


def test_pick_numbers_give_the_true_size_grasp():
    rng = np.random.default_rng(0)
    shapes = make_shapes(rng)
    bad = []
    for name, (P, along, gt) in shapes.items():
        R = rot_axis([0, 0, 1], rng.uniform(0, math.pi))  # any yaw
        got = pick_numbers(P @ R.T + [0.3, -0.2, 0.0], along)
        g1, g2 = pick_plan(cfg, got), pick_plan(cfg, gt)
        same = same_grasp(g1, g2)
        print(
            f"{name:10s} W {1000 * got['width']:5.1f} H {1000 * got['height']:5.1f} (top {1000 * got['top']:5.1f} rim {1000 * got['rim']:5.1f}) "
            f"open {got['container']!s:5s} spread {got['middle_spread']:.2f} wall {'-' if got['wall'] is None else '%.1f' % (1000 * got['wall'])}"
            f" | grasp {g1['kind']} {'' if g1['kind'] is None else 'dy %.1f open %.0f dz %.1f' % (100 * g1['dy'], 1000 * g1['open'], 100 * g1['dz'])}"
            f" | true-size rule: {g2['kind']} {'' if g2['kind'] is None else 'dy %.1f open %.0f' % (100 * g2['dy'], 1000 * g2['open'])} {'OK' if same else 'DIFF'}"
        )
        if not same:
            bad.append(name)
    assert not bad, bad


if __name__ == "__main__":
    test_pick_numbers_give_the_true_size_grasp()
    print("PASS")
