"""ours_scaled on synthetic asset data (a two-drawer unit, a hinged cabinet door, a bowl, a closed can and an object
without an asset):

- asset_to_motion.py --scaled with k = 1: every ours_scaled file has the ours numbers.
- k = 0.5: every length is halved; directions, angles, joint choice and flags stay. For picks the rule measures the rim
  with a few fixed bands (1 cm below the rim top, 3 mm above it, at least 5 mm sideways), so the rim height and wall of
  a container need not halve exactly; their ratios are printed and checked within 10 %. The rim height is read in a
  ring at least 1 cm wide inside the outer boundary, so the rim value of a closed object with a rounded top need not
  halve exactly either (4 % off at k = 0.5 for a ball 0.20 m across); pick_plan does not read that value, and the
  closed object here is a can.
- The ours files and the ours and gt rows of the table are the same as without --scaled.

  python -m pytest realrobot/tests      or      python realrobot/tests/test_scaled.py"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_pick_numbers as tp  # noqa: E402

TOOL = HERE.parent / "asset_to_motion.py"
SCHEMA = "affordcraft-asset-params/1"
LEN = {"max_travel", "handle_to_hinge", "axis_depth", "width", "height", "wall", "top", "rim"}
LENS = {"axis_from_handle", "footprint"}
RIM = {"rim", "wall"}  # container rim measures: fixed bands in the rule


def box(rng, lo, hi, n):
    """points and outward normals on the six faces of an axis-aligned box, n per face"""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    P, N = [], []
    for ax in range(3):
        for s, v in ((-1.0, lo[ax]), (1.0, hi[ax])):
            u = rng.uniform(lo, hi, size=(n, 3))
            u[:, ax] = v
            nrm = np.zeros((n, 3))
            nrm[:, ax] = s
            P.append(u)
            N.append(nrm)
    return np.concatenate(P), np.concatenate(N)


def write_asset(folder, oid, parts, joints, category):
    """asset data file <oid>__ours.json + .npz from parts [(link name, points, normals)]"""
    names = [p[0] for p in parts]
    P = np.concatenate([p[1] for p in parts])
    N = np.concatenate([p[2] for p in parts])
    link = np.concatenate([np.full(len(p[1]), i) for i, p in enumerate(parts)]).astype(np.int16)
    np.savez_compressed(
        folder / f"{oid}__ours.npz",
        points=P.astype(np.float32),
        normals=N.astype(np.float32),
        link=link,
        handle=np.zeros(len(P), bool),
    )
    doc = dict(
        schema=SCHEMA,
        object_id=oid,
        condition="ours",
        units="m",
        up="+z",
        asset_only_scale=1.0,
        bbox=dict(min=P.min(0).tolist(), max=P.max(0).tolist()),
        vertex_extent=(P.max(0) - P.min(0)).tolist(),
        joints=joints,
        link_names=names,
        points_file=f"{oid}__ours.npz",
        source=dict(candidate_id=f"synthetic_{oid}", grounding=dict(category=category)),
    )
    (folder / f"{oid}__ours.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")


def make_inputs(folder):
    rng = np.random.default_rng(3)
    # two-drawer unit: body 0.30 deep, 0.40 wide, 0.45 high, front face at x = 0.15; drawer fronts with bar handles
    body = box(rng, [-0.15, -0.20, 0.0], [0.15, 0.20, 0.45], 1500)
    top = box(rng, [0.15, -0.18, 0.25], [0.17, 0.18, 0.42], 400)
    bottom = box(rng, [0.15, -0.18, 0.05], [0.17, 0.18, 0.22], 400)
    bar_t = box(rng, [0.17, -0.06, 0.33], [0.19, 0.06, 0.34], 100)
    bar_b = box(rng, [0.17, -0.06, 0.13], [0.19, 0.06, 0.14], 100)
    drawer = lambda name, h: dict(
        name=name,
        type="prismatic",
        axis=[1.0, 0, 0],
        origin=h,
        open_sign=1.0,
        open_range=0.25,  # noqa: E731
        part_label="drawer",
        matches_instruction=True,
        usable_range=True,
        handle=dict(point=h, long_axis=[0, 1.0, 0], source="part_named_handle"),
        outward_normal=[1.0, 0, 0],
        moving_links=[name.replace("joint", "link")],
    )
    write_asset(
        folder,
        "drawers",
        [
            ("body", *body),
            ("link_top", np.concatenate([top[0], bar_t[0]]), np.concatenate([top[1], bar_t[1]])),
            ("link_bottom", np.concatenate([bottom[0], bar_b[0]]), np.concatenate([bottom[1], bar_b[1]])),
        ],
        [drawer("joint_bottom", [0.19, 0.0, 0.135]), drawer("joint_top", [0.19, 0.0, 0.335])],
        "drawer unit",
    )
    # cabinet with one door hinged on its right edge (seen from the front), handle near the left edge
    body = box(rng, [-0.12, -0.25, 0.0], [0.12, 0.25, 0.60], 1500)
    door = box(rng, [0.12, -0.24, 0.02], [0.14, 0.24, 0.58], 800)
    knob = box(rng, [0.14, -0.21, 0.29], [0.16, -0.19, 0.31], 50)
    write_asset(
        folder,
        "cabinet",
        [("body", *body), ("door", np.concatenate([door[0], knob[0]]), np.concatenate([door[1], knob[1]]))],
        [
            dict(
                name="joint_door",
                type="revolute",
                axis=[0, 0, 1.0],
                origin=[0.13, 0.24, 0.30],
                open_sign=1.0,
                open_range=1.9,
                part_label="door",
                matches_instruction=True,
                usable_range=True,
                handle=dict(point=[0.16, -0.20, 0.30], long_axis=None, source="part_named_handle"),
                outward_normal=[1.0, 0, 0],
                moving_links=["door"],
            )
        ],
        "cabinet",
    )
    P = 1.5 * tp.bowl(rng)  # an open bowl, 0.225 m across
    write_asset(folder, "bowl", [("body", P, np.zeros_like(P))], [], "bowl")
    P = np.concatenate(
        [
            tp.cyl(rng, 0.0375, 0.0, 0.11, 4000),
            tp.annulus(rng, 0.0, 0.0375, 0.11, 1200),
            tp.annulus(rng, 0.0, 0.0375, 0.0, 1200),
        ]
    )  # a closed can, 75 mm across, 110 mm high
    write_asset(folder, "can", [("body", P, np.zeros_like(P))], [], "can")
    (folder / "export_manifest.json").write_text(
        json.dumps(
            dict(
                objects=[
                    dict(
                        id="lamp",
                        conditions=dict(ours=dict(status="construction_failed", failure="candidate_budget_exhausted")),
                    )
                ]
            )
        ),
        encoding="utf-8",
    )
    objs = [
        dict(id="drawers", task="drawer", part_position="top", gt=dict(max_travel=0.2)),
        dict(
            id="cabinet", task="door", gt=dict(hinge="right", handle_to_hinge=0.44, axis_depth=0.03, max_open_deg=100)
        ),
        dict(id="bowl", task="pick", gt=dict(width=0.225, height=0.112, container=True, wall=0.006)),
        dict(id="can", task="pick", gt=dict(width=0.075, height=0.11, container=False, wall=None)),
        dict(id="lamp", task="pick", gt=dict(width=None, height=None, container=None, wall=None)),
    ]
    (folder / "objects.json").write_text(json.dumps(dict(objects=objs), indent=1), encoding="utf-8")
    return objs


def rule_for(params, objs, k):
    out = []
    for o in objs:
        f = params / f"{o['id']}__ours.json"
        if f.is_file():
            d = json.loads(f.read_text())
            ext = max(d["vertex_extent"]) * d.get("asset_only_scale", 1.0)
            out.append(dict(id=o["id"], delivered=True, measured_max_m=k * ext, estimated_max_m=ext, k=k))
        else:
            out.append(dict(id=o["id"], delivered=False))
    return dict(objects=out)


def run(params, out, scaled=None):
    args = [
        sys.executable,
        "-B",
        str(TOOL),
        "--params",
        str(params),
        "--objects",
        str(params / "objects.json"),
        "--out",
        str(out),
    ]
    if scaled is not None:
        args += ["--scaled", str(scaled)]
    r = subprocess.run(args, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return out


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def test_scaled():
    fails = []

    def check(name, ok, detail=""):
        print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
        if not ok:
            fails.append(name)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        params = tmp / "params"
        params.mkdir()
        objs = make_inputs(params)
        plain = run(params, tmp / "plain")
        for k in (1.0, 0.5):
            rf = tmp / f"rule_k{k}.json"
            rf.write_text(json.dumps(rule_for(params, objs, k), indent=1))
            od = run(params, tmp / f"k{k}", rf)
            for o in objs:
                oid = o["id"]
                a = json.loads((od / f"{oid}__ours.json").read_text())
                b = json.loads((od / f"{oid}__ours_scaled.json").read_text())
                if a.get("declined"):
                    check(
                        f"k={k} {oid}: declined as ours",
                        bool(b.get("declined")) and b.get("reason") == a.get("reason"),
                        a.get("reason"),
                    )
                    continue
                kk = b["source"]["scaled_to_measured"]["k"]
                check(f"k={k} {oid}: k recorded", close(kk, k), f"{kk}")
                for key in sorted(set(a) | set(b)):
                    if key == "source":
                        continue
                    va, vb = a.get(key), b.get(key)
                    if key in LEN and va is not None:
                        ratio = vb / va if va else float("nan")
                        if k != 1.0 and key in RIM and a.get("container"):
                            print(
                                f"INFO k={k} {oid}: {key} {va:.4f} -> {vb:.4f} m, ratio {ratio:.4f} (rule bands are fixed)"
                            )
                            check(
                                f"k={k} {oid}: {key} within 10 % of k", abs(ratio - k) <= 0.1 * k, f"ratio {ratio:.4f}"
                            )
                        elif k != 1.0 and key in ("width", "height") and a.get("container"):
                            # a container's width and height are read at the rim
                            print(f"INFO k={k} {oid}: {key} {va:.4f} -> {vb:.4f} m, ratio {ratio:.4f}")
                            check(
                                f"k={k} {oid}: {key} within 10 % of k", abs(ratio - k) <= 0.1 * k, f"ratio {ratio:.4f}"
                            )
                        else:
                            check(f"k={k} {oid}: {key} x k", close(vb, k * va), f"{va:.5f} -> {vb:.5f}")
                    elif key in LENS:
                        check(f"k={k} {oid}: {key} x k", all(close(y, k * x) for x, y in zip(va, vb)), f"{va} -> {vb}")
                    elif key == "front_face":
                        check(f"k={k} {oid}: front_face x k", all(close(vb[c], k * va[c]) for c in va), f"{va} -> {vb}")
                    elif isinstance(va, float):
                        tol = 1e-9 if key != "middle_spread" else 0.05
                        check(
                            f"k={k} {oid}: {key} unchanged",
                            close(va, vb, tol) if k != 1.0 else va == vb,
                            f"{va} -> {vb}",
                        )
                    elif isinstance(va, list) and va and isinstance(va[0], float):
                        check(
                            f"k={k} {oid}: {key} unchanged", all(close(x, y) for x, y in zip(va, vb)), f"{va} -> {vb}"
                        )
                    else:
                        check(f"k={k} {oid}: {key} unchanged", va == vb, f"{va!r} -> {vb!r}")
            # ours untouched by --scaled
            for o in objs:
                check(
                    f'k={k} {o["id"]}: ours file as without --scaled',
                    json.loads((plain / f"{o['id']}__ours.json").read_text())
                    == json.loads((od / f"{o['id']}__ours.json").read_text()),
                )
            rows = lambda d: [
                r
                for r in (d / "tasks_table.md").read_text(encoding="utf-8").splitlines()
                if "| ours |" in r or "| gt |" in r
            ]  # noqa: E731
            check(f"k={k}: ours and gt rows of the table as without --scaled", rows(plain) == rows(od))
    assert not fails, fails


if __name__ == "__main__":
    test_scaled()
    print("ALL PASS")
