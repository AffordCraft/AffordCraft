"""cross on synthetic asset data: three drawer units of different sizes (one of them with its asset data in another
folder) and a cabinet door that is the only member of its group.

- cross_rule.py: members sorted by photo file name, each takes the next member's asset (the last one the first one's);
  partner_extent_m = the partner's largest extent, k = measured_max_m / partner_extent_m (6 decimals); the only member
  of a group gets no partner; the partner's asset data file is named without a path.
- asset_to_motion.py --cross --partner-dir: a cross file for every member with a partner, none for the cabinet; the
  object whose asset data is in the other folder gets only its cross file. Each cross file has the numbers of the
  partner's asset scaled by k, i.e. the partner's ours_scaled file for the same k and measured size (all keys but the
  source); every length of the partner's ours file times k, directions, angles and joint choice unchanged.
- The ours and ours_scaled files and their table rows are the same as without --cross.
- A cross file whose k or partner extent does not match the asset data, or whose partner file is in none of the
  --partner-dir folders, stops the conversion.

  python -m pytest realrobot/tests      or      python realrobot/tests/test_cross.py"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_scaled as ts  # noqa: E402

TOOL = HERE.parent / "asset_to_motion.py"
WRITER = HERE.parent / "cross_rule.py"


def drawer_unit(folder, oid, s, rng):
    """the two-drawer unit of test_scaled.py with every length times s (largest extent 0.45 s)"""
    b = lambda lo, hi, n: ts.box(rng, s * np.asarray(lo), s * np.asarray(hi), n)  # noqa: E731
    body = b([-0.15, -0.20, 0.0], [0.15, 0.20, 0.45], 1500)
    top = b([0.15, -0.18, 0.25], [0.17, 0.18, 0.42], 400)
    bottom = b([0.15, -0.18, 0.05], [0.17, 0.18, 0.22], 400)
    bar_t = b([0.17, -0.06, 0.33], [0.19, 0.06, 0.34], 100)
    bar_b = b([0.17, -0.06, 0.13], [0.19, 0.06, 0.14], 100)
    drawer = lambda name, h: dict(  # noqa: E731
        name=name,
        type="prismatic",
        axis=[1.0, 0, 0],
        origin=h,
        open_sign=1.0,
        open_range=0.25 * s,
        part_label="drawer",
        matches_instruction=True,
        usable_range=True,
        handle=dict(point=h, long_axis=[0, 1.0, 0], source="part_named_handle"),
        outward_normal=[1.0, 0, 0],
        moving_links=[name.replace("joint", "link")],
    )
    ts.write_asset(
        folder,
        oid,
        [
            ("body", *body),
            ("link_top", np.concatenate([top[0], bar_t[0]]), np.concatenate([top[1], bar_t[1]])),
            ("link_bottom", np.concatenate([bottom[0], bar_b[0]]), np.concatenate([bottom[1], bar_b[1]])),
        ],
        [drawer("joint_bottom", [0.19 * s, 0.0, 0.135 * s]), drawer("joint_top", [0.19 * s, 0.0, 0.335 * s])],
        "drawer unit",
    )


def extent(folder, oid):
    d = json.loads((folder / f"{oid}__ours.json").read_text(encoding="utf-8"))
    return max(d["vertex_extent"]) * d.get("asset_only_scale", 1.0)


def make_inputs(tmp):
    """folder `here` (the run's --params): drawer units u1, u2 and the cabinet of test_scaled.py; folder `other`:
    drawer unit u3. objects.json in `here` lists all four."""
    rng = np.random.default_rng(5)
    here, other = tmp / "here", tmp / "other"
    here.mkdir()
    other.mkdir()
    drawer_unit(here, "u1", 1.0, rng)
    drawer_unit(here, "u2", 0.5, rng)
    drawer_unit(other, "u3", 0.8, rng)
    full = tmp / "full"
    full.mkdir()
    ts.make_inputs(full)
    for suffix in (".json", ".npz"):
        (here / f"cabinet__ours{suffix}").write_bytes((full / f"cabinet__ours{suffix}").read_bytes())
    measured = {"u1": 0.24, "u2": 0.15, "u3": 0.30, "cabinet": 0.67}
    objs = [dict(id=u, task="drawer", part_position="top", gt=dict(max_travel=0.1)) for u in ("u1", "u2", "u3")]
    objs.append(
        dict(id="cabinet", task="door", gt=dict(hinge="right", handle_to_hinge=0.44, axis_depth=0.03, max_open_deg=100))
    )
    (here / "objects.json").write_text(json.dumps(dict(objects=objs), indent=1), encoding="utf-8")
    spec = dict(
        groups=[
            dict(
                name="drawer, prismatic",
                members=[
                    dict(id="u1", photo="c.jpg", params=str(here / "u1__ours.json"), measured_max_m=measured["u1"]),
                    dict(id="u2", photo="a.jpg", params=str(here / "u2__ours.json"), measured_max_m=measured["u2"]),
                    dict(id="u3", photo="b.jpg", params=str(other / "u3__ours.json"), measured_max_m=measured["u3"]),
                ],
            ),
            dict(
                name="door, revolute, hinge right",
                members=[
                    dict(
                        id="cabinet",
                        photo="d.jpg",
                        params=str(here / "cabinet__ours.json"),
                        measured_max_m=measured["cabinet"],
                    )
                ],
            ),
        ]
    )
    (tmp / "spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    return here, other, objs, measured


def run(args, ok=True):
    r = subprocess.run([sys.executable, "-B"] + [str(x) for x in args], capture_output=True, text=True)
    if ok:
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r


def convert(here, out, scaled=None, cross=None, partner_dirs=None, ok=True):
    args = [TOOL, "--params", here, "--objects", here / "objects.json", "--out", out]
    if scaled is not None:
        args += ["--scaled", scaled]
    if cross is not None:
        args += ["--cross", cross]
    if partner_dirs:
        args += ["--partner-dir"] + list(partner_dirs)
    return run(args, ok)


def numbers_equal(a, b, tol=1e-9):
    """equal up to tol for numbers, exactly otherwise; keys other than source"""
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(numbers_equal(a[k], b[k], tol) for k in a if k != "source")
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(numbers_equal(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return ts.close(float(a), float(b), tol)
    return a == b


def test_cross():
    fails = []

    def check(name, ok, detail=""):
        print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
        if not ok:
            fails.append(name)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        here, other, objs, measured = make_inputs(tmp)
        cross = tmp / "cross.json"
        run([WRITER, "--spec", tmp / "spec.json", "--out", cross])
        doc = json.loads(cross.read_text(encoding="utf-8"))
        ent = {e["id"]: e for e in doc["objects"]}
        check("cross file schema", doc.get("schema") == "cross-rule/1", doc.get("schema"))
        check(
            "group order by photo file name",
            [g["order"] for g in doc["groups"]] == [["u2", "u3", "u1"], ["cabinet"]],
            str([g["order"] for g in doc["groups"]]),
        )
        want = {"u2": "u3", "u3": "u1", "u1": "u2"}
        for oid, p in want.items():
            e = ent[oid]
            ext = extent(other if p == "u3" else here, p)
            check(f"{oid}: partner is the next member", e.get("partner") == p, f"{e.get('partner')}")
            check(f"{oid}: partner file named without a path", e.get("partner_params_file") == f"{p}__ours.json")
            check(f"{oid}: partner extent", ts.close(e["partner_extent_m"], ext), f"{e['partner_extent_m']} / {ext}")
            check(f"{oid}: k = measured / partner extent", e["k"] == round(measured[oid] / ext, 6), f"{e['k']}")
        check("cabinet: only member of its group, no partner", ent["cabinet"].get("partner") is None)

        plain = tmp / "plain"
        convert(here, plain)
        scale = tmp / "scale.json"
        scale.write_text(json.dumps(ts.rule_for(here, objs, 1.0), indent=1), encoding="utf-8")
        both = tmp / "both"
        noc = tmp / "scaled_only"
        convert(here, noc, scaled=scale)
        convert(here, both, scaled=scale, cross=cross, partner_dirs=[here, other])
        made = sorted(p.name for p in both.glob("*__cross.json"))
        check("cross files for u1, u2, u3 only", made == [f"{u}__cross.json" for u in ("u1", "u2", "u3")], str(made))
        check("u3 (asset data in the other folder): no ours file", not (both / "u3__ours.json").exists())
        table = (both / "tasks_table.md").read_text(encoding="utf-8")
        check("table: cabinet has no cross", "| cabinet | cross | no other object in its group: none |" in table)
        check(
            "table: u3 has its cross row only",
            [r.split(" | ")[1] for r in table.splitlines() if "| u3 |" in r] == ["cross"],
        )

        for oid, p in want.items():
            c = json.loads((both / f"{oid}__cross.json").read_text(encoding="utf-8"))
            e = ent[oid]
            src = c["source"]
            check(
                f"{oid}: source names the partner",
                src.get("partner") == p and src.get("candidate_id") == f"synthetic_{p}",
            )
            check(f"{oid}: k recorded", ts.close(src["scaled_to_measured"]["k"], measured[oid] / e["partner_extent_m"]))
            check(f"{oid}: cross file sha256 recorded", len(src["scaled_to_measured"]["rule_sha256"]) == 64)
            # the partner's asset scaled by k with the same entry: its ours_scaled file for that k
            pf = other if p == "u3" else here
            ref_dir = tmp / f"ref_{oid}"
            ref_dir.mkdir()
            for suffix in (".json", ".npz"):
                (ref_dir / f"{p}__ours{suffix}").write_bytes((pf / f"{p}__ours{suffix}").read_bytes())
            o = dict(next(x for x in objs if x["id"] == oid), id=p)
            (ref_dir / "objects.json").write_text(json.dumps(dict(objects=[o])), encoding="utf-8")
            ext = extent(pf, p)
            k = measured[oid] / ext
            r = dict(objects=[dict(id=p, delivered=True, measured_max_m=measured[oid], estimated_max_m=ext, k=k)])
            (ref_dir / "scale.json").write_text(json.dumps(r), encoding="utf-8")
            convert(ref_dir, ref_dir / "out", scaled=ref_dir / "scale.json")
            ref = json.loads((ref_dir / "out" / f"{p}__ours_scaled.json").read_text(encoding="utf-8"))
            check(f"{oid}: numbers of {p}'s asset scaled by k", numbers_equal(c, ref))
            ours = json.loads((ref_dir / "out" / f"{p}__ours.json").read_text(encoding="utf-8"))
            check(f"{oid}: max_travel = {p}'s x k", ts.close(c["max_travel"], k * ours["max_travel"]))
            check(
                f"{oid}: front face = {p}'s x k",
                all(ts.close(c["front_face"][x], k * ours["front_face"][x]) for x in ("width", "height", "depth")),
            )
            check(
                f"{oid}: joint and direction as {p}'s",
                c["joint"] == ours["joint"] and c["open_dir"] == ours["open_dir"],
            )

        for f in sorted(noc.glob("*.json")):
            check(
                f"{f.name} as without --cross",
                json.loads(f.read_text(encoding="utf-8")) == json.loads((both / f.name).read_text(encoding="utf-8")),
            )
        rows = lambda d: [
            r for r in (d / "tasks_table.md").read_text(encoding="utf-8").splitlines() if "| cross |" not in r
        ]  # noqa: E731
        check("table rows other than cross as without --cross", rows(noc) == rows(both))
        check(
            "ours files as without --scaled and --cross",
            all(
                json.loads((plain / f.name).read_text(encoding="utf-8")) == json.loads(f.read_text(encoding="utf-8"))
                for f in both.glob("*__ours.json")
            ),
        )

        # mismatches stop the conversion
        for what, change in (
            ("k", lambda e: e.update(k=e["k"] + 1e-3)),
            ("partner extent", lambda e: e.update(partner_extent_m=e["partner_extent_m"] + 0.002)),
        ):
            bad = json.loads(cross.read_text(encoding="utf-8"))
            change(next(e for e in bad["objects"] if e["id"] == "u1"))
            bf = tmp / f"bad_{what.replace(' ', '_')}.json"
            bf.write_text(json.dumps(bad, indent=1), encoding="utf-8")
            r = convert(here, tmp / f"out_bad_{what.replace(' ', '_')}", cross=bf, partner_dirs=[here, other], ok=False)
            check(
                f"wrong {what} stops",
                r.returncode != 0 and "u1" in (r.stdout + r.stderr),
                (r.stdout + r.stderr).strip()[-120:],
            )
        r = convert(here, tmp / "out_missing", cross=cross, partner_dirs=[here], ok=False)
        check(
            "partner file in no --partner-dir folder stops",
            r.returncode != 0 and "--partner-dir" in (r.stdout + r.stderr),
        )
    assert not fails, fails


if __name__ == "__main__":
    test_cross()
    print("ALL PASS")
