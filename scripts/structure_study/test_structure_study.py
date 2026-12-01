"""Synthetic tests of the structure comparison (CPU; no model, no catalog, no GPU, no recorded data).

python -m unittest discover -s scripts/structure_study"""

import hashlib, io, json, random, shutil, sys, tempfile, unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import numpy as np  # noqa: E402

import analyze  # noqa: E402
import make_objects  # noqa: E402
import make_reworded_inputs as mri  # noqa: E402
import near_duplicates  # noqa: E402
import render_objects  # noqa: E402
import select_first_choice as sfc  # noqa: E402
from structure import KEYS, VERB, PART_T, CAT_T, signature, ddl, main_part  # noqa: E402
from affordcraft.contracts import ConstructionPolicy  # noqa: E402
from affordcraft.mechanism import requirement, vocabulary  # noqa: E402
from affordcraft.search import BudgetedConstruction  # noqa: E402


# ---------------------------------------------------------------- a synthetic PartNet-like library
def urdf_text(joints):
    links = ['<link name="base"/>'] + [f'<link name="link_{i}"/>' for i in range(len(joints))]
    js = [
        f'<joint name="joint_{i}" type="{m}"><parent link="base"/><child link="link_{i}"/><axis xyz="0 0 1"/>'
        f'<limit lower="0" upper="{1.57 if m == "revolute" else 0.4}" effort="0" velocity="0"/></joint>'
        for i, m in enumerate(joints)
    ]
    return '<robot name="r">' + "".join(links + js) + "</robot>"


def make_entry(root, cid, category, parts, textured=True):
    """parts: [(label, 'revolute' | 'prismatic')] moving parts; [] gives an articulated entry without moving parts"""
    d = Path(root) / cid
    d.mkdir(parents=True)
    (d / "mobility.urdf").write_text(urdf_text([m for _, m in parts]))
    (d / "bounding_box.json").write_text(json.dumps({"min": [-0.5, -0.5, -0.5], "max": [0.5, 0.5, 0.5]}))
    if textured:
        (d / "textured_objs").mkdir()
    sem = [
        {"joint_semantic": "hinge" if m == "revolute" else "slider", "link": f"link_{i}", "part": label}
        for i, (label, m) in enumerate(parts)
    ]
    sem.append({"joint_semantic": "static", "link": "base", "part": "body"})
    return {
        "candidate_id": cid,
        "category": category,
        "urdf": {"path": str(d / "mobility.urdf")},
        "source_dir": str(d),
        "semantic_parts": sem,
        "motion_types": sorted({m for _, m in parts}),
    }


def rigid(cid, category):
    return {"candidate_id": cid, "category": category, "motion_types": ["dynamic_rigid"]}


PART_SETS = [
    [("door", "revolute")],
    [("rotation_door", "revolute"), ("door", "revolute")],
    [("door", "prismatic")],
    [("drawer", "prismatic")],
    [("drawer", "prismatic"), ("drawer", "prismatic"), ("button", "prismatic")],
    [("lid", "revolute")],
    [("lid", "prismatic")],
    [("cap", "revolute"), ("drawer", "prismatic")],
    [("door", "revolute"), ("lid", "prismatic")],
]


def library(root, n=60, seed=3):
    rnd = random.Random(seed)
    lib = {}
    for i in range(n):
        cid = str(1000 + i)
        category = ("Cab", "Box")[i % 2]
        lib[cid] = rigid(cid, category) if i % 10 == 9 else make_entry(root, cid, category, rnd.choice(PART_SETS))
    return lib


def objects_of(lib, cids, vocab):
    out = []
    for c in cids:
        e = lib[c]
        s = signature(e)
        mc, mm = main_part(s)
        instr = PART_T.format(e["category"], VERB[(mc, mm)])
        left = [x for x in lib if x != c and lib[x]["category"] == e["category"]]
        out.append(
            dict(
                cid=c,
                category=e["category"],
                signature=s,
                heldout_exclude=[c],
                category_left=len(left),
                main_part=dict(part_class=mc, motion=mm, verb=VERB[(mc, mm)]),
                instruction_category=CAT_T.format(e["category"]),
                instruction_part=instr,
                part_requirement=requirement(instr, vocab),
                same_signature_left=sum(signature(lib[x]) == s for x in left),
                same_ddl_left=sum(ddl(signature(lib[x])) == ddl(s) for x in left),
            )
        )
    return out


def has_parts(e, req):
    """independent of affordcraft.mechanism.satisfies: a moving part of a required word and motion"""
    for p in e.get("semantic_parts") or []:
        if p["joint_semantic"] not in ("hinge", "slider"):
            continue
        motion = "revolute" if p["joint_semantic"] == "hinge" else "prismatic"
        label = {"rotation_door": "door", "cap": "lid"}.get(p["part"], p["part"])
        if (req["motion"] is None or req["motion"] == motion) and (not req["part_words"] or label in req["part_words"]):
            return True
    return False


class Structure(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_signature(self):
        parts = [
            ("rotation_door", "revolute"),
            ("door", "revolute"),
            ("drawer", "prismatic"),
            ("cap", "revolute"),
            ("tray", "prismatic"),
            ("button", "prismatic"),
            ("hatch", "revolute"),
        ]
        e = make_entry(self.tmp.name, "1", "Cab", parts)
        e["semantic_parts"].append({"joint_semantic": "slider+", "link": "x", "part": "drawers"})
        e["semantic_parts"].append({"joint_semantic": "heavy", "link": "y", "part": "door"})
        e["semantic_parts"].append({"joint_semantic": "free", "link": "z", "part": "lid"})
        s = signature(e)
        self.assertEqual(s, {"door:revolute": 3, "drawer:prismatic": 3, "lid:revolute": 1, "other:prismatic": 1})
        self.assertEqual(list(s), [k for k in KEYS if k in s])
        self.assertEqual(ddl(s), {"door:revolute": 3, "drawer:prismatic": 3, "lid:revolute": 1})
        self.assertEqual(signature(rigid("2", "Cab")), {})
        no_urdf = dict(e)
        no_urdf.pop("urdf")
        self.assertEqual(signature(no_urdf), {})
        self.assertEqual(signature(make_entry(self.tmp.name, "3", "Cab", [])), {})

    def test_main_part(self):
        self.assertEqual(main_part({"door:revolute": 1, "lid:prismatic": 1}), ("door", "revolute"))
        self.assertEqual(main_part({"lid:revolute": 1, "lid:prismatic": 1}), ("lid", "revolute"))
        self.assertEqual(main_part({"drawer:prismatic": 2, "door:prismatic": 1}), ("drawer", "prismatic"))
        self.assertEqual(main_part({"lid:prismatic": 2, "lid:revolute": 1, "other:revolute": 5}), ("lid", "prismatic"))
        self.assertEqual(main_part({"drawer:revolute": 1, "lid:revolute": 1}), ("drawer", "revolute"))

    def test_part_instruction_is_read(self):
        vocab = {"door", "drawer", "lid", "button"}
        for (c, m), verb in VERB.items():
            req = requirement(PART_T.format("Cab", verb), vocab)
            self.assertIn(c, req["part_words"], verb)
        self.assertIsNone(requirement(CAT_T.format("Cab"), vocab))


class Statistics(unittest.TestCase):
    def test_mcnemar(self):
        x = [True] * 5 + [False] * 3
        y = [False] * 5 + [False] * 3
        self.assertEqual(analyze.mcnemar(x, y), (5, 0, 0.0625))
        self.assertEqual(analyze.mcnemar([True, False], [False, True]), (1, 1, 1.0))
        self.assertEqual(analyze.mcnemar([True, True], [True, True]), (0, 0, 1.0))
        b, c, p = analyze.mcnemar([True] * 9 + [False], [False] * 9 + [True])
        self.assertEqual((b, c), (9, 1))
        self.assertAlmostEqual(p, 2 * (1 + 10) / 2**10)

    def test_sign_test_and_wilson(self):
        self.assertEqual(analyze.sign_test([-1, -2, 0, -1, -3]), (4, 0, 0.125))
        self.assertEqual(analyze.sign_test([0, 0]), (0, 0, 1.0))
        self.assertIsNone(analyze.wilson(0, 0))
        self.assertEqual(analyze.wilson(5, 10), [23.7, 76.3])

    def test_fmt_p(self):
        self.assertEqual(
            [analyze.fmt_p(p) for p in (0.64, 1.0, 0.0356, 0.0012, 0.0004)],
            ["0.64", "1.0", "0.036", "0.0012", "<0.001"],
        )


class Analysis(unittest.TestCase):
    """Records of select_first_choice.py simulated on a synthetic library; rows and summary against independent
    recounts (the synthetic check of the analysis)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for d in (analyze.CATALOG, analyze.SIG, analyze.CATEGORY):
            d.clear()
        self.lib = library(self.tmp.name)
        self.vocab = vocabulary(self.lib.values())
        movable = [c for c, e in self.lib.items() if ddl(signature(e))]
        self.O = objects_of(self.lib, movable[:30], self.vocab)

    def records(self, seed=7):
        rnd = random.Random(seed)
        recs = {"cat": [], "part": [], "wtv": []}
        truth = {}
        ids = list(self.lib)
        for o in self.O:
            P = rnd.sample([c for c in ids if c != o["cid"]], 12)
            t = truth[o["cid"]] = {}
            for run in ("cat", "part"):
                i = "object_" + o["cid"]
                k = rnd.random()
                req = o["part_requirement"] if run == "part" else None
                if k < 0.1:
                    recs[run].append(dict(input_id=i, failure_reason="target_not_localized", attempts=[]))
                    t[run] = dict(S=None, T=None, Su=None, Tv=None)
                    continue
                pooled = [dict(candidate_id=c) for c in P]
                tv = next((c for c in P if req is None or has_parts(self.lib[c], req)), None)
                if run == "part" and k < 0.25:
                    recs[run].append(
                        dict(
                            input_id=i,
                            failure_reason=analyze.NO_POOLED_PART,
                            attempts=[],
                            ordered_candidate_pool=pooled,
                            task_requirement=req,
                        )
                    )
                    w = rnd.choice(P[:5])
                    recs["wtv"].append(
                        dict(
                            input_id=i,
                            failure_reason=analyze.STOP,
                            first_construction=w,
                            attempts=[dict(candidate_id=w)],
                        )
                    )
                    t[run] = dict(S=None, T=P[0], Su=w, Tv=tv)
                    continue
                n_rej = rnd.randint(0, 4)
                n_unmet = rnd.randint(0, 2) if run == "part" else 0
                order = rnd.sample(P[:5], 5) + P[5:]
                att = [dict(candidate_id=c, status="semantic_rejection") for c in order[:n_rej]]
                att += [dict(candidate_id=c, status="task_requirement_unmet") for c in order[n_rej : n_rej + n_unmet]]
                stop = order[n_rej + n_unmet]
                att.append(dict(candidate_id=stop))
                recs[run].append(
                    dict(
                        input_id=i,
                        failure_reason=analyze.STOP,
                        first_construction=stop,
                        attempts=att,
                        ordered_candidate_pool=pooled,
                        task_requirement=req,
                    )
                )
                t[run] = dict(S=stop, T=P[0], Su=order[n_rej], Tv=tv)
        return recs, truth

    def test_rows_and_summary(self):
        recs, truth = self.records()
        by = {k: {r["input_id"]: r for r in v} for k, v in recs.items()}
        analyze.CATALOG.update(self.lib)
        rows = analyze.object_rows(self.O, by["cat"], by["part"], by["wtv"], ConstructionPolicy(selection_checks=True))
        for r in rows:
            t = truth[r["cid"]]
            self.assertEqual((r["S"], r["T"]), (t["cat"]["S"], t["cat"]["T"]))
            self.assertEqual(
                (r["Sv"], r["Tu"], r["Su"], r["Tv"]), (t["part"]["S"], t["part"]["T"], t["part"]["Su"], t["part"]["Tv"])
            )
            for c in (r[k] for k in ("S", "T", "Sv", "Tv", "Su", "Tu")):
                if c is not None:
                    self.assertEqual(
                        r["entries"][c], dict(category=self.lib[c]["category"], signature=signature(self.lib[c]))
                    )
            if r["S"] is not None:
                self.assertEqual(
                    r["S_rank"],
                    [x["candidate_id"] for x in by["cat"]["object_" + r["cid"]]["ordered_candidate_pool"]].index(r["S"])
                    + 1,
                )
        # the summary reads only the rows (written and read back as JSON lines)
        path = Path(self.tmp.name) / "rows.jsonl"
        analyze.write_rows(path, rows)
        for d in (analyze.CATALOG, analyze.SIG, analyze.CATEGORY):
            d.clear()
        res = analyze.summarize(analyze.read_rows(path), [], self.O, {})

        def recount(s, t, f):
            b = c = 0
            for r in rows:
                xs, ys = f(r, r[s]), f(r, r[t])
                b += xs and not ys
                c += ys and not xs
            return b, c

        def structure_ok(r, c):
            return c is not None and ddl(signature(self.lib[c])) == ddl(r["gt_signature"])

        def part_ok(r, c):
            return c is not None and signature(self.lib[c]).get(r["main_part"], 0) >= 1

        for key, s, t in (
            ("category_only", "S", "T"),
            ("part_named_unverified", "Su", "Tu"),
            ("part_named_verified", "Sv", "Tv"),
        ):
            b = res[key]
            self.assertEqual((b["ddl_exact"]["S_only"], b["ddl_exact"]["T_only"]), recount(s, t, structure_ok), key)
            self.assertEqual(b["missing_S"], sum(r[s] is None for r in rows), key)
            self.assertEqual(b["same_entry"]["n"], sum(1 for r in rows if r[s] is not None and r[s] == r[t]), key)
            if key != "category_only":
                h = b["has_named_part"]
                self.assertEqual((h["S_only"], h["T_only"]), recount(s, t, part_ok), key)
                self.assertEqual(h["S"], sum(part_ok(r, r[s]) for r in rows), key)
        self.assertEqual(res["describe"]["wtv_needed"], len(recs["wtv"]))
        self.assertEqual(res["describe"]["wtv_missing"], 0)
        self.assertEqual(
            res["describe"]["S_within_first_five"]["of"], sum(r["S"] is not None for r in rows)
        )  # stops lie in the first batch here
        self.assertEqual(res["describe"]["S_within_first_five"]["n"], res["describe"]["S_within_first_five"]["of"])
        share = sum(o["same_ddl_left"] / o["category_left"] for o in self.O) / len(self.O)
        self.assertEqual(res["library_share"]["structure"], round(share, 4))
        self.assertIn("Category only", analyze.table(res))

    def test_part_without_verification_run_missing(self):
        recs, truth = self.records()
        by = {k: {r["input_id"]: r for r in v} for k, v in recs.items()}
        analyze.CATALOG.update(self.lib)
        rows = analyze.object_rows(self.O, by["cat"], by["part"], {}, ConstructionPolicy(selection_checks=True))
        used = [r for r in rows if r["wtv_used"]]
        self.assertTrue(used)
        self.assertTrue(all(r["Su"] is None and not r["wtv_present"] for r in used))
        res = analyze.summarize(rows, [], self.O, {})
        self.assertEqual(res["describe"]["wtv_missing"], len(used))

    def reworded_records(self, seed=11):
        rnd = random.Random(seed)
        out = {}
        truth = {}
        for o in self.O:
            i = "reworded_" + o["cid"]
            if rnd.random() < 0.1:
                out[i] = dict(input_id=i, failure_reason="target_not_localized", attempts=[], phase_timings=[])
                truth[o["cid"]] = (None, None, 0)
                continue
            P = rnd.sample([c for c in self.lib if c != o["cid"]], 10)
            n_rej = rnd.randint(0, 6)
            att = [dict(candidate_id=c, status="semantic_rejection") for c in P[:n_rej]] + [dict(candidate_id=P[n_rej])]
            calls = 1 + n_rej // 5
            out[i] = dict(
                input_id=i,
                failure_reason=analyze.STOP,
                first_construction=P[n_rej],
                attempts=att,
                ordered_candidate_pool=[dict(candidate_id=c) for c in P],
                task_requirement=None,
                grounding=dict(localized=True, operated_part=rnd.choice(["door panel", "top", "drawers"])),
                phase_timings=[dict(phase="grounding", timing_status="measured_runtime")]
                + [dict(phase="multimodal_ranking", timing_status="measured_runtime")] * calls,
                total_wall_seconds=10.0,
            )
            truth[o["cid"]] = (P[n_rej], P[0], calls)
        return out, truth

    def test_reworded_rows_and_summary(self):
        recs, truth = self.reworded_records()
        analyze.CATALOG.update(self.lib)
        assign = {o["cid"]: dict(template=int(o["cid"]) % 3) for o in self.O}
        rows, checks = analyze.reworded_rows(self.O, recs, assign)
        localized = sum(1 for o in self.O if truth[o["cid"]][0] is not None)
        self.assertEqual(
            checks, dict(task_requirement_none=localized, first_eligible_is_first_construction=len(self.O))
        )
        for r in rows:
            S, T, calls = truth[r["cid"]]
            self.assertEqual((r["S"], r["T"], r["rank_calls"], r["template"]), (S, T, calls, int(r["cid"]) % 3))
            if S is not None:
                part = r["main_part"].split(":")[0]
                op = recs["reworded_" + r["cid"]]["grounding"]["operated_part"]
                self.assertEqual(r["op_names_class"], part in op.replace("drawers", "drawer").split())
        templates = {k: dict(phrases=["a", "b", "c"]) for k in {r["main_part"] for r in rows}}
        res = analyze.summarize([], rows, self.O, dict(templates=templates))
        h = res["part_reworded"]["has_named_part"]
        S = sum(1 for r in rows if r["S"] is not None and signature(self.lib[r["S"]]).get(r["main_part"], 0) >= 1)
        self.assertEqual(h["S"], S)
        self.assertEqual(res["part_reworded_grounding"]["localized"], localized)
        self.assertEqual(sum(v["n"] for v in res["by_rewording"].values()), len(rows))
        self.assertEqual(res["done_reworded"], len(rows))

    def test_reworded_rows_refuse_a_task_requirement(self):
        recs, _ = self.reworded_records()
        analyze.CATALOG.update(self.lib)
        i = next(k for k, r in recs.items() if r.get("grounding"))
        recs[i]["task_requirement"] = {"motion": None, "part_words": ["door"]}
        with self.assertRaises(AssertionError):
            analyze.reworded_rows(self.O, recs, {})
        recs[i]["task_requirement"] = None
        recs[i]["attempts"].insert(0, dict(candidate_id="x", status="task_requirement_unmet"))
        with self.assertRaises(AssertionError):
            analyze.reworded_rows(self.O, recs, {})

    def test_named_part_discordant(self):
        def row(cid, main, s, t, cat="Toilet"):
            return dict(
                cid=cid,
                category=cat,
                gt_signature={main: 1},
                main_part=main,
                done_cat=False,
                done_part=True,
                Sv=s[0],
                Tv=t[0],
                Su=s[0],
                Tu=t[0],
                part_reason=analyze.STOP,
                wtv_used=False,
                wtv_present=False,
                entries={s[0]: dict(category=cat, signature=s[1]), t[0]: dict(category=cat, signature=t[1])},
            )

        rows = [
            row("1", "lid:prismatic", ("a", {"lid:revolute": 1}), ("b", {"lid:prismatic": 1})),
            row("2", "lid:prismatic", ("a", {"lid:revolute": 1}), ("c", {"lid:prismatic": 1, "other:prismatic": 2})),
            row("3", "door:revolute", ("d", {"door:revolute": 1}), ("e", {"door:prismatic": 2}), "Cab"),
            row("4", "door:revolute", ("d", {"door:revolute": 1}), ("d", {"door:revolute": 1}), "Cab"),
        ]
        res = analyze.summarize(rows, [], [], {})
        d = res["named_part_discordant"]["part_named_verified"]["by_main_part"]
        self.assertEqual(d["lid:prismatic"]["selector_without"], 2)
        self.assertEqual(dict(d["lid:prismatic"]["selector_without_categories"]), {"Toilet": 2})
        self.assertEqual(d["door:revolute"]["retrieval_without"], 1)
        self.assertEqual(d["door:revolute"]["without_has_other_joint_type"], 1)
        self.assertEqual(res["part_named_verified"]["has_named_part"]["S_only"], 1)
        self.assertEqual(res["part_named_verified"]["has_named_part"]["T_only"], 2)


class NearDuplicates(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_index_similarity(self):
        ids = ["a", "b", "c", "d"]
        X = np.array([[1, 0, 0], [1, 0.2, 0], [0, 1, 0], [1, 0.6, 0]], np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        (self.tmp / "candidate_ids.json").write_text(json.dumps(ids))
        np.save(self.tmp / "features.npy", X)
        near_duplicates.configure(index_dir=self.tmp)
        self.assertEqual(near_duplicates.near_dups("a", 0.9), ["b"])
        self.assertEqual(near_duplicates.near_dups("a", 0.8), ["b", "d"])
        self.assertEqual(near_duplicates.near_dups("zz", 0.9), [])
        self.assertIsNone(near_duplicates.sim("a", "zz"))
        self.assertAlmostEqual(near_duplicates.sim("a", "c"), 0.0, places=6)

    def test_mesh_hashes(self):
        data = self.tmp / "dataset"
        tri = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
        for cid, body in (("10", tri), ("11", tri), ("12", tri.replace(b"v 1", b"v 2")), ("13", tri + b"v 5 5 5\n")):
            (data / cid / "textured_objs").mkdir(parents=True)
            (data / cid / "textured_objs" / "original-1.obj").write_bytes(body)
        (data / "14").mkdir()
        (data / "notes").mkdir()
        table = near_duplicates.mesh_hashes(data)
        self.assertEqual(sorted(table), ["10", "11", "12", "13", "14"])
        self.assertEqual(table["10"]["exact"], table["11"]["exact"])
        self.assertNotEqual(table["10"]["exact"], table["12"]["exact"])
        self.assertEqual((table["12"]["coarse"], table["13"]["coarse"]), ("3:1", "4:1"))
        self.assertEqual(table["14"], dict(exact=None, coarse=None, files=0))
        (self.tmp / "mesh.json").write_text(json.dumps(table))
        near_duplicates.configure(mesh_hash=self.tmp / "mesh.json")
        self.assertEqual(near_duplicates.mesh_dups("10"), ["11", "12"])
        self.assertEqual(near_duplicates.mesh_dups("13"), [])
        self.assertEqual(near_duplicates.mesh_dups("14"), [])
        self.assertEqual(near_duplicates.mesh_dups("99"), [])


class MakeObjects(unittest.TestCase):
    def test_object_list(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        entries = []
        for i in range(24):  # two structures; 101 looks like 100, 103 has the geometry of 102
            entries.append(
                make_entry(
                    tmp / "src",
                    str(100 + i),
                    "Cab",
                    [("door", "revolute")] if i % 2 == 0 else [("drawer", "prismatic")],
                )
            )
        for i in range(21):  # 201 and 202 look alike: their category keeps 19 entries each
            entries.append(
                make_entry(tmp / "src", str(200 + i), "Box", [("lid", "prismatic" if i == 0 else "revolute")])
            )
        for i in range(5):  # one structure only
            entries.append(make_entry(tmp / "src", str(300 + i), "Pot", [("lid", "revolute")]))
        entries += [rigid(str(400 + i), "Bin") for i in range(3)]
        entries.append(
            dict(make_entry(tmp / "src", "500", "Cab", [("door", "revolute")]), missing_mesh_paths=["x.obj"])
        )
        entries.append(make_entry(tmp / "src", "501", "Cab", [("door", "revolute")], textured=False))
        entries.append(make_entry(tmp / "src", "502", "Cab", [("door", "revolute")]))  # not indexed
        (tmp / "catalog.json").write_text(json.dumps(dict(entries=entries)))
        ids = [e["candidate_id"] for e in entries if e["candidate_id"] != "502"]
        rng = np.random.default_rng(0)
        X = rng.normal(size=(len(ids), 64)).astype(np.float32)
        X[ids.index("101")] = X[ids.index("100")]
        X[ids.index("202")] = X[ids.index("201")]
        (tmp / "index").mkdir()
        (tmp / "index" / "candidate_ids.json").write_text(json.dumps(ids))
        np.save(tmp / "index" / "features.npy", X)
        mesh = {e["candidate_id"]: dict(exact=e["candidate_id"], coarse=e["candidate_id"], files=1) for e in entries}
        mesh["103"] = dict(mesh["102"])
        (tmp / "mesh.json").write_text(json.dumps(mesh))
        argv = ["make_objects.py", "--output", str(tmp / "objects.json"), "--index", str(tmp / "index")]
        argv += ["--mesh-hash", str(tmp / "mesh.json"), "--catalog", str(tmp / "catalog.json")]
        with mock.patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
            make_objects.main()
        raw = (tmp / "objects.json").read_bytes()
        self.assertNotIn(b"\r", raw)
        res = json.loads(raw)
        self.assertEqual(
            list(res),
            ["description", "catalog_sha256", "per_category", "min_left", "tau", "keys", "categories"]
            + ["kept_categories", "objects", "skipped", "summary"],
        )
        self.assertEqual(res["description"], make_objects.DESCRIPTION)
        self.assertEqual(res["kept_categories"], ["Box", "Cab"])
        self.assertEqual(res["categories"]["Pot"], dict(eligible=5, signatures=1))
        self.assertNotIn("Bin", res["categories"])
        self.assertEqual(res["categories"]["Cab"], dict(eligible=24, signatures=2))
        by = {o["cid"]: o for o in res["objects"]}
        self.assertEqual({s["cid"] for s in res["skipped"]}, {"201", "202"})
        self.assertEqual(res["skipped"][0]["reason"], "category_left_below_20")
        self.assertEqual(by["100"]["heldout_exclude"], ["100", "101"])
        self.assertEqual(by["102"]["heldout_exclude"], ["102", "103"])
        # the category keeps its indexed entries that are not objects (500, 501)
        self.assertEqual((by["100"]["category_left"], by["104"]["category_left"]), (24, 25))
        self.assertEqual(by["104"]["same_ddl_left"], 13)
        self.assertEqual(by["200"]["main_part"], dict(part_class="lid", motion="prismatic", verb="lift off its lid"))
        self.assertEqual(by["200"]["part_requirement"]["part_words"], ["lid"])
        cab = [o["cid"] for o in res["objects"] if o["category"] == "Cab"]
        key = lambda c: hashlib.sha256((make_objects.ORDER_SALT + c).encode()).hexdigest()
        self.assertEqual(cab, sorted(cab, key=key))
        self.assertEqual(res["summary"]["objects"], 24 + 19)


class Inputs(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.T = {
            "instruction": "Construct an interactive simulation asset for the {category} visible in this image so that "
            "a robot can {phrase}. Preserve its mechanism and natural support conditions.",
            "templates": {
                "door:revolute": dict(
                    original_phrase="open its door",
                    phrases=[
                        "open the panel that shuts its opening",
                        "open the flat panel that closes its opening",
                        "pull out the panel piece",
                    ],
                ),
                "lid:prismatic": dict(
                    original_phrase="lift off its lid",
                    phrases=["lift off the top that closes it", "take off the loose top", "lift away the top"],
                ),
            },
        }
        self.O = []
        for i, key in enumerate(["door:revolute", "lid:prismatic"] * 3):
            c, m = key.split(":")
            self.O.append(
                dict(
                    cid=str(10 + i),
                    category="Cab",
                    main_part=dict(part_class=c, motion=m),
                    heldout_exclude=[str(10 + i)],
                    instruction_part=PART_T.format("Cab", VERB[(c, m)]),
                )
            )

    def test_render_input_lists(self):
        objects = [dict(o, instruction_category=CAT_T.format("Cab")) for o in self.O]
        for shard, part in ((0, objects[0:3]), (1, objects[3:5])):
            (self.tmp / f"shard_{shard}").mkdir()
            rows = [dict(cid=o["cid"], path=f"{o['cid']}.png", sha256="0" * 64) for o in part]
            (self.tmp / f"shard_{shard}" / "photos.json").write_text(json.dumps(rows))
        with redirect_stdout(io.StringIO()):
            s = render_objects.write_inputs(objects, self.tmp)
        self.assertEqual((s["photos"], s["missing"]), (5, [objects[5]["cid"]]))
        part = json.loads((self.tmp / "inputs_part.json").read_text())["inputs"]
        cat = json.loads((self.tmp / "inputs_cat.json").read_text())["inputs"]
        self.assertEqual([x["input_id"] for x in part], ["object_" + o["cid"] for o in objects[:5]])
        self.assertEqual(part[0]["instruction"], objects[0]["instruction_part"])
        self.assertEqual(cat[0]["instruction"], objects[0]["instruction_category"])
        self.assertEqual((part[0]["target_noun"], part[0]["heldout_exclude"]), ("Cab", [objects[0]["cid"]]))

    def test_vocabulary_check(self):
        vocab = {"door", "drawer", "lid", "button"}
        res = mri.check(self.O, self.T, vocab)
        self.assertTrue(res["passed"], res["failures"])
        self.assertEqual((res["reworded_requirement_none"], res["positive_control"]["read"]), (6, 6))
        self.assertIn("panel", res["review_only"])  # shares its first letters with the synonym 'pane'
        self.assertEqual({r["template"] for r in res["rows"]} <= {0, 1, 2}, True)
        bad = json.loads(json.dumps(self.T))
        bad["templates"]["door:revolute"]["phrases"] = [
            "open its doors",
            "swing out the front",
            "lift the lidded piece",
        ]
        res = mri.check(self.O, bad, vocab)
        self.assertFalse(res["passed"])
        why = {r["phrase"]: r for r in res["failures"]}
        for r in why.values():
            self.assertTrue(r["requirement"] is not None or r["word_hits"] or r["stem_hits"])
        if "lift the lidded piece" in why:
            r = why["lift the lidded piece"]
            self.assertEqual((r["requirement"], r["word_hits"], r["stem_hits"]), (None, [], ["lidded"]))
        if "open its doors" in why:
            self.assertEqual(why["open its doors"]["word_hits"], ["doors"])
        unread = [dict(o, instruction_part=CAT_T.format("Cab")) for o in self.O]
        self.assertFalse(mri.check(unread, self.T, vocab)["passed"])

    def test_reworded_inputs(self):
        rows = [
            dict(
                input_id="object_" + o["cid"],
                image=dict(path=f"{o['cid']}.png", sha256="0" * 64),
                target_noun="Cab",
                instruction=o["instruction_part"],
                heldout_exclude=o["heldout_exclude"],
                heldout_tau=0.9,
            )
            for o in self.O
        ]
        out = mri.make_inputs(self.O, self.T, rows, expected=6)
        for o, r, new in zip(self.O, rows, out):
            key = f"{o['main_part']['part_class']}:{o['main_part']['motion']}"
            phrase = self.T["templates"][key]["phrases"][mri.pick(o["cid"])]
            self.assertEqual(new["input_id"], "reworded_" + o["cid"])
            self.assertEqual(
                new["instruction"], r["instruction"].replace(self.T["templates"][key]["original_phrase"], phrase)
            )
            self.assertEqual(
                {k: v for k, v in new.items() if k not in ("input_id", "instruction")},
                {k: v for k, v in r.items() if k not in ("input_id", "instruction")},
            )
        listed = dict(
            self.T,
            rows=[
                dict(cid=o["cid"], template=mri.pick(o["cid"]), instruction=x["instruction"])
                for o, x in zip(self.O, out)
            ],
        )
        self.assertEqual(mri.make_inputs(self.O, listed, rows, expected=6), out)
        listed["rows"][0]["template"] = (listed["rows"][0]["template"] + 1) % 3
        with self.assertRaises(AssertionError):
            mri.make_inputs(self.O, listed, rows, expected=6)
        rows[1] = dict(rows[1], instruction=CAT_T.format("Cab"))
        with self.assertRaises(AssertionError):
            mri.make_inputs(self.O, self.T, rows, expected=6)
        self.assertEqual({mri.pick(str(i)) for i in range(50)}, {0, 1, 2})


class FirstChoice(unittest.TestCase):
    """The backend of select_first_choice.py on the method's search in the selection-study configuration, with a
    synthetic index and selector."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        from PIL import Image

        Image.new("RGB", (40, 30)).save(self.tmp / "photo.png")
        sets = [[("drawer", "prismatic")], [("door", "revolute")], [("lid", "revolute")]]
        self.pool = [make_entry(self.tmp / "src", str(i), "Cab", sets[i % 3]) for i in range(12)]

    def backend(self, variant):
        pool = self.pool
        calls = []

        class Index:
            ids = [e["candidate_id"] for e in pool]

            def retrieve(self, image, category, limit, allowed_ids=None):
                return [
                    dict(e, retrieval_score=1 - i / 100)
                    for i, e in enumerate(pool)
                    if allowed_ids is None or e["candidate_id"] in allowed_ids
                ][:limit]

        class Vision:
            serial = 0

            def ground(self, case):
                return dict(localized=True, category_for_retrieval="Cab", bbox_normalized=[0, 0, 1, 1])

            def rank(self, case, grounding, candidates, project, **kw):
                calls.append((kw, [c.get("movable_parts") for c in candidates]))
                # the first candidate of every batch is rejected
                return [
                    dict(
                        candidate_id=c["candidate_id"],
                        category_compatible=j > 0,
                        mechanism_compatible=True,
                        subtype_match="match",
                        confidence=0.9,
                        geometry_similarity=0.9,
                    )
                    for j, c in enumerate(candidates)
                ]

        b = object.__new__(sfc.FirstChoiceBackend)
        b.project, b.variant, b.selection_checks, b.task_metadata = self.tmp, variant, True, {}
        b.retrieval_details = None
        b.mechanism_vocab = vocabulary(self.pool)
        b.index, b.vision = Index(), Vision()
        return b, calls

    def case(self, instruction):
        return dict(
            input_id="object_7",
            image=dict(path=str(self.tmp / "photo.png"), sha256="0" * 64),
            target_noun="Cab",
            instruction=instruction,
            heldout_exclude=["0", "4", "99"],
        )

    def test_stops_at_the_first_construction(self):
        b, calls = self.backend("full")
        policy = ConstructionPolicy(variant="full", selection_checks=True)
        r = BudgetedConstruction(b, policy).run(self.case(PART_T.format("Cab", "open its door")))
        pool = [c["candidate_id"] for c in r["ordered_candidate_pool"]]
        self.assertEqual(pool, [str(i) for i in range(12) if i not in (0, 4)])
        self.assertEqual(r["failure_reason"], sfc.STOP)
        # batches 1 2 3 5 6 | 7 8 9 10 11; the selector rejects 1 and 7; doors: 1, 7, 10
        unmet = "task_requirement_unmet"
        statuses = ["semantic_rejection"] + [unmet] * 4 + ["semantic_rejection"] + [unmet] * 2 + [None]
        self.assertEqual([a.get("status") for a in r["attempts"]], statuses)
        self.assertEqual((b.first_build, r["attempts"][-1]["candidate_id"]), ("10", "10"))
        self.assertEqual(r["task_requirement"]["part_words"], ["door"])
        d = r["retrieval_details"]
        self.assertEqual(
            (d["heldout_excluded"], d["excluded_present"], d["allowed_entries"]), (["0", "4", "99"], ["0", "4"], 10)
        )
        self.assertEqual(calls[0][0], dict(task_conditioned=True, movable_parts=True))
        self.assertEqual(calls[0][1][0], [["door", "revolute", True]])
        self.assertEqual(r["policy"]["selection_checks"], True)

    def test_without_task_verification(self):
        b, _ = self.backend("without_task_verification")
        policy = ConstructionPolicy(variant="without_task_verification", selection_checks=True)
        r = BudgetedConstruction(b, policy).run(self.case(PART_T.format("Cab", "open its door")))
        self.assertEqual((r["failure_reason"], b.first_build, r["task_requirement"]), (sfc.STOP, "2", None))

    def test_category_only_instruction_has_no_requirement(self):
        b, _ = self.backend("full")
        r = BudgetedConstruction(b, ConstructionPolicy(selection_checks=True)).run(self.case(CAT_T.format("Cab")))
        self.assertEqual((b.first_build, r["task_requirement"]), ("2", None))

    def test_no_construction_steps(self):
        b, _ = self.backend("full")
        for f in (b.screen, b.repair, b.validate_final):
            with self.assertRaises(RuntimeError):
                f({}, {})

    def test_select_cases(self):
        cases = [dict(input_id=f"object_{i}") for i in range(5)]
        self.assertEqual(len(sfc.select_cases(cases)), 5)
        self.assertEqual(
            [c["input_id"] for c in sfc.select_cases(cases, "object_1,object_3")], ["object_1", "object_3"]
        )
        rec = self.tmp / "per_input.jsonl"
        rec.write_bytes(
            "".join(
                json.dumps(dict(input_id=f"object_{i}", failure_reason="x" if i % 2 else "y")) + "\n" for i in range(5)
            ).encode()
        )
        self.assertEqual([c["input_id"] for c in sfc.select_cases(cases, "", "x", rec)], ["object_1", "object_3"])


if __name__ == "__main__":
    unittest.main()
