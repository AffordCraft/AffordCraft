"""CPU contract tests of task verification, abstention and the per-input time budget (configuration with selection
checks), and of the module-study configuration without them. Not simulation results."""

import json, sys, tempfile, unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from affordcraft.contracts import ConstructionPolicy, VARIANTS, RETRIEVAL_ORDER_VARIANTS, task_verification
from affordcraft import paths
from affordcraft.mechanism import words, vocabulary, requirement, satisfies, summary
from affordcraft.search import BudgetedConstruction

URDF = """<robot name="r">
 <link name="base"/><link name="link_0"/><link name="link_1"/><link name="link_2"/>
 <joint name="joint_0" type="revolute"><parent link="link_1"/><child link="link_0"/><axis xyz="0 1 0"/>
  <limit lower="0" upper="{door}" effort="0" velocity="0"/></joint>
 <joint name="joint_1" type="fixed"><parent link="base"/><child link="link_1"/></joint>
 <joint name="joint_2" type="prismatic"><parent link="link_1"/><child link="link_2"/><axis xyz="0 0 1"/>
  <limit lower="0" upper="{drawer}" effort="0" velocity="0"/></joint>
</robot>"""
CABINET = [
    {"joint_semantic": "hinge", "link": "link_0", "part": "rotation_door"},
    {"joint_semantic": "heavy", "link": "link_1", "part": "furniture_body"},
    {"joint_semantic": "slider", "link": "link_2", "part": "drawer"},
]


DRAWER_ONLY_URDF = """<robot name="r">
 <link name="base"/><link name="link_1"/><link name="link_2"/>
 <joint name="joint_1" type="fixed"><parent link="base"/><child link="link_1"/></joint>
 <joint name="joint_2" type="prismatic"><parent link="link_1"/><child link="link_2"/><axis xyz="0 0 1"/>
  <limit lower="0" upper="{drawer}" effort="0" velocity="0"/></joint>
</robot>"""


def entry(tmp, cid, parts=CABINET, door=1.57, drawer=0.4, urdf=URDF):
    d = Path(tmp) / cid
    d.mkdir()
    (d / "mobility.urdf").write_text(urdf.format(door=door, drawer=drawer))
    (d / "bounding_box.json").write_text(json.dumps({"min": [-0.5, -0.5, -0.5], "max": [0.5, 0.5, 0.5]}))
    return {
        "candidate_id": cid,
        "category": "StorageFurniture",
        "urdf": {"path": str(d / "mobility.urdf")},
        "source_dir": str(d),
        "semantic_parts": parts,
    }


def static(cid):
    return {"candidate_id": cid, "category": "StorageFurniture", "motion_types": ["dynamic_rigid"]}


class Mechanism(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.policy = ConstructionPolicy()

    def tearDown(self):
        self.tmp.cleanup()

    def test_words_and_vocabulary(self):
        self.assertEqual(words("Left Doors"), ["door"])
        self.assertEqual(words("the top cover"), ["top", "lid"])
        self.assertEqual(words("caster"), ["wheel"])
        vocab = vocabulary([entry(self.tmp.name, "a")])
        self.assertTrue({"door", "drawer"} <= vocab)
        self.assertNotIn("furniture", vocab)  # heavy (fixed) links are not moving labels

    def test_requirement(self):
        vocab = frozenset({"door", "drawer", "lid", "wheel", "window", "button"})
        ask = lambda clause: requirement(
            f"Construct an asset for the X visible in this image so that a robot can {clause}. Preserve its mechanism.",
            vocab,
        )
        parsed = lambda clause: (ask(clause)["motion"], ask(clause)["part_words"])
        self.assertEqual(parsed("open its door"), (None, ["door"]))  # the verb fits either joint type
        self.assertEqual(parsed("open its hinged lid"), ("revolute", ["lid"]))
        self.assertEqual(parsed("unscrew its cap"), ("revolute", ["lid"]))
        self.assertEqual(parsed("slide open its window sash"), ("prismatic", ["window"]))
        self.assertEqual(parsed("roll it on its wheels"), ("revolute", ["wheel"]))
        self.assertEqual(parsed("press its button"), (None, ["button"]))
        r = ask("tilt it on its stand")
        self.assertEqual((r["motion"], r["part_words"], r["unverifiable_part_words"]), ("revolute", [], ["stand"]))
        self.assertIsNone(ask("inspect its spoiler"))  # nothing the library can verify
        self.assertIsNone(
            requirement("Construct an asset for the X visible in this image. Preserve its mechanism.", vocab)
        )
        self.assertIsNone(requirement(None, vocab))

    def test_satisfies(self):
        e = entry(self.tmp.name, "a")
        ok = lambda part, motion: satisfies(e, {"motion": motion, "part_words": part}, self.policy)[0]
        self.assertTrue(ok(["door"], "revolute"))
        self.assertTrue(ok(["drawer"], "prismatic"))
        self.assertTrue(ok(["drawer"], None))
        self.assertFalse(ok(["door"], "prismatic"))
        self.assertFalse(ok(["lid"], None))
        self.assertFalse(satisfies(static("s"), {"motion": "revolute", "part_words": []}, self.policy)[0])

    def test_usable_range_floors(self):
        e = entry(self.tmp.name, "b", door=0.05, drawer=0.0005)  # 2.9 degrees; 0.05% of the 1 m extent
        self.assertFalse(satisfies(e, {"motion": "revolute", "part_words": ["door"]}, self.policy)[0])
        self.assertFalse(satisfies(e, {"motion": "prismatic", "part_words": ["drawer"]}, self.policy)[0])
        self.assertEqual(
            summary(e, self.policy), [["rotation_door", "revolute", False], ["drawer", "prismatic", False]]
        )
        short = entry(self.tmp.name, "c", door=0.1, drawer=0.004)  # 5.7 degrees; 0.4% of the extent, button-like travel
        self.assertTrue(satisfies(short, {"motion": "revolute", "part_words": ["door"]}, self.policy)[0])
        self.assertTrue(satisfies(short, {"motion": "prismatic", "part_words": ["drawer"]}, self.policy)[0])

    def test_relative_urdf_path_resolves_against_the_project_root(self):
        e = entry(self.tmp.name, "r")
        e["urdf"] = {"path": "r/mobility.urdf"}
        with mock.patch.object(paths, "PROJECT_ROOT", Path(self.tmp.name)):
            self.assertTrue(satisfies(e, {"motion": "revolute", "part_words": ["door"]}, self.policy)[0])


class Backend:
    def __init__(self, pool, grounding):
        self.pool, self.grounding, self.rank_calls, self.built, self.ranked_input = pool, grounding, 0, [], None
        self.mechanism_vocab = vocabulary([entry_vocab])
        self.retrieval_details = None

    def ground(self, c):
        return {
            "localized": True,
            "category_for_retrieval": "StorageFurniture",
            "bbox_normalized": [0, 0, 1, 1],
            **self.grounding,
        }

    def retrieve(self, c, g, limit):
        return [dict(x) for x in self.pool][:limit]

    def rank(self, c, g, b):
        self.rank_calls += 1
        self.ranked_input = b
        return [
            dict(
                candidate_id=x["candidate_id"],
                confidence=0.9,
                geometry_similarity=0.9,
                category_compatible=True,
                mechanism_compatible=True,
                subtype_match="match",
            )
            for x in b
        ]

    def build(self, c, g, a):
        self.built.append(a["candidate_id"])
        return {"candidate_id": a["candidate_id"], "exported": True}

    def screen(self, a, g):
        return {"physical_pass": True}

    def repair(self, a, g, c):
        return None

    def validate_final(self, a, g):
        return {"physical_pass": True}


entry_vocab = {"semantic_parts": CABINET}
TASK_DOOR = "Build the cabinet in this image so that a robot can open its door. Keep its mechanism."
CATEGORY_ONLY = "Build the cabinet in this image. Keep its mechanism."
NOISY = {
    "operated_part": "handle",
    "motion_family": "prismatic",
}  # free-form grounding reply; never sets the requirement


class Search(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        drawer_only = [
            {"joint_semantic": "heavy", "link": "link_1", "part": "furniture_body"},
            {"joint_semantic": "slider", "link": "link_2", "part": "drawer"},
        ]
        self.pool = [
            static("0"),
            entry(self.tmp.name, "1"),
            entry(self.tmp.name, "2", parts=drawer_only, urdf=DRAWER_ONLY_URDF),
        ]

    def tearDown(self):
        self.tmp.cleanup()

    def run_variant(self, v, pool=None, instruction=TASK_DOOR, **kw):
        kw.setdefault("selection_checks", True)
        b = Backend(pool or self.pool, NOISY)
        r = BudgetedConstruction(b, ConstructionPolicy(variant=v, **kw)).run(
            {"input_id": "x", "instruction": instruction, "image": {"path": "p", "sha256": "s"}}
        )
        return b, r

    def test_full_skips_entries_without_the_required_mechanism(self):
        b, r = self.run_variant("full")
        self.assertEqual(r["selected_asset"]["candidate_id"], "1")
        self.assertEqual(r["attempts"][0]["status"], "task_requirement_unmet")
        self.assertEqual(r["task_requirement"]["part_words"], ["door"])
        self.assertEqual(b.built, ["1"])
        self.assertEqual(
            [x["movable_parts"] for x in b.ranked_input],
            [[], [["rotation_door", "revolute", True], ["drawer", "prismatic", True]], [["drawer", "prismatic", True]]],
        )

    def test_retrieval_order_baseline_unchanged(self):
        b, r = self.run_variant("without_multimodal_selection")
        self.assertEqual((r["selected_asset"]["candidate_id"], b.rank_calls, r["task_requirement"]), ("0", 0, None))

    def test_isolating_conditions(self):
        b, r = self.run_variant("retrieval_order_verified")
        self.assertEqual((r["selected_asset"]["candidate_id"], b.rank_calls), ("1", 0))
        b, r = self.run_variant("without_task_verification")
        self.assertEqual((r["selected_asset"]["candidate_id"], b.rank_calls), ("0", 1))

    def test_declines_when_no_pooled_entry_has_the_mechanism(self):
        b, r = self.run_variant("full", pool=[static("0"), self.pool[2]])
        self.assertEqual(r["failure_reason"], "required_mechanism_not_in_candidate_pool")
        self.assertEqual((b.built, b.rank_calls, r["physical_pass"]), ([], 0, False))

    def test_category_only_instruction_keeps_the_old_behaviour(self):
        b, r = self.run_variant("full", instruction=CATEGORY_ONLY)
        self.assertEqual((r["selected_asset"]["candidate_id"], r["task_requirement"]), ("0", None))

    def test_time_budget(self):
        b, r = self.run_variant("full", time_budget_seconds=0)
        self.assertEqual((r["failure_reason"], b.built), ("time_budget_exhausted", []))

    def test_module_study_configuration_has_no_selection_checks(self):
        # Without selection checks a task clause sets no requirement, the selector gets no movable parts, no time
        # budget applies and the record keeps the fields of the module study.
        b, r = self.run_variant("full", selection_checks=False, time_budget_seconds=0)
        self.assertEqual((r["selected_asset"]["candidate_id"], b.built), ("0", ["0"]))
        self.assertNotIn("task_requirement", r)
        self.assertNotIn("retrieval_details", r)
        self.assertTrue(all("movable_parts" not in x for x in b.ranked_input))
        self.assertNotIn("mechanism_check", r["attempts"][0])
        self.assertFalse(r["policy"]["selection_checks"])


class Contracts(unittest.TestCase):
    def test_variants(self):
        for v in ("retrieval_order_verified", "without_task_verification"):
            self.assertIn(v, VARIANTS)
            ConstructionPolicy(variant=v, selection_checks=True)
            with self.assertRaises(ValueError):
                ConstructionPolicy(variant=v)
        self.assertIn("retrieval_order_verified", RETRIEVAL_ORDER_VARIANTS)
        expect = {
            "full": True,
            "without_multimodal_selection": False,
            "retrieval_order_verified": True,
            "without_task_verification": False,
            "category_blind_retrieval_order": False,
            "category_blind_instructed_selector": True,
            "mechanism_removed": True,
            "mechanism_removed_retrieval_order": False,
            "label_noise_30": True,
            "label_noise_30_retrieval_order": False,
            "without_task_condition": False,
            "category_retrieval_uninformed_selector": False,
        }
        for v, want in expect.items():
            self.assertEqual(task_verification(v), want, v)
        self.assertEqual(ConstructionPolicy().time_budget_seconds, 1800)
        self.assertFalse(ConstructionPolicy().selection_checks)
        self.assertFalse(ConstructionPolicy().cache_timed_out_levels)


if __name__ == "__main__":
    unittest.main()
