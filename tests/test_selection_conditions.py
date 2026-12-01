"""CPU contract tests of the selection-study conditions (configuration with selection checks). Not simulation
results."""

import sys, unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from affordcraft.contracts import (
    ConstructionPolicy,
    VARIANTS,
    SELECTION_STUDY_VARIANTS,
    RETRIEVAL_ORDER_VARIANTS,
    CATEGORY_BLIND_VARIANTS,
    UNINFORMED_SELECTOR_VARIANTS,
    label_noise_level,
    mechanism_removed,
)
from affordcraft.catalog import CatalogIndex
from affordcraft.search import BudgetedConstruction


class FakeEncoder:
    def encode(self, image):
        return image


def fake_index(n_per_cat=40, cats=("Door", "Window", "Table", "Chair", "StorageFurniture"), dim=8, seed=0):
    rng = np.random.default_rng(seed)
    centres = {c: rng.normal(size=dim) for c in cats}
    ids, feats, entries = [], [], {}
    for c in cats:
        for j in range(n_per_cat):
            k = f"{c}_{j:03}"
            v = centres[c] + 0.3 * rng.normal(size=dim)
            v /= np.linalg.norm(v)
            ids.append(k)
            feats.append(v)
            entries[k] = {
                "candidate_id": k,
                "category": c,
                "motion_types": (
                    ["revolute"] if (c in ("Door", "StorageFurniture") and j % 2 == 0) else ["dynamic_rigid"]
                ),
            }
    idx = object.__new__(CatalogIndex)
    idx.ids = ids
    idx.features = np.asarray(feats, dtype=np.float32)
    idx.entries = entries
    idx.encoder = FakeEncoder()
    return idx, centres


class Registry(unittest.TestCase):
    def test_new_variants_registered_and_construct(self):
        for v in SELECTION_STUDY_VARIANTS:
            self.assertIn(v, VARIANTS)
            ConstructionPolicy(variant=v, selection_checks=True)
            with self.assertRaises(ValueError):
                ConstructionPolicy(variant=v)

    def test_old_variants_unchanged(self):
        self.assertEqual(VARIANTS[:10][0], "full")
        self.assertIn("without_multimodal_selection", RETRIEVAL_ORDER_VARIANTS)
        self.assertEqual(set(CATEGORY_BLIND_VARIANTS) & {"full", "without_multimodal_selection"}, set())
        self.assertEqual(set(UNINFORMED_SELECTOR_VARIANTS) & {"full", "without_multimodal_selection"}, set())
        self.assertIn("without_task_condition", CATEGORY_BLIND_VARIANTS)
        self.assertIn("without_task_condition", UNINFORMED_SELECTOR_VARIANTS)

    def test_helpers(self):
        self.assertEqual(label_noise_level("label_noise_20_retrieval_order"), 0.2)
        self.assertEqual(label_noise_level("full"), 0.0)
        self.assertTrue(mechanism_removed("mechanism_removed_retrieval_order"))
        self.assertFalse(mechanism_removed("full"))


class Catalog(unittest.TestCase):
    def test_no_noise_is_identity(self):
        idx, centres = fake_index()
        q = centres["Door"] / np.linalg.norm(centres["Door"])
        out = idx.retrieve(q, "Door", 20)
        self.assertEqual(len(out), 20)
        self.assertTrue(all("category_original" not in e for e in out))
        self.assertTrue(all(e["category"] == "Door" for e in out[:12]))

    def test_label_noise_nested_deterministic_and_confusable(self):
        idx, _ = fake_index()
        sets = []
        for level in (0.1, 0.2, 0.3):
            info = idx.apply_label_noise(level)
            sets.append(dict(idx.label_override))
            self.assertEqual(info["relabelled"], len(idx.label_override))
        self.assertTrue(set(sets[0]) <= set(sets[1]) <= set(sets[2]))
        for k, new in sets[2].items():
            self.assertNotEqual(new, idx.entries[k]["category"])
        idx2, _ = fake_index()
        idx2.apply_label_noise(0.3)
        self.assertEqual(idx2.label_override, sets[2])
        self.assertTrue(0.15 < len(sets[2]) / len(idx.ids) < 0.45)

    def test_noisy_labels_drive_preference_and_keep_original(self):
        idx, centres = fake_index()
        idx.apply_label_noise(0.3)
        q = centres["Door"] / np.linalg.norm(centres["Door"])
        out = idx.retrieve(q, "Door", 20)
        for e in out[:12]:
            self.assertEqual(e["category"], "Door")
        relabelled = [e for e in out if "category_original" in e]
        self.assertTrue(relabelled)
        for e in relabelled:
            self.assertEqual(e["category"], idx.label_override[e["candidate_id"]])
            self.assertEqual(e["category_original"], idx.entries[e["candidate_id"]]["category"])

    def test_mechanism_removal(self):
        idx, centres = fake_index()
        keep, removed = idx.ids_without_category_mechanism("door")
        self.assertEqual(removed, 20)
        q = centres["Door"] / np.linalg.norm(centres["Door"])
        out = idx.retrieve(q, "Door", 20, allowed_ids=keep)
        self.assertFalse(any(e["category"] == "Door" and "revolute" in e["motion_types"] for e in out))
        self.assertTrue(any(e["category"] == "Door" for e in out))


class Backend:
    def __init__(self):
        self.rank_calls = 0
        self.built = []
        self.retrieval_details = {"variant": "x"}

    def ground(self, c):
        return {"localized": True, "category_for_retrieval": "Door", "bbox_normalized": [0, 0, 1, 1]}

    def retrieve(self, c, g, limit):
        return [
            {"candidate_id": str(i), "category": "Door", **({"category_original": "Window"} if i == 1 else {})}
            for i in range(limit)
        ]

    def rank(self, c, g, b):
        self.rank_calls += 1
        return [
            dict(
                candidate_id=x["candidate_id"],
                confidence=0.9,
                geometry_similarity=0.9,
                category_compatible=x["candidate_id"] != "0",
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


class Search(unittest.TestCase):
    def run_variant(self, v):
        b = Backend()
        r = BudgetedConstruction(b, ConstructionPolicy(variant=v, selection_checks=True)).run(
            {"input_id": "x", "instruction": "i", "image": {"path": "p", "sha256": "s"}}
        )
        return b, r

    def test_retrieval_order_variants_skip_selector(self):
        for v in RETRIEVAL_ORDER_VARIANTS:
            b, r = self.run_variant(v)
            self.assertEqual(b.rank_calls, 0, v)
            self.assertEqual(r["selected_asset"]["candidate_id"], "0", v)

    def test_selector_variants_call_selector(self):
        for v in ("full", "category_blind_instructed_selector", "label_noise_20", "mechanism_removed"):
            b, r = self.run_variant(v)
            self.assertEqual(b.rank_calls, 1, v)
            self.assertEqual(r["selected_asset"]["candidate_id"], "1", v)

    def test_pool_records_original_label_and_details(self):
        b, r = self.run_variant("label_noise_20")
        pool = {p["candidate_id"]: p for p in r["ordered_candidate_pool"]}
        self.assertEqual(pool["1"]["category_original"], "Window")
        self.assertNotIn("category_original", pool["0"])
        self.assertEqual(r["retrieval_details"], {"variant": "x"})


class FurtherConditions(unittest.TestCase):
    """The two remaining cells of the mechanism-removed setting, the image-only selector and the second shuffle."""

    NEW = (
        "mechanism_removed_retrieval_order_verified",
        "mechanism_removed_without_task_verification",
        "category_blind_image_only_selector",
        "label_noise_30_seed2",
        "label_noise_30_seed2_retrieval_order",
    )

    def test_registry(self):
        from affordcraft import contracts
        from affordcraft.contracts import task_verification, label_noise_seed

        for v in self.NEW:
            self.assertIn(v, VARIANTS)
            ConstructionPolicy(variant=v, selection_checks=True)
        want = {
            "mechanism_removed_retrieval_order_verified": True,
            "mechanism_removed_without_task_verification": False,
            "category_blind_image_only_selector": True,
            "label_noise_30_seed2": True,
            "label_noise_30_seed2_retrieval_order": False,
        }
        for v, t in want.items():
            self.assertEqual(task_verification(v), t, v)
        self.assertIn("mechanism_removed_retrieval_order_verified", contracts.RETRIEVAL_ORDER_VARIANTS)
        self.assertNotIn("mechanism_removed_without_task_verification", contracts.RETRIEVAL_ORDER_VARIANTS)
        self.assertIn("label_noise_30_seed2_retrieval_order", contracts.RETRIEVAL_ORDER_VARIANTS)
        self.assertIn("category_blind_image_only_selector", contracts.CATEGORY_BLIND_VARIANTS)
        self.assertNotIn("category_blind_image_only_selector", contracts.UNINFORMED_SELECTOR_VARIANTS)
        self.assertTrue(mechanism_removed("mechanism_removed_retrieval_order_verified"))
        self.assertTrue(mechanism_removed("mechanism_removed_without_task_verification"))
        self.assertEqual(label_noise_level("label_noise_30_seed2"), 0.3)
        self.assertEqual(label_noise_level("label_noise_30_seed2_retrieval_order"), 0.3)
        self.assertEqual(label_noise_seed("label_noise_30_seed2"), 20261108)
        self.assertEqual(label_noise_seed("label_noise_30"), 20260916)

    def test_search_paths(self):
        import tempfile

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from test_task_verification import Backend as TaskBackend, NOISY, TASK_DOOR, CATEGORY_ONLY, entry, static
        from test_task_verification import DRAWER_ONLY_URDF

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        drawer_only = [
            {"joint_semantic": "heavy", "link": "link_1", "part": "furniture_body"},
            {"joint_semantic": "slider", "link": "link_2", "part": "drawer"},
        ]
        pool = [static("0"), entry(tmp.name, "1"), entry(tmp.name, "2", parts=drawer_only, urdf=DRAWER_ONLY_URDF)]

        def run(v, instruction=TASK_DOOR, p=pool):
            b = TaskBackend(p, NOISY)
            r = BudgetedConstruction(b, ConstructionPolicy(variant=v, selection_checks=True)).run(
                {"input_id": "x", "instruction": instruction, "image": {"path": "p", "sha256": "s"}}
            )
            return b, r

        b, r = run("mechanism_removed_retrieval_order_verified")  # verification, no selector call
        self.assertEqual(
            (r["selected_asset"]["candidate_id"], b.rank_calls, r["task_requirement"]["part_words"]), ("1", 0, ["door"])
        )
        b, r = run("mechanism_removed_retrieval_order_verified", p=[static("0"), pool[2]])
        self.assertEqual((r["failure_reason"], b.rank_calls), ("required_mechanism_not_in_candidate_pool", 0))
        b, r = run("mechanism_removed_without_task_verification")  # selector, no verification
        self.assertEqual((r["selected_asset"]["candidate_id"], b.rank_calls, r["task_requirement"]), ("0", 1, None))
        b, r = run("category_blind_image_only_selector", instruction=CATEGORY_ONLY)
        self.assertEqual((r["selected_asset"]["candidate_id"], b.rank_calls, r["task_requirement"]), ("0", 1, None))
        b, r = run("label_noise_30_seed2_retrieval_order")
        self.assertEqual((r["selected_asset"]["candidate_id"], b.rank_calls), ("0", 0))

    def test_second_shuffle_seed(self):
        rng = np.random.default_rng(0)
        ids = [str(i) for i in range(400)]
        entries = {k: {"category": ("A", "B", "C", "D")[int(k) % 4]} for k in ids}
        feats = rng.normal(size=(400, 8)).astype(np.float32)

        def draw(level, **kw):
            idx = CatalogIndex.__new__(CatalogIndex)
            idx.ids, idx.entries, idx.features = ids, entries, feats
            idx.apply_label_noise(level, **kw)
            return idx.label_override

        self.assertEqual(draw(0.3), draw(0.3, seed=20260916))
        a, b = draw(0.3, seed=20260916), draw(0.3, seed=20261108)
        self.assertNotEqual(set(a), set(b))
        self.assertTrue(0.2 < len(b) / 400 < 0.4)

    def test_backend_rank_call(self):
        import types
        from affordcraft import backend

        calls = []
        stub = types.SimpleNamespace(
            project=Path("."), selection_checks=True, vision=types.SimpleNamespace(rank=lambda *a, **k: calls.append(k))
        )
        for v in ("full", "category_blind_instructed_selector", "category_retrieval_uninformed_selector"):
            stub.variant = v
            backend.RuntimeBackend.rank(stub, {}, {}, [])
            self.assertNotIn("candidate_text", calls[-1], v)
        stub.variant = "category_blind_image_only_selector"
        backend.RuntimeBackend.rank(stub, {}, {}, [])
        self.assertEqual(calls[-1], {"task_conditioned": True, "movable_parts": True, "candidate_text": False})


class SelectorPrompt(unittest.TestCase):
    """The selector's prompt and candidate metadata with and without selection checks."""

    SENTENCE = (
        "movable_parts lists each candidate's movable links as [part label, motion, usable range]. When the instruction "
        "names a part to operate, mechanism_compatible is true only if a usable movable part of that name exists."
    )

    def prompt(self, **kw):
        import tempfile
        from unittest import mock
        from PIL import Image
        from affordcraft import vision

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = Path(tmp.name)
        Image.new("RGB", (32, 32)).save(p / "in.png")
        Image.new("RGB", (32, 32)).save(p / "c.png")
        cands = [
            {
                "candidate_id": "7",
                "category": "StorageFurniture",
                "motion_types": ["revolute"],
                "semantic_parts": [{"part": "door"}],
                "joint_types": ["revolute"],
                "movable_parts": [["door", "revolute", True]],
                "preview": {"path": str(p / "c.png")},
            }
        ]
        seen = {}
        obj = vision.LocalVisualBackend.__new__(vision.LocalVisualBackend)
        obj.infer = lambda images, prompt, n: (
            seen.setdefault("prompt", prompt),
            ({"ranked_candidates": [{"candidate_id": "7"}]}, {}),
        )[1]
        case = {"image": {"path": str(p / "in.png")}, "instruction": "Build it so that a robot can open its door."}
        with mock.patch.object(vision, "resolve", lambda path, project: Path(path)):
            obj.rank(
                case,
                {"bbox_normalized": [0, 0, 1, 1], "operated_part": "door", "motion_family": "revolute"},
                cands,
                p,
                **kw,
            )
        return seen["prompt"]

    def test_module_study_prompt(self):
        text = self.prompt()
        self.assertNotIn("movable_parts", text)
        self.assertIn("Catalog category labels may be noisy", text)
        self.assertIn('"category": "StorageFurniture"', text)

    def test_selection_checks_prompt(self):
        text = self.prompt(movable_parts=True)
        self.assertIn("\n" + self.SENTENCE + "\nCandidates: ", text)
        self.assertIn('"movable_parts": [["door", "revolute", true]]', text)
        uninformed = self.prompt(movable_parts=True, task_conditioned=False)
        self.assertNotIn(self.SENTENCE, uninformed)
        self.assertIn('"movable_parts": [["door", "revolute", true]]', uninformed)

    def test_image_only_prompt(self):
        text = self.prompt(movable_parts=True, candidate_text=False)
        self.assertIn("Candidate catalog text is withheld", text)
        for leaked in ("StorageFurniture", "movable_parts", "semantic_parts", "Catalog category labels"):
            self.assertNotIn(leaked, text)
        self.assertIn("Instruction: Build it so that a robot can open its door.", text)
        self.assertTrue(text.endswith('Candidates: [{"candidate_id": "7"}]'))


if __name__ == "__main__":
    unittest.main()
