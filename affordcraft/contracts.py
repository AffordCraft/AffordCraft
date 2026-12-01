from dataclasses import dataclass, asdict, field
from typing import Any, Literal
import hashlib, json, math


@dataclass(frozen=True)
class EvaluationPolicy:
    steps: int = 360
    dt: float = 1 / 120
    tail_steps: int = 60
    penetration_m: float = 0.001
    support_separation_m: float = 0.0001
    settling_translation_m: float = 0.05
    settling_rotation_deg: float = 5.0
    floor_tolerance_m: float = 0.012

    def __post_init__(self):
        if (self.steps, self.tail_steps) != (360, 60) or abs(self.dt - 1 / 120) > 1e-12:
            raise ValueError("Final evaluation timing is fixed, not optimized against outcomes")

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class SupportContract:
    role: Literal["free", "mounted"] = "free"
    root_motion_required: bool = False
    evidence: tuple[dict[str, Any], ...] = ()
    reason: str = "no_verified_mount_evidence"

    @classmethod
    def from_task_metadata(cls, metadata: dict[str, Any]):
        d = metadata.get("affordcraft_support", {})
        mobile = d.get("root_motion_required") is True
        evidence = tuple(d.get("evidence", []))
        # A model guess, category name or a kinematic flag cannot authorize a mount.
        approved = tuple(
            e
            for e in evidence
            if e.get("kind") in ("source_installation_metadata", "explicit_task_installation")
            and e.get("assertion") == "fixed_installation_required"
            and e.get("verified") is True
            and isinstance(e.get("artifact"), dict)
            and len(e["artifact"].get("sha256", "")) == 64
        )
        if mobile:
            return cls("free", True, evidence, "whole_object_motion_required")
        if d.get("role") == "mounted" and approved:
            return cls("mounted", False, approved, "verified_installation")
        return cls("free", False, evidence, "no_verified_mount_evidence")

    def task_metadata(self):
        return {"affordcraft_support": asdict(self)}


VARIANTS = (
    "full",
    "encoder_replacement",
    "without_task_condition",
    "without_multimodal_selection",
    "without_scale_adaptation",
    "without_articulation_adaptation",
    "without_physics_reselection",
    "without_repair",
    # the two later additions that answer the Window/Door/StorageFurniture failures
    "without_installation_evidence",
    "without_decomposition_cascade",
)

# Conditions of the selection study. They run only with selection checks (ConstructionPolicy.selection_checks);
# the ten conditions of the module study above are unchanged.
SELECTION_STUDY_VARIANTS = (
    # retrieval x selection factorial (with full, without_multimodal_selection and without_task_condition)
    "category_retrieval_uninformed_selector",
    "category_blind_instructed_selector",
    "category_blind_retrieval_order",
    # catalog labels of a nested fraction of entries replaced by a visually confusable category
    "label_noise_10",
    "label_noise_20",
    "label_noise_30",
    "label_noise_10_retrieval_order",
    "label_noise_20_retrieval_order",
    "label_noise_30_retrieval_order",
    # every moving entry of the requested category removed from the library
    "mechanism_removed",
    "mechanism_removed_retrieval_order",
)
VARIANTS = VARIANTS + SELECTION_STUDY_VARIANTS
# Conditions that build candidates in retrieval order (no selector call, every candidate eligible).
RETRIEVAL_ORDER_VARIANTS = (
    "without_multimodal_selection",
    "category_blind_retrieval_order",
    "label_noise_10_retrieval_order",
    "label_noise_20_retrieval_order",
    "label_noise_30_retrieval_order",
    "mechanism_removed_retrieval_order",
)
# Conditions whose retrieval ignores the requested category (purely visual order over the library).
CATEGORY_BLIND_VARIANTS = (
    "without_task_condition",
    "category_blind_instructed_selector",
    "category_blind_retrieval_order",
)
# Conditions whose selector receives no instruction and no grounded part/motion.
UNINFORMED_SELECTOR_VARIANTS = ("without_task_condition", "category_retrieval_uninformed_selector")


def label_noise_level(variant):
    """Fraction of catalog entries relabelled by a label_noise_* condition, else 0."""
    return int(variant.split("_")[2]) / 100 if variant.startswith("label_noise_") else 0.0


def mechanism_removed(variant):
    return variant.startswith("mechanism_removed")


# Task verification for every instructed selector condition, plus two conditions that isolate it.
VERIFICATION_VARIANTS = ("retrieval_order_verified", "without_task_verification")
VARIANTS = VARIANTS + VERIFICATION_VARIANTS
RETRIEVAL_ORDER_VARIANTS = RETRIEVAL_ORDER_VARIANTS + ("retrieval_order_verified",)


def task_verification(variant):
    """Instructed selector conditions and retrieval_order_verified verify the part the instruction names; the pure
    retrieval-order conditions, uninformed-selector conditions and without_task_verification do not.
    """
    if variant == "retrieval_order_verified":
        return True
    return (
        variant not in RETRIEVAL_ORDER_VARIANTS
        and variant not in UNINFORMED_SELECTOR_VARIANTS
        and variant != "without_task_verification"
    )


# Further conditions of the selection study: the two remaining cells of the mechanism-removed setting, a selector
# that sees the candidate images and no candidate text, and a second label shuffle. Every condition above keeps
# its memberships, its task verification and its shuffle seed.
SELECTOR_REFUSAL_VARIANTS = (
    "mechanism_removed_retrieval_order_verified",
    "mechanism_removed_without_task_verification",
)
IMAGE_ONLY_SELECTOR_VARIANTS = ("category_blind_image_only_selector",)
LABEL_NOISE_SEED2_VARIANTS = ("label_noise_30_seed2", "label_noise_30_seed2_retrieval_order")
VARIANTS = VARIANTS + SELECTOR_REFUSAL_VARIANTS + IMAGE_ONLY_SELECTOR_VARIANTS + LABEL_NOISE_SEED2_VARIANTS
RETRIEVAL_ORDER_VARIANTS = RETRIEVAL_ORDER_VARIANTS + (
    "mechanism_removed_retrieval_order_verified",
    "label_noise_30_seed2_retrieval_order",
)
CATEGORY_BLIND_VARIANTS = CATEGORY_BLIND_VARIANTS + IMAGE_ONLY_SELECTOR_VARIANTS
# Conditions that exist only with selection checks.
SELECTION_CHECK_VARIANTS = (
    SELECTION_STUDY_VARIANTS
    + VERIFICATION_VARIANTS
    + SELECTOR_REFUSAL_VARIANTS
    + IMAGE_ONLY_SELECTOR_VARIANTS
    + LABEL_NOISE_SEED2_VARIANTS
)
_task_verification_first_conditions = task_verification


def task_verification(variant):
    """The rule above, plus the two isolating conditions on the mechanism-removed library."""
    if variant == "mechanism_removed_retrieval_order_verified":
        return True
    if variant == "mechanism_removed_without_task_verification":
        return False
    return _task_verification_first_conditions(variant)


def label_noise_seed(variant):
    """Seed of the label shuffle: 20260916, or the second seed 20261108 for the *_seed2 conditions."""
    return 20261108 if variant in LABEL_NOISE_SEED2_VARIANTS else 20260916


@dataclass(frozen=True)
class ConstructionPolicy:
    candidates: int = 20
    batch_size: int = 5
    repairs_per_candidate: int = 1
    minimum_confidence: float = 0.55
    minimum_geometry_score: float = 0.20
    seed: int = 20260916
    materialization_timeout_seconds: int = 600
    # Study condition; 'full' is the method. Every other value of the module study removes exactly one component;
    # the selection-study values need selection_checks. The condition is recorded in the run definition.
    variant: str = "full"
    # Configuration of the main comparison: a decomposition level that times out is cached as a timeout record, and
    # a later request for it returns the timeout at once (affordcraft/build.py). Off in the module study, the
    # selection study and the policy studies.
    cache_timed_out_levels: bool = False
    # Configuration of the selection study: task verification for the conditions that verify (task_verification),
    # each candidate's movable parts and two prompt sentences for the selector, and a per-input time budget checked
    # before each build. The usable-range floors of task verification only exclude near-degenerate joints (PartNet
    # buttons and keys travel 0.1-1% of the object's size).
    selection_checks: bool = False
    time_budget_seconds: int = 1800
    minimum_revolute_range_deg: float = 5.0
    minimum_prismatic_range_fraction: float = 0.001

    def __post_init__(self):
        if not 1 <= self.candidates <= 20 or self.batch_size != 5 or self.repairs_per_candidate not in (0, 1):
            raise ValueError("Invalid construction budget")
        if self.variant not in VARIANTS:
            raise ValueError("Unknown study variant")
        if self.variant in SELECTION_CHECK_VARIANTS and not self.selection_checks:
            raise ValueError("Selection-study conditions require selection_checks")
        if self.variant == "without_repair" and self.repairs_per_candidate != 0:
            raise ValueError("without_repair requires repairs_per_candidate=0")
        if self.variant != "without_repair" and self.repairs_per_candidate != 1:
            raise ValueError("Only without_repair changes the repair budget")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_definition(cls, d):
        keys = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in (d or {}).items() if k in keys})


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def clean_model_input(case):
    """Positive allowlist: evaluation-only fields never enter perception/ranking."""
    clean = {k: case[k] for k in ("input_id", "instruction", "target_noun") if k in case}
    if "image" in case:
        clean["image"] = {k: case["image"][k] for k in ("path", "sha256") if k in case["image"]}
    return clean


def semantic_eligible(row, policy):
    vals = [row.get("confidence"), row.get("geometry_similarity")]
    if not all(isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v) for v in vals):
        return False
    return (
        row.get("category_compatible") is True
        and row.get("mechanism_compatible") is True
        and row.get("subtype_match") not in ("mismatch", None)
        and policy.minimum_confidence <= vals[0] <= 1
        and policy.minimum_geometry_score <= vals[1] <= 1
    )
