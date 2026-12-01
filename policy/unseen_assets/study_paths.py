"""Locations and interpreters of the two policy studies, read from environment variables (no machine paths in the code).

AFFORDCRAFT_RUNS (run root), POLICY_STUDIES_ROOT (study data, default $AFFORDCRAFT_RUNS/policy_studies), AFFORDCRAFT_PROJECT_ROOT
(asset sources), AFFORDCRAFT_CATALOG (library catalog), AFFORDCRAFT_INDEX (visual index: candidate_ids.json, features.npy),
PARTNET_MOBILITY_DATASET (PartNet-Mobility dataset/ folder: <id>/mobility.urdf, semantics.txt, textured_objs/),
POLICY_MESH_HASH (same-mesh table of heldout_objects/mesh_hash.py), POLICY_BASE_CONFIGURATION (head configuration of the
composed-scene study, written by policy/scenes/vla_head/make_config.py), AFFORDCRAFT_RESCALE_USDA (uniform USD rescaling
helper: RESCALE SRC SCALE DST), interpreters AFFORDCRAFT_RUNTIME_PYTHON, AFFORDCRAFT_ISAAC_PYTHON, AFFORDCRAFT_SELECTOR_PYTHON,
OPENVLA_OFT_PYTHON."""

import os, sys
from pathlib import Path


def _path(variable, default):
    return Path(os.path.expanduser(os.environ.get(variable, str(default))))


REPO = Path(__file__).resolve().parents[2]
RUNS = _path("AFFORDCRAFT_RUNS", "runs")
ROOT = _path("POLICY_STUDIES_ROOT", RUNS / "policy_studies")
PROJECT_ROOT = _path("AFFORDCRAFT_PROJECT_ROOT", "workspace")
CATALOG = _path("AFFORDCRAFT_CATALOG", PROJECT_ROOT / "catalog" / "catalog.json")
INDEX = _path("AFFORDCRAFT_INDEX", PROJECT_ROOT / "index" / "visual-large-001")
PARTNET = _path("PARTNET_MOBILITY_DATASET", PROJECT_ROOT / "partnet-mobility" / "dataset")
MESH_HASH = _path("POLICY_MESH_HASH", ROOT / "heldout" / "partnet_mesh_hash.json")
SCENE_CONFIGURATION = _path("POLICY_BASE_CONFIGURATION", RUNS / "scenes_vla" / "vla" / "training_configuration.json")
RESCALE_USDA = os.environ.get("AFFORDCRAFT_RESCALE_USDA", "rescale_usda.py")
RUNTIME_PYTHON = os.environ.get("AFFORDCRAFT_RUNTIME_PYTHON", sys.executable)
ISAAC_PYTHON = os.environ.get("AFFORDCRAFT_ISAAC_PYTHON", "python")
SELECTOR_PYTHON = os.environ.get("AFFORDCRAFT_SELECTOR_PYTHON", sys.executable)
OPENVLA_OFT_PYTHON = os.environ.get("OPENVLA_OFT_PYTHON", "python")
