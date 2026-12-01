"""Near-duplicate library entries by the retrieval index's own preview features (cosine similarity of the visual-index
features, which are unit length). Used by the held-out-object study to remove every entry that looks like the held-out object
from the library (not only its own id), and by make_tasks.py to keep look-alike entries on one side of the unseen-asset split.
mesh_dups reads the same-mesh table of heldout_objects/mesh_hash.py. Environment: AFFORDCRAFT_INDEX, POLICY_MESH_HASH.
"""

import json, os, sys
from functools import lru_cache
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from study_paths import INDEX, MESH_HASH


@lru_cache(maxsize=1)
def index():
    ids = json.loads((INDEX / "candidate_ids.json").read_text())
    X = np.array(np.load(INDEX / "features.npy", mmap_mode="r"), np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    return ids, X, {c: i for i, c in enumerate(ids)}


def sims(cid):
    """similarity of every indexed entry to cid ({} when cid is not indexed)"""
    ids, X, pos = index()
    if cid not in pos:
        return {}
    s = X @ X[pos[cid]]
    return dict(zip(ids, (float(v) for v in s)))


def near_dups(cid, tau):
    """indexed entries other than cid with similarity > tau, most similar first"""
    s = sims(cid)
    return [c for c, v in sorted(s.items(), key=lambda x: -x[1]) if c != cid and v > tau]


def sim(a, b):
    ids, X, pos = index()
    return float(X[pos[a]] @ X[pos[b]]) if a in pos and b in pos else None


MESH = MESH_HASH  # heldout_objects/mesh_hash.py


@lru_cache(maxsize=1)
def _mesh():
    mh = json.loads(MESH.read_text())
    ex = {}
    co = {}
    for c, v in mh.items():
        if v.get("exact"):
            ex.setdefault(v["exact"], []).append(c)
        if v.get("coarse"):
            co.setdefault(v["coarse"], []).append(c)
    return mh, ex, co


def mesh_dups(cid):
    """PartNet entries with the same geometry as cid: byte-identical OBJ files, or the same total vertex and face counts"""
    mh, ex, co = _mesh()
    v = mh.get(cid)
    if not v:
        return []
    return sorted({x for x in ex.get(v.get("exact"), []) + co.get(v.get("coarse"), []) if x != cid})
