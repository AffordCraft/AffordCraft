"""Near-duplicate library entries: the removal rules of the held-out-object study, the same functions as in
policy/heldout_objects/ (logic and constants unchanged).

Similarity: cosine similarity of the visual index's own preview features (unit length; normalized again here).
near_dups(cid, tau) lists every indexed entry other than cid with similarity > tau. Same geometry: PartNet-Mobility entries
whose textured meshes are byte-identical (exact) or have the same total vertex and face counts (coarse), from the
mesh-hash table that mesh_hashes() computes. configure() sets the index folder and the mesh-hash table before use."""

import hashlib, json
from functools import lru_cache
from pathlib import Path

import numpy as np

INDEX = None  # visual index folder (candidate_ids.json, features.npy), set by configure()
MESH = None  # mesh-hash table (JSON written from mesh_hashes()), set by configure()


def configure(index_dir=None, mesh_hash=None):
    """Sets the visual index folder and the mesh-hash table and clears the cached copies."""
    global INDEX, MESH
    if index_dir is not None:
        INDEX = Path(index_dir)
        index.cache_clear()
    if mesh_hash is not None:
        MESH = Path(mesh_hash)
        _mesh.cache_clear()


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


def mesh_hashes(dataset):
    """Mesh hashes of every PartNet-Mobility entry of the dataset folder (<id>/textured_objs/*.obj): exact = sha256 over
    the sorted sha256 of its OBJ files (the same geometry under another id), coarse = total vertex and face counts of
    those files."""
    res = {}
    for d in sorted(Path(dataset).iterdir()):
        if not d.name.isdigit():
            continue
        objs = sorted((d / "textured_objs").glob("*.obj")) if (d / "textured_objs").exists() else []
        hs = []
        nv = nf = 0
        for f in objs:
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                for line in fh:
                    h.update(line)
                    nv += line.startswith(b"v ")
                    nf += line.startswith(b"f ")
            hs.append(h.hexdigest())
        res[d.name] = dict(
            exact=hashlib.sha256("".join(sorted(hs)).encode()).hexdigest() if hs else None,
            coarse=f"{nv}:{nf}" if hs else None,
            files=len(objs),
        )
    return res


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
