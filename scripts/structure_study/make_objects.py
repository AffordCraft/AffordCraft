"""Objects of the structure comparison (CPU; reads the catalog, the visual index, the mesh-hash table and the
PartNet-Mobility sources; writes the object list in the format of data/inputs/structure_objects_565.json).

Objects: PartNet-Mobility catalog entries (source URDF, in the visual index, no missing mesh) with at least one door,
drawer or lid, in the catalog categories whose such entries carry at least two different structure signatures
(structure.py); per category the first --per-category entries in sha256(ORDER_SALT + cid) order, ORDER_SALT being a fixed
salt of the object order.
Removal per object, the rules of the held-out-object study (near_duplicates.py): the object, every entry with index
preview similarity > 0.9 to it, every entry with the same geometry (heldout_exclude). An object whose category keeps
fewer than 20 indexed entries after its removal is skipped and listed.
Main part (the part the part instruction names) and its verb: structure.py. part_requirement is what task verification
reads from the part instruction. same_signature_left / same_ddl_left: entries of the category left after the removal
with the object's full / door-drawer-lid signature (the expected match of a random entry of the category).
The mesh-hash table is read from --mesh-hash; when that file does not exist it is computed from --partnet and written.
usage (runtime environment): make_objects.py --index runs/index/dinov2 --mesh-hash runs/structure_study/mesh_hash.json
    --output runs/structure_study/objects.json [--partnet DIR] [--catalog C] [--per-category 40]"""

import argparse, collections, hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from affordcraft import paths  # noqa: E402
from affordcraft.catalog import resolve  # noqa: E402
from affordcraft.mechanism import vocabulary, requirement  # noqa: E402
from near_duplicates import configure, index, near_dups, mesh_dups, mesh_hashes  # noqa: E402
from structure import KEYS, VERB, CAT_T, PART_T, signature, ddl, main_part  # noqa: E402

ORDER_SALT = "S3:"  # fixed salt of the object order within a category
PER_CATEGORY = 40
MIN_LEFT = 20
TAU = 0.9
DESCRIPTION = (
    "Objects of the structure comparison (appendix, Table 'structure'): PartNet-Mobility library entries (source URDF, "
    "in the visual index, no missing mesh) with at least one door, drawer or lid, in the catalog categories whose such "
    "entries carry at least two different structure signatures; per category the first per_category entries in "
    "sha256('S3:' + cid) order. Structure signature: every moving part of the entry's PartNet-Mobility motion "
    "annotation (hinge -> revolute; slider -> prismatic; static, heavy and free parts do not move) counted as {door, "
    "drawer, lid, other} x {revolute, prismatic}, the class read with the word rules of task verification (plural "
    "stripped, generic words dropped, cap/cover/flap -> lid, tray/shelf -> drawer, hatch/gate -> door; door before "
    "drawer before lid). For each object the object itself, every entry whose index preview similarity to it exceeds "
    "tau and every entry with the same geometry are removed from the library before selection (heldout_exclude); an "
    "object whose category keeps fewer than min_left indexed entries is skipped. main_part: the class among "
    "door/drawer/lid with the most parts (ties door, drawer, lid) and the motion most of them have (ties revolute); "
    "instruction_part names it with the phrase of the part-specified setting."
)


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def main():
    A = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    A.add_argument("--output", required=True, help="object list (JSON)")
    A.add_argument("--index", required=True, help="visual index folder (candidate_ids.json, features.npy)")
    A.add_argument("--mesh-hash", required=True, help="mesh-hash table (JSON); computed from --partnet when missing")
    A.add_argument(
        "--partnet",
        default=str(paths.PROJECT_ROOT / "partnet-mobility" / "dataset"),
        help="PartNet-Mobility dataset folder (<id>/textured_objs), read only to compute a missing mesh-hash table",
    )
    A.add_argument("--catalog", default=str(paths.catalog_path()))
    A.add_argument("--per-category", type=int, default=PER_CATEGORY)
    a = A.parse_args()
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    mesh = Path(a.mesh_hash)
    if not mesh.exists():
        mesh.parent.mkdir(parents=True, exist_ok=True)
        mesh.write_text(json.dumps(mesh_hashes(a.partnet)))
    configure(index_dir=a.index, mesh_hash=mesh)
    CATALOG = Path(a.catalog)
    entries = json.load(open(CATALOG))["entries"]
    cat = {str(e["candidate_id"]): e for e in entries}
    ids, _, _ = index()
    indexed = set(ids)
    vocab = vocabulary(entries)
    sig = {c: signature(e) for c, e in cat.items()}

    def usable(c):
        e = cat[c]
        # Relative catalog paths resolve against the project root, as everywhere in the method.
        u = resolve((e.get("urdf") or {}).get("path", ""), paths.PROJECT_ROOT)
        return (
            bool(e.get("urdf"))
            and c in indexed
            and not e.get("missing_mesh_paths")
            and u.is_file()
            and (u.parent / "textured_objs").is_dir()
        )

    elig = [c for c in cat if usable(c) and ddl(sig[c])]
    by = collections.defaultdict(list)
    for c in elig:
        by[cat[c]["category"]].append(c)
    cats = {
        k: dict(eligible=len(v), signatures=len({json.dumps(sig[c], sort_keys=True) for c in v}))
        for k, v in sorted(by.items())
    }
    kept = sorted(k for k, v in cats.items() if v["signatures"] >= 2)
    members = collections.defaultdict(set)
    for c in ids:
        members[cat[c]["category"]].add(c)
    objects = []
    skipped = []
    for k in kept:
        for c in sorted(by[k], key=lambda x: h(ORDER_SALT + x))[: a.per_category]:
            nd = near_dups(c, TAU)
            md = mesh_dups(c)
            removal = list(nd) + [x for x in md if x not in nd]
            left = sorted(members[k] - {c} - set(removal))
            row = dict(
                cid=c,
                category=k,
                signature=sig[c],
                near_dup_090=nd,
                mesh_dups=md,
                heldout_exclude=[c] + removal,
                category_left=len(left),
            )
            if len(left) < MIN_LEFT:
                skipped.append(dict(row, reason=f"category_left_below_{MIN_LEFT}"))
                continue
            mc, mm = main_part(sig[c])
            verb = VERB[(mc, mm)]
            instr = PART_T.format(k, verb)
            row.update(
                main_part=dict(part_class=mc, motion=mm, verb=verb),
                instruction_category=CAT_T.format(k),
                instruction_part=instr,
                part_requirement=requirement(instr, vocab),
                # base rates in the category library left after the removal (no retrieval, no selector)
                same_signature_left=sum(sig[x] == sig[c] for x in left),
                same_ddl_left=sum(ddl(sig[x]) == ddl(sig[c]) for x in left),
            )
            objects.append(row)
    res = dict(
        description=DESCRIPTION,
        catalog_sha256=hashlib.sha256(CATALOG.read_bytes()).hexdigest(),
        per_category=a.per_category,
        min_left=MIN_LEFT,
        tau=TAU,
        keys=KEYS,
        categories=cats,
        kept_categories=kept,
        objects=objects,
        skipped=skipped,
        summary=dict(
            eligible=len(elig),
            categories_with_ddl=len(cats),
            kept_categories=len(kept),
            objects=len(objects),
            skipped=len(skipped),
            by_category={
                k: dict(
                    objects=sum(o["category"] == k for o in objects), skipped=sum(o["category"] == k for o in skipped)
                )
                for k in kept
            },
        ),
    )
    out.write_bytes((json.dumps(res, indent=2) + "\n").encode())
    print(json.dumps(res["summary"]))
    print(json.dumps({k: v for k, v in cats.items()}))


if __name__ == "__main__":
    main()
