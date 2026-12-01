"""Method inputs from the rendered photos (CPU): one input per held-out object with the category-only instruction (as the
2,000 inputs of the main comparison) and one naming the operated part. target_noun is the object's catalog category, the label
retrieval prefers (vision.ground sets category_for_retrieval to it); the instruction uses the noun of NOUN. heldout_exclude,
read only by the held-out backend of run_method.py, removes the object, every entry whose retrieval-index preview feature is
closer than tau to it (near_dup_090 in gt.json, written by select_objects.py) and every entry with the same geometry
(near_duplicates.mesh_dups: identical OBJ files, or the same total vertex and face counts); the *_t080 files repeat the objects
whose tau=0.8 set is larger, for the stricter run. Refuses when a random entry of an object falls in its removal set.
usage: method_inputs.py <gt.json> <photos_dir>   (render_inputs.py calls write_inputs after rendering)"""

import json, sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "unseen_assets")]
from near_duplicates import mesh_dups

NOUN = {
    "StorageFurniture": "Cabinet",
    "Table": "Table",
    "Refrigerator": "Refrigerator",
    "Microwave": "Microwave",
    "Safe": "Safe",
    "WashingMachine": "Washing machine",
}  # the instruction's noun
VERB = {"close_door": "open its hinged door", "close_drawer": "pull out its drawer"}


def removal(g, tau):
    nd = g.get("near_dup_" + tau)
    if nd is None:
        raise SystemExit("gt.json has no near_dup_%s for %s: rerun select_objects.py" % (tau, g["cid"]))
    return list(nd) + [c for c in mesh_dups(g["cid"]) if c not in nd]


def write_inputs(out, gts, rows):
    out = Path(out)
    by = {x["cid"]: x for x in rows}
    files = {}
    for g in gts:
        bad = set(g.get("random", [])) & set(removal(g, "090"))
        if bad:
            raise SystemExit(f"random entries {sorted(bad)} of GT {g['cid']} are in its removal set: redraw them")
    for tau, suffix in (("090", ""), ("080", "_t080")):
        cat = []
        part = []
        for g in gts:
            x = by.get(g["cid"])
            if x is None:
                continue
            nd = removal(g, tau)
            if tau == "080" and set(nd) == set(removal(g, "090")):
                continue  # same exclusion set as the main run
            noun = NOUN.get(g["category"], g["category"])
            base = dict(
                input_id="L_" + g["cid"],
                dataset="heldout_render",
                image=dict(path=x["path"], sha256=x["sha256"]),
                target_noun=g["category"],
                heldout_exclude=[g["cid"]] + nd,
                heldout_tau=float("0." + tau[1:]),
            )
            cat.append(
                dict(
                    base,
                    instruction=f"Construct an interactive simulation asset for the {noun} visible in this image. Preserve its mechanism and natural support conditions.",
                )
            )
            part.append(
                dict(
                    base,
                    instruction=f"Construct an interactive simulation asset for the {noun} visible in this image so that a robot can {VERB[g['kind']]}. Preserve its mechanism and natural support conditions.",
                )
            )
        for name, lst, note in (
            (f"inputs{suffix}.json", cat, "category instruction"),
            (f"inputs_part{suffix}.json", part, "instruction names the operated part"),
        ):
            (out / name).write_text(
                json.dumps(
                    dict(
                        inputs=lst,
                        n=len(lst),
                        note=f"renders of held-out PartNet-Mobility objects, {note}; heldout_exclude = GT + entries with index similarity > tau + entries with the same geometry, read only by the held-out backend",
                    ),
                    indent=1,
                )
            )
            files[name] = len(lst)
    return files


if __name__ == "__main__":
    gts = json.load(open(sys.argv[1]))["gts"]
    rows = json.load(open(Path(sys.argv[2]) / "photos.json"))
    print(json.dumps(write_inputs(sys.argv[2], gts, rows)))
