"""Photographs and input lists of the structure comparison.

Photographs: the renderer of the held-out-object study (photo_render.render, unchanged) on the objects of make_objects.py,
800x600, with front = +x, the PartNet-Mobility canonical front, and uniform_scale = 1 (PartNet units; camera distance,
floor and wall scale with the object).
Modes:
  objects <objects.json> <out_dir> [--gpu G] [--shard i/n] [--partnet DIR]: render objects[i::n] into <out_dir>/shard_<i>
    (gt.json = the render list, photos.json)
  inputs <objects.json> <out_dir>: from every shard's photos.json, per object one input with the category-only
    instruction (inputs_cat.json) and one naming its main part (inputs_part.json); input_id 'object_' + cid,
    target_noun = catalog category, heldout_exclude = the object + its near-duplicates (> 0.9) + same-geometry entries
    (make_objects.py), read only by the first-choice backend (select_first_choice.py); photos_all.json lists the photos.
usage (runtime environment with nvdiffrast for 'objects'): render_objects.py <mode> <objects.json> <out_dir> [--gpu G]
    [--shard i/n] [--partnet DIR]"""

import argparse, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from affordcraft import paths  # noqa: E402

INPUT_PREFIX = "object_"
SIZE = "800x600"


def render_shard(objects, out, shard, gpu, partnet):
    from photo_render import render

    i, n = (int(x) for x in shard.split("/"))
    O = objects[i::n]
    dst = out / f"shard_{i}"
    dst.mkdir(exist_ok=True)
    gt = dst / "gt.json"
    gts = [dict(cid=o["cid"], category=o["category"], uniform_scale=1.0, front=[1.0, 0.0, 0.0]) for o in O]
    gt.write_text(json.dumps(dict(gts=gts, note=f"render list, shard {i}/{n} (render_objects.py)"), indent=1))
    rows = render(json.load(open(gt))["gts"], dst, partnet, size=SIZE, gpu=gpu)
    print("DONE", len(rows))


def write_inputs(objects, out):
    O = objects
    rows = {}
    for p in sorted(out.glob("shard_*/photos.json")):
        rows.update({r["cid"]: r for r in json.load(open(p))})
    missing = [o["cid"] for o in O if o["cid"] not in rows]
    files = {}
    for key, field, note in (
        ("inputs_cat.json", "instruction_category", "category instruction"),
        ("inputs_part.json", "instruction_part", "instruction names the main part"),
    ):
        lst = [
            dict(
                input_id=INPUT_PREFIX + o["cid"],
                dataset="structure_study_render",
                image=dict(path=rows[o["cid"]]["path"], sha256=rows[o["cid"]]["sha256"]),
                target_noun=o["category"],
                instruction=o[field],
                heldout_exclude=o["heldout_exclude"],
                heldout_tau=0.9,
            )
            for o in O
            if o["cid"] in rows
        ]
        (out / key).write_text(
            json.dumps(
                dict(
                    inputs=lst,
                    n=len(lst),
                    note=f"renders of PartNet-Mobility objects, {note}; heldout_exclude = object + entries with index "
                    "similarity > 0.9 + entries with the same geometry, read only by the first-choice backend",
                ),
                indent=1,
            )
        )
        files[key] = len(lst)
    (out / "photos_all.json").write_text(json.dumps([rows[o["cid"]] for o in O if o["cid"] in rows], indent=1))
    summary = dict(photos=len(rows), objects=len(O), missing=missing, inputs=files)
    print(json.dumps(summary))
    return summary


def main():
    A = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    A.add_argument("mode", choices=["objects", "inputs"])
    A.add_argument("src", help="object list of make_objects.py")
    A.add_argument("out")
    A.add_argument("--gpu", type=int, default=0)
    A.add_argument("--shard", default="0/1")
    A.add_argument("--partnet", default=str(paths.PROJECT_ROOT / "partnet-mobility" / "dataset"))
    a = A.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    objects = json.load(open(a.src))["objects"]
    if a.mode == "objects":
        render_shard(objects, out, a.shard, a.gpu, a.partnet)
    else:
        write_inputs(objects, out)


if __name__ == "__main__":
    main()
