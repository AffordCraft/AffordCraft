"""One training dataset for the hand-over round = the visuomotor dataset of the paper's 664 round-2 episodes
(build_dataset.py) followed by the hand-over part (build_handover.py). Rows of the first part keep their
order and indices; the hand-over episodes' start is shifted by its frame count. Every episode of the first
part gets label_start 0 (train.py's behaviour), the hand-over ones their hand-over tick. Normalisation (proprio
mean / std) and the target scales are those of the first part, unchanged. While copying, the sha256 of each
image part is checked against its source record (for the first part: --base_images_sha256, the sha256 of
its images_u8_N2_120_160_3.bin).

    python3 merge_data.py --base $V/data --base_images_sha256 <sha256> --part $V/handover/data_handover \
        --out $V/handover/data_merged
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

IMG = "images_u8_N2_120_160_3.bin"


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--base_images_sha256", required=True)
    p.add_argument("--part", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    t0 = time.time()
    base, part, out = Path(a.base), Path(a.part), Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    mb, mp = json.load(open(base / "meta.json")), json.load(open(part / "meta.json"))
    if mb["scenes"] != mp["scenes"] or mb["image_shape"] != mp["image_shape"] or mb["image_order"] != mp["image_order"]:
        raise SystemExit("scene list or image layout differs")
    for f, s in mp["files_sha256"].items():
        if (part / f).exists() and sha_file(part / f) != s:
            raise SystemExit("part file changed: " + f)
    for f, s in mb["files_sha256"].items():
        if sha_file(base / f) != s:
            raise SystemExit("base file changed: " + f)
    nb, npart = mb["frames"], mp["frames"]
    sums = {}
    with open(out / IMG, "wb") as w:
        for src, want, label in (
            (base / IMG, a.base_images_sha256, "base"),
            (part / IMG, mp["files_sha256"][IMG], "part"),
        ):
            h = hashlib.sha256()
            with open(src, "rb") as f:
                for b in iter(lambda: f.read(1 << 24), b""):
                    h.update(b)
                    w.write(b)
            if h.hexdigest() != want:
                raise SystemExit(f"{label} images sha256 mismatch")
            sums[label] = h.hexdigest()
    if (out / IMG).stat().st_size != (nb + npart) * int(np.prod(mb["image_shape"])):
        raise SystemExit("merged image size")
    for f in ("proprio.npy", "action.npy", "scene_idx.npy"):
        x, y = np.load(base / f), np.load(part / f)
        if len(x) != nb or len(y) != npart:
            raise SystemExit("row count " + f)
        np.save(out / f, np.concatenate([x, y]))
    eb, ep = json.load(open(base / "episodes.json")), json.load(open(part / "episodes.json"))
    table = [dict(t, label_start=0) for t in eb] + [dict(t, start=t["start"] + nb) for t in ep]
    (out / "episodes.json").write_text(json.dumps(table))
    meta = dict(mb)
    meta.update(
        frames=nb + npart,
        episodes=len(table),
        per_scene={s: sum(1 for t in table if t["scene"] == s) for s in mb["scenes"]},
        per_mode={m: sum(1 for t in table if t["mode"] == m) for m in sorted({t["mode"] for t in table})},
        labelled_frames_handover=mp["labelled_frames"],
        merged_from=dict(
            base=str(base.resolve()),
            base_meta_sha256=sha_file(base / "meta.json"),
            base_images_sha256=sums["base"],
            part=str(part.resolve()),
            part_meta_sha256=sha_file(part / "meta.json"),
            part_images_sha256=sums["part"],
        ),
        merge_s=round(time.time() - t0, 1),
        merge_code_sha256=sha_file(__file__),
    )
    meta["files_sha256"] = {f.name: sha_file(f) for f in sorted(out.glob("*.npy"))} | {
        "episodes.json": sha_file(out / "episodes.json")
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(
        json.dumps(
            dict(event="done", frames=meta["frames"], episodes=len(table), per_mode=meta["per_mode"], s=meta["merge_s"])
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
