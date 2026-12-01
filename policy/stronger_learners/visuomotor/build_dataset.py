"""Image dataset of the visuomotor policy: the paper's round-2 scene dataset (v20_vla/round2/dataset: 664 episodes, 373,031 frames,
frame_index.jsonl) for a visuomotor policy with a trainable image encoder.

Per frame: the workspace crop and the wrist image (320x240 PNG, exactly what the policy service received during
collection) resized to 160x120 with PIL bilinear (the policy service serve.py applies the same function to the images the
runner sends), stored as uint8 [N, 2, 120, 160, 3] in one memmap; proprio [N, 9], action [N, 9] (executed 9-D joint
targets, observation before action), scene index [N]. Episodes keep the order of sorted episode_job, frames the
order of 'index'. Every PNG's sha256 is checked against frame_index.jsonl.

    $OPENVLA_OFT_PYTHON build_dataset.py --out $V/data --procs 48
Reads $AFFORDCRAFT_RUNS/scenes_vla/v20_vla/round2/dataset (the scene study's round-2 dataset).
"""

import argparse
import hashlib
import io
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

S = Path(os.environ["AFFORDCRAFT_RUNS"]) / "scenes_vla"
ROUND2 = S / "v20_vla/round2"
W, H = 160, 120


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def small(raw):
    """320x240 PNG bytes -> uint8 (120, 160, 3). Shared with the policy service (same PIL call)."""
    with Image.open(io.BytesIO(raw)) as im:
        im = im.convert("RGB")
        if im.size != (320, 240):
            raise ValueError("image_contract_changed")
        return np.asarray(im.resize((W, H), Image.BILINEAR), np.uint8)


def work(args):
    mm_path, n_total, items = args
    mm = np.memmap(mm_path, np.uint8, "r+", shape=(n_total, 2, H, W, 3))
    bad = []
    for g, paths, shas in items:
        for c in range(2):
            raw = open(paths[c], "rb").read()
            if hashlib.sha256(raw).hexdigest() != shas[c]:
                bad.append([g, c, paths[c]])
            mm[g, c] = small(raw)
    mm.flush()
    del mm
    return len(items), bad


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--procs", type=int, default=48)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--max_episodes", type=int, default=0, help="code-path check on the first N episodes")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    man = json.load(open(ROUND2 / "dataset/manifest.json"))
    eps = {}
    for line in open(ROUND2 / "dataset/frame_index.jsonl"):
        r = json.loads(line)
        eps.setdefault(r["episode_job"], []).append(r)
    jobs = sorted(eps)
    if a.max_episodes:
        jobs = jobs[: a.max_episodes]
    scenes = sorted({eps[j][0]["scene"] for j in jobs})
    instr = {}
    table, rows = [], []
    for j in jobs:
        rs = sorted(eps[j], key=lambda r: r["index"])
        if [r["index"] for r in rs] != list(range(rs[0]["index"], rs[0]["index"] + len(rs))):
            raise ValueError("frame_index_gap " + j)
        sc = {r["scene"] for r in rs}
        ins = {r["instruction"] for r in rs}
        if len(sc) != 1 or len(ins) != 1:
            raise ValueError("mixed_episode " + j)
        s, i = sc.pop(), ins.pop()
        if instr.setdefault(i, s) != s:
            raise ValueError("instruction_maps_two_scenes")
        table.append(
            dict(
                job=j,
                scene=s,
                scene_idx=scenes.index(s),
                start=len(rows),
                length=len(rs),
                mode=rs[0]["mode"],
                failed_episode=bool(rs[0]["failed_episode"]),
                first_index=rs[0]["index"],
            )
        )
        rows += rs
    if len(set(instr.values())) != len(scenes):
        raise ValueError("scene_without_unique_instruction")
    n = len(rows)
    proprio = np.asarray([r["proprio"] for r in rows], np.float32)
    action = np.asarray([r["action"] for r in rows], np.float32)
    scene_idx = np.asarray([scenes.index(r["scene"]) for r in rows], np.int16)
    np.save(out / "proprio.npy", proprio)
    np.save(out / "action.npy", action)
    np.save(out / "scene_idx.npy", scene_idx)
    mm_path = out / "images_u8_N2_120_160_3.bin"
    np.memmap(mm_path, np.uint8, "w+", shape=(n, 2, H, W, 3)).flush()
    items = [(g, (r["path"], r["path_wrist"]), (r["sha256"], r["sha256_wrist"])) for g, r in enumerate(rows)]
    tasks = [(str(mm_path), n, items[k : k + a.chunk]) for k in range(0, n, a.chunk)]
    done, bad = 0, []
    with Pool(a.procs) as pool:
        for k, (m, b) in enumerate(pool.imap_unordered(work, tasks)):
            done += m
            bad += b
            if k % 200 == 0:
                print(json.dumps(dict(frames_done=done, of=n, bad=len(bad), s=round(time.time() - t0, 1))), flush=True)
    if bad:
        (out / "sha_mismatch.json").write_text(json.dumps(bad[:1000]))
        raise SystemExit("sha_mismatch %d" % len(bad))
    meta = dict(
        source_dataset=str(ROUND2 / "dataset"),
        manifest_sha256=sha_file(ROUND2 / "dataset/manifest.json"),
        frame_index_sha256=sha_file(ROUND2 / "dataset/frame_index.jsonl"),
        episodes=len(table),
        frames=n,
        per_scene={s: sum(1 for t in table if t["scene"] == s) for s in scenes},
        per_mode={m: sum(1 for t in table if t["mode"] == m) for m in sorted({t["mode"] for t in table})},
        scenes=scenes,
        instruction_to_scene=instr,
        image_shape=[2, H, W, 3],
        image_order=["workspace", "wrist"],
        resize="PIL 10 Image.resize((160,120), BILINEAR) of the 320x240 RGB PNG",
        horizon_arm_scale_rad=man["horizon_arm_scale_rad"],
        proprio_mean=man["proprio_mean"],
        proprio_std=man["proprio_std"],
        chunk=man["chunk"],
        execute_prefix=man["execute_prefix"],
        manifest_frame_count=man["frame_count"],
        manifest_episode_count=man["episode_count"],
        png_sha256_checked=2 * n,
        build_s=round(time.time() - t0, 1),
        code_sha256=sha_file(__file__),
    )
    (out / "episodes.json").write_text(json.dumps(table))
    files = {f.name: sha_file(f) for f in sorted(out.glob("*.npy"))} | {
        "episodes.json": sha_file(out / "episodes.json")
    }
    meta["files_sha256"] = files
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(dict(event="done", frames=n, episodes=len(table), s=meta["build_s"])), flush=True)


if __name__ == "__main__":
    main()
