"""Image dataset part from the hand-over collection (scene_runner_handover.py --mode handover episodes), in the
format of build_dataset.py, to be appended to the dataset of the 664 episodes (merge_data.py).

Inclusion (the paper's round-2 rule for DAgger episodes, applied to the labelled part):
- episodes with a teacher segment (handover tick h set); episodes the policy passed before any hand-over carry no
  teacher label and are left out;
- object-off-table episodes are rejected;
- teacher passed (result passed, teacher_status completed): all ticks; otherwise (failed, teacher_exception from a
  teacher primitive, budget_exhausted) the last 45 ticks are dropped and the episode needs >= 165 ticks;
- at least 8 labelled ticks (one label chunk) after that;
- dynamics filter as the paper's (--max-horizon-delta 0.75 rad): max over labelled rows i and horizons k < 8 of
  |action[min(i+k, n-1), :7] - proprio[i, :7]|; above 0.75 the episode is rejected.
Rows: every tick 0..n-1 (images, proprio, executed 9-D target), so the GRU sees the policy's own history; labels count
only from h (episodes.json label_start = h; ticks before h hold the policy's commands, phase 'policy').
Images: the same 160x120 function as build_dataset.py (PIL bilinear of the 320x240 PNG), sha256 of every PNG kept.

    $OPENVLA_OFT_PYTHON build_handover.py --runs $V/handover/collect --out $V/handover/data_handover --procs 48
"""

import argparse
import hashlib
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from build_dataset import H, W, sha_file, small

SCENES = sorted(
    [
        "cabinet_cup",
        "fridge_cup",
        "drawer_cup",
        "drawer_to_cabinet",
        "laptop_cup",
        "cabinet1_box",
        "microwave_box",
        "drawer_two",
        "drawer_to_fridge",
        "trashcan_box",
    ]
)
TRUNC, MIN_TICKS, MAX_DELTA, C = 45, 120, 0.75, 8


def work(args):
    mm_path, n_total, items = args
    mm = np.memmap(mm_path, np.uint8, "r+", shape=(n_total, 2, H, W, 3))
    shas = []
    for g, paths in items:
        row = []
        for c in range(2):
            raw = open(paths[c], "rb").read()
            row.append(hashlib.sha256(raw).hexdigest())
            mm[g, c] = small(raw)
        shas.append((g, row))
    mm.flush()
    del mm
    return shas


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--procs", type=int, default=48)
    p.add_argument("--chunk", type=int, default=256)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    table, rows, rejected, listing = [], [], {}, []

    def rej(key, d):
        rejected[key] = rejected.get(key, 0) + 1
        listing.append(dict(episode=str(d), rejected=key))

    for root in a.runs:
        for ej in sorted(Path(root).glob("**/episode_*/episode.json")):
            d = ej.parent
            if "crashed" in d.parts:
                continue
            e = json.loads(ej.read_text())
            ho = e.get("handover") or {}
            h = ho.get("tick")
            if e.get("mode") != "handover":
                rej("not_handover_mode", d)
                continue
            if h is None:
                rej("no_teacher_segment:" + str(ho.get("why")), d)
                continue
            res = e["result"]
            if any(g.get("kind") == "object_on_table" and not g.get("ok") for g in res.get("goals", [])):
                rej("object_off_table", d)
                continue
            passed = res.get("status") == "passed" and e.get("teacher_status") == "completed"
            if not passed and e.get("teacher_status") not in ("completed", "teacher_exception", "budget_exhausted"):
                rej("teacher_status:" + str(e.get("teacher_status")), d)
                continue
            trace = [json.loads(l) for l in open(d / "trace.jsonl")]
            if not passed:
                if len(trace) < MIN_TICKS + TRUNC:
                    rej("failed_too_short", d)
                    continue
                trace = trace[: len(trace) - TRUNC]
            n = len(trace)
            if n - h < C:
                rej("fewer_than_8_labelled_ticks", d)
                continue
            phases = [t["phase"] for t in trace]
            if any(ph != "policy" for ph in phases[:h]) or any(ph == "policy" for ph in phases[h:]):
                raise SystemExit(f"phase_layout_unexpected {d}")
            acts = np.array([t["action"] for t in trace], np.float32)
            props = np.array([t["observation"]["proprio"] for t in trace], np.float32)
            worst = 0.0
            for i in range(h, n):
                for k in range(C):
                    worst = max(worst, float(np.max(np.abs(acts[min(i + k, n - 1), :7] - props[i, :7]))))
            if worst > MAX_DELTA:
                rej(f"horizon_delta_gt_{MAX_DELTA}", d)
                continue
            for t in trace:
                for key in ("path", "path_wrist"):
                    if not t["observation"].get(key) or not Path(t["observation"][key]).exists():
                        raise SystemExit(f"missing_frame {d} {t['tick']} {key}")
            sc = e["scene"]
            table.append(
                dict(
                    job=str(d.resolve()),
                    scene=sc,
                    scene_idx=SCENES.index(sc),
                    start=len(rows),
                    length=n,
                    mode="handover",
                    failed_episode=not passed,
                    first_index=0,
                    label_start=int(h),
                    handover=ho,
                    teacher_result=res.get("status"),
                    teacher_status=e.get("teacher_status"),
                    seed=e["seed"],
                    instruction=e["instruction"],
                )
            )
            for i, t in enumerate(trace):
                rows.append(
                    dict(
                        path=t["observation"]["path"],
                        path_wrist=t["observation"]["path_wrist"],
                        proprio=t["observation"]["proprio"],
                        action=t["action"],
                        scene=sc,
                    )
                )
    n = len(rows)
    if not n:
        raise SystemExit("no_episodes")
    np.save(out / "proprio.npy", np.asarray([r["proprio"] for r in rows], np.float32))
    np.save(out / "action.npy", np.asarray([r["action"] for r in rows], np.float32))
    np.save(out / "scene_idx.npy", np.asarray([SCENES.index(r["scene"]) for r in rows], np.int16))
    mm_path = out / "images_u8_N2_120_160_3.bin"
    np.memmap(mm_path, np.uint8, "w+", shape=(n, 2, H, W, 3)).flush()
    items = [(g, (r["path"], r["path_wrist"])) for g, r in enumerate(rows)]
    tasks = [(str(mm_path), n, items[k : k + a.chunk]) for k in range(0, n, a.chunk)]
    png_sha = [None] * n
    with Pool(a.procs) as pool:
        for k, res in enumerate(pool.imap_unordered(work, tasks)):
            for g, row in res:
                png_sha[g] = row
            if k % 100 == 0:
                print(json.dumps(dict(chunks_done=k + 1, of=len(tasks), s=round(time.time() - t0, 1))), flush=True)
    with open(out / "frame_png_sha256.jsonl", "w") as f:
        for g, r in enumerate(rows):
            f.write(
                json.dumps(
                    dict(
                        g=g,
                        path=r["path"],
                        sha256=png_sha[g][0],
                        path_wrist=r["path_wrist"],
                        sha256_wrist=png_sha[g][1],
                    )
                )
                + "\n"
            )
    (out / "episodes.json").write_text(json.dumps(table))
    (out / "inclusion.json").write_text(
        json.dumps(dict(included=len(table), rejected=rejected, listing=listing), indent=1)
    )
    meta = dict(
        source_runs=[str(Path(r).resolve()) for r in a.runs],
        episodes=len(table),
        frames=n,
        labelled_frames=int(sum(t["length"] - t["label_start"] for t in table)),
        per_scene={s: sum(1 for t in table if t["scene"] == s) for s in SCENES},
        per_why={
            w: sum(1 for t in table if t["handover"].get("why") == w)
            for w in sorted({t["handover"].get("why") for t in table})
        },
        teacher_passed=sum(1 for t in table if not t["failed_episode"]),
        rejected=rejected,
        scenes=SCENES,
        image_shape=[2, H, W, 3],
        image_order=["workspace", "wrist"],
        rule=dict(truncate=TRUNC, min_ticks=MIN_TICKS + TRUNC, max_horizon_delta=MAX_DELTA, chunk=C),
        build_s=round(time.time() - t0, 1),
        code_sha256=sha_file(__file__),
    )
    meta["files_sha256"] = {f.name: sha_file(f) for f in sorted(out.glob("*.npy"))} | {
        "episodes.json": sha_file(out / "episodes.json"),
        "frame_png_sha256.jsonl": sha_file(out / "frame_png_sha256.jsonl"),
        mm_path.name: sha_file(mm_path),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(
        json.dumps(
            dict(
                event="done",
                episodes=len(table),
                frames=n,
                labelled=meta["labelled_frames"],
                rejected=rejected,
                s=meta["build_s"],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
