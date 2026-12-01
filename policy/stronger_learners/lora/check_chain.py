"""Chain check of the LoRA learner on the CPU (no GPU needed), the model loaded exactly as serve_lora.py loads it:
 (a) training frames at test-time preprocessing (centre crop, no jitter, no proprio noise) against the encoded teacher
     targets: L1 in the encoded units (the training loss) and arm MAE in rad, next to the all-zero prediction;
 (b) evaluation queries: the images and proprio the runner sent (trace observation paths), through the same model,
     decoded, against the targets the runner executed (trace policy.raw, chunk steps 0-3).
usage: python check_chain.py --manifest runs/lora_r32/checkpoint_manifest.json --eval eval/lora_vla
                                --output check_chain [--threads 16]"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--manifest", required=True)
p.add_argument("--eval", required=True)
p.add_argument("--output", required=True)
p.add_argument("--threads", type=int, default=16)
p.add_argument("--train_scenes", default="fridge_cup,drawer_two,cabinet1_box,cabinet_cup")
p.add_argument("--train_episodes", type=int, default=2)
p.add_argument("--eval_episodes", default="fridge_cup/episode_0000,cabinet1_box/episode_0000")
p.add_argument("--eval_queries", type=int, default=8)
a = p.parse_args()
cm = json.load(open(a.manifest))
cfg = json.load(open(cm["round2_configuration"]))
sys.path.insert(0, cfg["tools_dir"])
sys.path.insert(0, str(HERE))
out = Path(a.output)
out.mkdir(parents=True, exist_ok=True)
os.environ["HF_MODULES_CACHE"] = str(out / "hf_local_code_cache")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import lora_common as C  # noqa: E402

torch.set_num_threads(a.threads)
device = torch.device("cpu")
t0 = time.time()
model, vla, head, proj, processor, adapter = C.build(cfg, device, lora_dir=cm["lora_dir"])
head.load_state_dict(torch.load(cm["action_head"], map_location=device))
proj.load_state_dict(torch.load(cm["proprio_projector"], map_location=device))
model.eval()
head.eval()
proj.eval()
SC = np.asarray(cm["horizon_arm_scale_rad"], np.float32)
PMEAN = np.asarray(cm["proprio_mean"], np.float32)
PSTD = np.asarray(cm["proprio_std"], np.float32)
pad_id = processor.tokenizer.pad_token_id
res = dict(manifest=a.manifest, load_s=round(time.time() - t0, 1), threads=a.threads, train=[], eval=[])
print(json.dumps(dict(event="loaded", load_s=res["load_s"])), flush=True)


def act(images, q, instruction):
    ids, mask, labels = C.collate_tokens([C.sequence(C.prompt_ids(processor, adapter, instruction))], pad_id)
    pv = C.pixels(processor, [C.crop(im) for im in images])
    pn = torch.tensor(((q - PMEAN) / PSTD)[None], dtype=torch.float32)
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        hs = C.action_states(vla, proj, ids, mask, labels, pv.to(torch.bfloat16), pn)
        return head.predict_action(hs)[0].float().numpy()


def dump():
    (out / "check_chain.json").write_text(json.dumps(res, indent=1))


# (a) training frames
ROUND2 = Path(cm["round2_configuration"]).parent
by_job = defaultdict(list)
for line in open(ROUND2 / "dataset/frame_index.jsonl"):
    r = json.loads(line)
    by_job[r["episode_job"]].append(r)
for scene in a.train_scenes.split(","):
    jobs = sorted(j for j in by_job if by_job[j][0]["scene"] == scene)[: a.train_episodes]
    for job in jobs:
        rows = sorted(by_job[job], key=lambda r: r["index"])
        for i in (len(rows) // 6, len(rows) // 3, len(rows) // 2):
            q = np.asarray(rows[i]["proprio"], np.float32)
            acts = np.asarray([rows[min(i + k, len(rows) - 1)]["action"] for k in range(C.CHUNK)], np.float32)
            valid = np.asarray([i + k < len(rows) for k in range(C.CHUNK)], np.float32)[:, None]
            tgt = C.encode(acts, q, SC)
            tick = time.time()
            pred = act([C.load_rgb(rows[i]["path"]), C.load_rgb(rows[i]["path_wrist"])], q, rows[i]["instruction"])
            l1 = float((np.abs(pred - tgt) * valid).sum() / (valid.sum() * 9))
            l1_zero = float((np.abs(tgt) * valid).sum() / (valid.sum() * 9))
            mae = float((np.abs(pred[:, :7] - tgt[:, :7]) * SC[:, None] * valid).sum() / (valid.sum() * 7))
            res["train"].append(
                dict(
                    scene=scene,
                    job=job,
                    index=i,
                    phase=rows[i].get("phase"),
                    l1=l1,
                    l1_zero_prediction=l1_zero,
                    arm_mae_rad=mae,
                    seconds=round(time.time() - tick, 1),
                )
            )
            print(json.dumps(res["train"][-1]), flush=True)
            dump()
# (b) evaluation queries
E = Path(a.eval)
for name in a.eval_episodes.split(","):
    d = E / name
    ep = json.load(open(d / "episode.json"))
    trace = [json.loads(line) for line in open(d / "trace.jsonl")]
    starts = [i for i, r in enumerate(trace) if (r.get("policy") or {}).get("chunk_index") == 0]
    pick = (
        starts[: a.eval_queries // 2]
        + starts[len(starts) // 2 : len(starts) // 2 + a.eval_queries - a.eval_queries // 2]
    )
    for i in pick:
        ob = trace[i]["observation"]
        q = np.asarray(ob["proprio"], np.float32)
        tick = time.time()
        pred = act([C.load_rgb(ob["path"]), C.load_rgb(ob["path_wrist"])], q, ep["instruction"])
        tgt = C.decode(pred, q, SC)
        diffs = []
        for k in range(4):
            if i + k < len(trace) and (trace[i + k].get("policy") or {}).get("chunk_index") == k:
                diffs.append(float(np.abs(tgt[k] - np.asarray(trace[i + k]["policy"]["raw"], np.float32)).max()))
        res["eval"].append(
            dict(
                episode=name,
                tick=trace[i].get("tick", i),
                steps_compared=len(diffs),
                max_abs_diff_rad=max(diffs) if diffs else None,
                seconds=round(time.time() - tick, 1),
            )
        )
        print(json.dumps(res["eval"][-1]), flush=True)
        dump()
tr = res["train"]
ev = [r["max_abs_diff_rad"] for r in res["eval"] if r["max_abs_diff_rad"] is not None]
res["summary"] = dict(
    train_frames=len(tr),
    train_l1_mean=float(np.mean([r["l1"] for r in tr])),
    train_l1_zero_mean=float(np.mean([r["l1_zero_prediction"] for r in tr])),
    train_arm_mae_rad_mean=float(np.mean([r["arm_mae_rad"] for r in tr])),
    eval_queries=len(ev),
    eval_max_abs_diff_rad=max(ev) if ev else None,
    eval_median_abs_diff_rad=float(np.median(ev)) if ev else None,
)
dump()
print(json.dumps(dict(event="done", **res["summary"])), flush=True)
