"""LoRA fine-tuning of the paper's VLA (OpenVLA-OFT, public LIBERO-Spatial checkpoint) on the same 664 round-2
scene episodes as the paper's head (composed-scene study), with the official OFT recipe: LoRA rank 32 on all
linear layers, L1 regression of the action chunk from the 56 action-token states, proprio projector token,
image augmentation (random 90 % crop + colour jitter; centre crop at test time), AdamW 5e-4.
Inputs and outputs are the paper's: workspace crop + wrist image (320x240), nine joint positions and the
instruction -> eight future joint targets (arm: delta to the chunk-start joints over the frozen per-horizon
scales of the round-2 dataset; fingers: width mapped to [-1, 1]); the unchanged runner executes four.
Every frame of the 664 episodes is a sample (the paper's frozen-feature head used every fourth frame).
Proprio noise as the paper's head: std 0.005 rad on the arm joints with p = 0.75.

    $OPENVLA_OFT_PYTHON train_lora.py --output runs/lora_r32 --gpu 0 --steps 24000 --batch 8 --accum 2 --grad_ckpt 0 \
        --num_workers 8
Reads $AFFORDCRAFT_RUNS/scenes_vla/v20_vla/round2 (configuration.json and dataset/ of the scene study's round 2).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

S = Path(os.environ["AFFORDCRAFT_RUNS"]) / "scenes_vla"
ROUND2 = S / "v20_vla/round2"
HERE = Path(__file__).resolve().parent

p = argparse.ArgumentParser()
p.add_argument("--output", required=True)
p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
p.add_argument("--gpu", type=int, default=0)
p.add_argument("--steps", type=int, default=30000)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--accum", type=int, default=2)
p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--warmup", type=int, default=500)
p.add_argument("--decay_at", type=float, default=0.8, help="learning rate x0.1 after this fraction of the steps")
p.add_argument("--lora_rank", type=int, default=32)
p.add_argument("--grad_ckpt", type=int, default=1)
p.add_argument("--num_workers", type=int, default=8)
p.add_argument("--threads", type=int, default=8)
p.add_argument("--max_frames", type=int, default=0, help="use only the first N frames (code-path check)")
p.add_argument("--save_every", type=int, default=5000)
p.add_argument("--seed", type=int, default=20261107)
a = p.parse_args()
out = Path(a.output)
out.mkdir(parents=True, exist_ok=True)
cfg = json.load(open(ROUND2 / "configuration.json"))
sys.path.insert(0, cfg["tools_dir"])
sys.path.insert(0, str(HERE))
os.environ["HF_MODULES_CACHE"] = str(out / "hf_modules")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import lora_common as C  # noqa: E402

torch.set_num_threads(a.threads)
torch.manual_seed(a.seed)
if a.device == "cuda":
    torch.cuda.set_device(a.gpu)
    device = torch.device("cuda", a.gpu)
else:
    device = torch.device("cpu")

man = json.load(open(ROUND2 / "dataset/manifest.json"))
SCALES = np.asarray(man["horizon_arm_scale_rad"], np.float32)
eps = {}
for line in open(ROUND2 / "dataset/frame_index.jsonl"):
    r = json.loads(line)
    eps.setdefault(r["episode_job"], []).append(r)
for job in eps:
    eps[job].sort(key=lambda r: r["index"])
samples = [(job, i) for job in sorted(eps) for i in range(len(eps[job]))]
if a.max_frames:
    samples = samples[: a.max_frames]
allq = np.asarray([eps[j][i]["proprio"] for j, i in samples], np.float32)
PMEAN, PSTD = allq.mean(0), np.maximum(allq.std(0), 1e-3)

t0 = time.time()
model, vla, head, proj, processor, adapter = C.build(cfg, device, a.lora_rank, bool(a.grad_ckpt))
load_s = time.time() - t0
model.train()
head.train()
proj.train()
prompts = {ins: C.prompt_ids(processor, adapter, ins) for ins in sorted({eps[j][i]["instruction"] for j, i in samples})}
pad_id = processor.tokenizer.pad_token_id
total_draws = a.steps * a.batch * a.accum
order = np.random.default_rng(a.seed).integers(0, len(samples), size=total_draws)


class Draws(torch.utils.data.Dataset):
    """Item n = the n-th draw of the fixed random sample order; augmentation seeded by (seed, n)."""

    def __len__(self):
        return total_draws

    def __getitem__(self, n):
        rng = np.random.default_rng([a.seed, int(n)])
        job, i = samples[int(order[n])]
        rows = eps[job]
        row = rows[i]
        q = np.asarray(row["proprio"], np.float32)
        acts = np.asarray([rows[min(i + k, len(rows) - 1)]["action"] for k in range(C.CHUNK)], np.float32)
        valid = np.asarray([i + k < len(rows) for k in range(C.CHUNK)], np.float32)
        qn = q.copy()
        if rng.random() < 0.75:
            qn[:7] += rng.normal(0.0, 0.005, 7).astype(np.float32)
        tgt = C.encode(acts, q, SCALES, proprio_in=qn)
        imgs = [C.jitter(C.crop(C.load_rgb(row[k]), rng), rng) for k in ("path", "path_wrist")]
        return dict(
            prompt=prompts[row["instruction"]],
            pixel_values=C.pixels(processor, imgs)[0],
            proprio=(qn - PMEAN) / PSTD,
            target=tgt,
            valid=valid,
        )


def collate(items):
    ids, mask, labels = C.collate_tokens([C.sequence(it["prompt"]) for it in items], pad_id)
    return dict(
        ids=ids,
        mask=mask,
        labels=labels,
        pixel_values=torch.stack([it["pixel_values"] for it in items]),
        proprio=torch.tensor(np.stack([it["proprio"] for it in items]), dtype=torch.float32),
        target=torch.tensor(np.stack([it["target"] for it in items])),
        valid=torch.tensor(np.stack([it["valid"] for it in items])),
    )


loader = torch.utils.data.DataLoader(
    Draws(),
    batch_size=a.batch,
    shuffle=False,
    num_workers=a.num_workers,
    collate_fn=collate,
    persistent_workers=a.num_workers > 0,
    prefetch_factor=4 if a.num_workers > 0 else None,
)
params = [q for q in model.parameters() if q.requires_grad] + list(head.parameters()) + list(proj.parameters())
n_lora = sum(q.numel() for q in model.parameters() if q.requires_grad)
opt = torch.optim.AdamW(params, lr=a.lr)
scale_t = torch.tensor(SCALES, device=device)[None, :, None]


def lr_at(step):
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    return a.lr * (0.1 if step >= a.decay_at * a.steps else 1.0)


def save(tag):
    d = out / tag
    model.save_pretrained(str(d / "lora_adapter"))
    torch.save(head.state_dict(), d / "action_head.pt")
    torch.save(proj.state_dict(), d / "proprio_projector.pt")
    return d


log = open(out / "train_log.jsonl", "a")
print(
    json.dumps(
        dict(
            event="start",
            frames=len(samples),
            episodes=len({j for j, _ in samples}),
            lora_params=n_lora,
            head_params=sum(q.numel() for q in head.parameters()),
            load_s=round(load_s, 1),
            device=str(device),
        )
    ),
    flush=True,
)
it = iter(loader)
t_start = time.time()
tick = time.time()
run_loss = run_mae = 0.0
for step in range(a.steps):
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    for _ in range(a.accum):
        b = next(it)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            hs = C.action_states(
                vla,
                proj,
                b["ids"].to(device),
                b["mask"].to(device),
                b["labels"].to(device),
                b["pixel_values"].to(device, torch.bfloat16),
                b["proprio"].to(device),
            )
            pred = head.predict_action(hs)
        valid = b["valid"].to(device)[..., None]
        tgt = b["target"].to(device)
        err = (pred.float() - tgt).abs() * valid
        loss = err.sum() / (valid.sum() * 9).clamp_min(1.0)
        (loss / a.accum).backward()
        run_loss += loss.item() / a.accum
        run_mae += ((err[..., :7] * scale_t).sum() / (valid.sum() * 7).clamp_min(1.0)).item() / a.accum
    gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    every = 1 if a.steps <= 50 else 25
    if (step + 1) % every == 0:
        rec = dict(
            step=step + 1,
            l1=run_loss / every,
            arm_delta_mae_rad=run_mae / every,
            grad_norm=float(gn),
            lr=lr_at(step),
            s_per_step=(time.time() - tick) / every,
            peak_gb=(torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None),
        )
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
        run_loss = run_mae = 0.0
        tick = time.time()
    if a.save_every and (step + 1) % a.save_every == 0 and step + 1 < a.steps:
        save(f"step_{step + 1}")
final = save("final")
manifest = dict(
    base_checkpoint=cfg["base_checkpoint"],
    round2_configuration=str(ROUND2 / "configuration.json"),
    lora_dir=str((final / "lora_adapter").resolve()),
    action_head=str((final / "action_head.pt").resolve()),
    proprio_projector=str((final / "proprio_projector.pt").resolve()),
    proprio_mean=PMEAN.tolist(),
    proprio_std=PSTD.tolist(),
    horizon_arm_scale_rad=SCALES.tolist(),
    lora_rank=a.lora_rank,
    steps=a.steps,
    batch=a.batch,
    accum=a.accum,
    lr=a.lr,
    frames=len(samples),
    seed=a.seed,
    train_s=round(time.time() - t_start, 1),
    load_s=round(load_s, 1),
    peak_gb=(torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None),
)
(out / "checkpoint_manifest.json").write_text(json.dumps(manifest, indent=1))
print(json.dumps(dict(event="done", **{k: manifest[k] for k in ("train_s", "peak_gb", "lora_dir")})), flush=True)
