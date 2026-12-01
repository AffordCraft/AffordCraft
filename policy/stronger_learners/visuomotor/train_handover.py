"""Train one visuomotor policy (V1 or V2) on its image dataset with the hand-over episodes added (merge_data.py).

Copy of train.py for the hand-over round: identical to train.py except that an episode may carry label_start
(episodes.json, merge_data.py): query points before it get no loss (their frames still run through the GRU as
history). The hand-over episodes use label_start = the hand-over tick; the paper's 664 episodes have 0, i.e. train.py's
behaviour.

The paper head's recipe (../../scenes/vla_head/train_head.py + the round-2 configuration.json) where it applies:
- 16 episodes per step, scene-balanced (slot j of step s draws an episode of scenes[(s*16+j) % 10]);
- whole episodes as GRU sequences from a zero state, one query every 4 frames; the first query frame is drawn from
  0-3 per episode draw (the paper used 0), so every frame is a query point over training;
- targets: the paper's encoding of the next 8 executed joint targets; proprio augmentation with target projection
  (probability 0.75, AR(0.8) noise, std 0.005 rad), copied from the paper's adapter;
- AdamW lr 3e-4 (image encoders 1e-4), weight decay 1e-4, warm-up 250 steps, cosine to 0.1, gradient clip 1.0;
- 24,000 steps by default (the runs used --steps 8000); only the final checkpoint is used (no held-out selection).
V1 loss = the paper's (motion-weighted L1 + 0.1 MSE, arm weight 5, temporal 0.25, query overlap 0.1).
V2 loss = noise-prediction MSE (DDPM, 100 steps) with the same arm/finger and motion weights.
Images: random 90 %-area crop + colour jitter per image on the GPU; encoders under bf16 autocast, checkpointed in
chunks (activation memory stays small on shared cards).

    $OPENVLA_OFT_PYTHON train_handover.py --data $V/handover/data_merged --kind V1 --seed 0 --gpu 0 --steps 8000 \
        --out $V/runs/handover_V1_s0
"""

import argparse
import hashlib
import json
import math
import queue
import random
import threading
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

import visuomotor_policy as P

HERE = Path(__file__).resolve().parent
AUG = dict(proprio_augmentation_probability=0.75, proprio_noise_correlation=0.8, proprio_noise_std_rad=0.005)
MOTION_GAIN, MOTION_SCALE, TEMPORAL, OVERLAP = 4.0, 0.01, 0.25, 0.1


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--kind", required=True, choices=P.KINDS)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--steps", type=int, default=24000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr_enc", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=250)
    p.add_argument("--weights", default=str(HERE / "weights/resnet18-f37072fd.pth"))
    p.add_argument("--enc_chunk", type=int, default=1024)
    p.add_argument("--save_every", type=int, default=4000)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--max_episodes_per_scene", type=int, default=0, help="code-path check only")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    torch.cuda.set_device(a.gpu)
    dev = torch.device("cuda", a.gpu)
    data = Path(a.data)
    meta = json.load(open(data / "meta.json"))
    eps = json.load(open(data / "episodes.json"))
    proprio = np.load(data / "proprio.npy")
    action = np.load(data / "action.npy")
    n = meta["frames"]
    images = np.memmap(data / "images_u8_N2_120_160_3.bin", np.uint8, "r", shape=(n, 2, P.H, P.W, 3))
    scales = np.asarray(meta["horizon_arm_scale_rad"], np.float32)
    scenes = meta["scenes"]
    groups = {}
    for e, t in enumerate(eps):
        groups.setdefault(t["scene"], []).append(e)
    if a.max_episodes_per_scene:
        groups = {s: g[: a.max_episodes_per_scene] for s, g in groups.items()}
    acfg = dict(AUG, augmentation_seed=167031 + 1000003 * a.seed)

    model = P.Policy(a.kind, len(scenes), meta["proprio_mean"], meta["proprio_std"], a.weights).to(dev)
    enc_params = list(model.enc.parameters())
    enc_ids = {id(q) for q in enc_params}
    other = [q for q in model.parameters() if id(q) not in enc_ids]
    opt = torch.optim.AdamW(
        [dict(params=enc_params, lr=a.lr_enc, base=a.lr_enc), dict(params=other, lr=a.lr, base=a.lr)],
        weight_decay=a.weight_decay,
    )
    torch.save(model.state_dict(), out / "ckpt_initial.pt")
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    weights = torch.tensor([5.0] * 7 + [1.0, 1.0], device=dev)
    scale_t = torch.tensor(scales, device=dev)[None, None, :, None]

    pick = random.Random(a.seed)

    def make_batch(step):
        jobs = [pick.choice(groups[scenes[(step * a.batch + j) % len(scenes)]]) for j in range(a.batch)]
        offs = np.random.default_rng([a.seed, step]).integers(0, P.EXECUTE_PREFIX, a.batch)
        per = []
        for e, o in zip(jobs, offs):
            st, L = eps[e]["start"], eps[e]["length"]
            per.append(
                (st, L, np.arange(o, L, P.EXECUTE_PREFIX), eps[e]["scene_idx"], int(eps[e].get("label_start", 0)))
            )
        T = max(len(i) for _, _, i, _, _ in per)
        q = np.zeros((a.batch, T, 9), np.float32)
        tgt = np.zeros((a.batch, T, P.CHUNK, 9), np.float32)
        val = np.zeros((a.batch, T, P.CHUNK), np.float32)
        qmask = np.zeros((a.batch, T), bool)
        sc = np.zeros((a.batch, T), np.int64)
        gl = []
        for j, (st, L, idx, s, ls) in enumerate(per):
            K = len(idx)
            g = st + idx
            kk = idx[:, None] + np.arange(P.CHUNK)[None]
            q[j, :K] = proprio[g]
            tgt[j, :K] = P.encode_batch(action[st + np.minimum(kk, L - 1)], proprio[g], scales)
            val[j, :K] = (kk < L) & (idx[:, None] >= ls)
            qmask[j, :K] = True
            sc[j, :K] = s
            gl.append(g)
        g = np.concatenate(gl)
        motion = np.abs(tgt[:, :, 0, :7] * scales[0]).max(-1)
        aq, at, aug = P.augment_proprio_and_targets(q, tgt, val, acfg, step, scales)
        return dict(
            img=np.asarray(images[g]),
            q=aq.astype(np.float32),
            tgt=at.astype(np.float32),
            val=val,
            qmask=qmask,
            sc=sc[qmask],
            motion=motion,
            aug=aug,
            episodes=[eps[e]["job"] for e in jobs],
            T=T,
        )

    qu = queue.Queue(maxsize=3)

    def producer():
        for s in range(a.steps):
            qu.put(make_batch(s))

    threading.Thread(target=producer, daemon=True).start()

    log = open(out / "train_log.jsonl", "a")
    t0 = time.time()
    run = {}
    peak = 0
    for step in range(a.steps):
        tick = time.time()
        b = qu.get()
        wait = time.time() - tick
        model.train()
        u8 = torch.from_numpy(b["img"]).to(dev, non_blocking=True)
        x_ws, x_wr = P.to_input(u8[:, 0], True, gen), P.to_input(u8[:, 1], True, gen)
        fs = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for c, x in ((0, x_ws), (1, x_wr)):
                fs.append(
                    torch.cat(
                        [
                            checkpoint(model.enc[c], x[i : i + a.enc_chunk], use_reentrant=False)
                            for i in range(0, x.shape[0], a.enc_chunk)
                        ]
                    ).float()
                )
        qmask = torch.from_numpy(b["qmask"]).to(dev)
        flat = torch.cat([fs[0], fs[1], model.scene(torch.from_numpy(b["sc"]).to(dev))], -1)
        feats = torch.zeros(*qmask.shape, P.FEAT, device=dev)
        feats[qmask] = flat
        qt = torch.from_numpy(b["q"]).to(dev)
        tt = torch.from_numpy(b["tgt"]).to(dev)
        valid = torch.from_numpy(b["val"][..., None]).to(dev)
        mw = torch.from_numpy(
            (1.0 + MOTION_GAIN * np.minimum(b["motion"] / MOTION_SCALE, 1.0))[:, :, None, None].astype(np.float32)
        ).to(dev)
        weighted = valid * mw
        if a.kind == "V1":
            pred, _ = model.head(feats, qt)
            error = pred - tt
            loss = ((error.abs() + 0.1 * error.square()) * weights * weighted).sum() / (weighted.sum() * weights.sum())
            pv = weighted[:, :, 1:] * valid[:, :, :-1]
            de = (pred[:, :, 1:] - pred[:, :, :-1]) - (tt[:, :, 1:] - tt[:, :, :-1])
            temporal = ((de.abs() + 0.1 * de.square()) * weights * pv).sum() / (pv.sum() * weights.sum()).clamp_min(1.0)
            absolute = qt[:, :, :7][:, :, None, :] + pred[:, :, :, :7] * scale_t
            desired = qt[:, :, :7][:, :, None, :] + tt[:, :, :, :7] * scale_t
            ov = valid[:, :-1, 4:] * valid[:, 1:, :4]
            difference = (absolute[:, :-1, 4:] - absolute[:, 1:, :4]) - (desired[:, :-1, 4:] - desired[:, 1:, :4])
            overlap = (difference.abs() * ov).sum() / (ov.sum() * 7).clamp_min(1.0)
            total = loss + TEMPORAL * temporal + OVERLAP * overlap
            terms = dict(action_loss=loss, temporal_loss=temporal, overlap_loss_rad=overlap)
            arm_mae = (error[:, :, :, :7].abs() * scale_t * valid).sum() / (valid.sum() * 7)
            terms["arm_delta_mae_rad"] = arm_mae
        else:
            cond, _ = model.trunk(feats, qt)
            c = cond[qmask]
            x0 = tt[qmask].reshape(-1, P.CHUNK * 9)
            M = x0.shape[0]
            t = torch.randint(0, P.T_DIFF, (M,), device=dev, generator=gen)
            noise = torch.randn(M, P.CHUNK * 9, device=dev, generator=gen)
            ab = model.ab[t][:, None]
            eh = model.den(ab.sqrt() * x0 + (1 - ab).sqrt() * noise, t, c)
            wq = weighted[qmask]  # (M, 8, 1)
            w = (wq * weights).reshape(M, -1)
            total = ((eh - noise).square() * w).sum() / (wq.sum() * weights.sum())
            terms = dict(diffusion_loss=total)
        if not torch.isfinite(total):
            raise RuntimeError("nonfinite_training_loss")
        opt.zero_grad(set_to_none=True)
        total.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        factor = min(1.0, (step + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        for g in opt.param_groups:
            g["lr"] = g["base"] * factor
        opt.step()
        for k, v in dict(terms, loss=total, grad_norm=gn).items():
            run[k] = run.get(k, 0.0) + float(v)
        run["s"] = run.get("s", 0.0) + time.time() - tick
        run["wait"] = run.get("wait", 0.0) + wait
        run["images"] = run.get("images", 0) + 2 * b["img"].shape[0]
        if (step + 1) % a.log_every == 0 or step == 0:
            k = 1 if step == 0 else a.log_every
            peak = max(peak, torch.cuda.max_memory_allocated(dev))
            rec = dict(
                step=step + 1,
                **{x: v / k for x, v in run.items()},
                lr=opt.param_groups[1]["lr"],
                peak_alloc_gb=round(peak / 2**30, 2),
                elapsed_s=round(time.time() - t0, 1),
                aug=b["aug"],
            )
            log.write(json.dumps(rec) + "\n")
            log.flush()
            run = {}
        if a.kind == "V2" and (step + 1) % 1000 == 0:
            with torch.no_grad():
                model.eval()
                sel = c[:256]
                pr = model.ddim(sel, torch.Generator(device=dev).manual_seed(0))
                mae = ((pr - x0[:256]).abs().reshape(-1, P.CHUNK, 9)[:, :, :7] * scale_t[0, 0]).mean()
                log.write(json.dumps(dict(step=step + 1, ddim_arm_mae_rad=float(mae))) + "\n")
        if (step + 1) % a.save_every == 0 and step + 1 < a.steps:
            torch.save(model.state_dict(), out / f"ckpt_step_{step + 1:06d}.pt")
    final = out / "ckpt_final.pt"
    torch.save(model.state_dict(), final)
    peak = max(peak, torch.cuda.max_memory_allocated(dev))
    man = dict(
        kind=a.kind,
        seed=a.seed,
        steps=a.steps,
        batch_episodes=a.batch,
        lr=a.lr,
        lr_enc=a.lr_enc,
        weight_decay=a.weight_decay,
        warmup=a.warmup,
        final_checkpoint=str(final.resolve()),
        final_sha256=sha_file(final),
        initial_sha256=sha_file(out / "ckpt_initial.pt"),
        data=str(data.resolve()),
        data_meta_sha256=sha_file(data / "meta.json"),
        scenes=scenes,
        instruction_to_scene=meta["instruction_to_scene"],
        horizon_arm_scale_rad=meta["horizon_arm_scale_rad"],
        proprio_mean=meta["proprio_mean"],
        proprio_std=meta["proprio_std"],
        resnet18_weights=a.weights,
        resnet18_weights_sha256=sha_file(a.weights),
        code_sha256=dict(train=sha_file(__file__), policy=sha_file(P.__file__)),
        train_s=round(time.time() - t0, 1),
        peak_alloc_gb=round(peak / 2**30, 2),
        gpu=torch.cuda.get_device_name(dev),
        torch=torch.__version__,
        heldout_used=False,
        fixed_final_checkpoint=True,
    )
    (out / "checkpoint_manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(dict(event="done", train_s=man["train_s"], peak_alloc_gb=man["peak_alloc_gb"])), flush=True)


if __name__ == "__main__":
    main()
