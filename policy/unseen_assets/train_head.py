"""Train one recurrent head on a subset of the cached episodes: the recipe of policy/scenes/vla_head/train_head.py, unchanged
in architecture, loss, optimiser and augmentation. Additions: --episodes (JSON list of episode_job paths forming this head's
training set), proprio statistics computed on that set, and sampling balanced over assets (tasks). The asset order is shuffled
once (random.Random(seed + training seed + 7919)) before the round-robin, so that a batch of 16 consecutive assets mixes task
types (name-sorted assets door_*, drawer_*, push_* would otherwise give blocks of one type); with one asset (every held-out-object
head) the shuffle changes nothing. Nothing is selected on held-out data.
usage: train_head.py --config CFG --features DIR --dataset DIR --episodes LIST --output DIR --gpu G [--steps N] [--seed S]
"""

import argparse, json, math, random, sys, time, hashlib
from pathlib import Path
import numpy as np, torch
from safetensors.torch import load_file, save_file

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
p.add_argument("--features", required=True)
p.add_argument("--dataset", required=True)
p.add_argument("--episodes", required=True)
p.add_argument("--output", required=True)
p.add_argument("--gpu", type=int, default=0)
p.add_argument("--steps", type=int, default=0)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
cfg = json.load(open(a.config))
sys.path.insert(0, cfg["tools_dir"])
import exp3_oft_feedback_adapter_v0_167 as adapter
import exp3_oft_precision_adapter_v0_164 as p164


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


man = json.load(open(Path(a.dataset) / "manifest.json"))
out = Path(a.output)
out.mkdir(parents=True, exist_ok=False)
SCALES = tuple(man["horizon_arm_scale_rad"])
adapter.HORIZON_ARM_SCALE = SCALES
p164.HORIZON_ARM_SCALE = SCALES
wanted = set(json.load(open(a.episodes)))
records = []
for m in sorted(Path(a.features).glob("shard_*_manifest.json")):
    records += [r for r in json.load(open(m))["records"] if r["episode_job"] in wanted]
missing = wanted - {r["episode_job"] for r in records}
if missing:
    raise SystemExit("episodes_without_features:%d e.g. %s" % (len(missing), sorted(missing)[0]))
max_steps = a.steps or cfg["max_steps"]
torch.cuda.set_device(a.gpu)
torch.manual_seed(cfg["adapter_initialization_seed"] + a.seed)
rng = random.Random(cfg["seed"] + a.seed)
torch.set_num_threads(4)
start = time.time()
groups = {}
loaded = {}
for r in records:
    with np.load(r["path"]) as x:
        loaded[r["episode_job"]] = {k: x[k].copy() for k in ["features", "proprio", "targets", "valid"]}
    groups.setdefault(r["scene"], []).append(r["episode_job"])
Q = np.concatenate([d["proprio"] for d in loaded.values()])
mean = Q.mean(0).tolist()
std = np.maximum(Q.std(0), np.array([0.1] * 7 + [0.01, 0.01])).tolist()
model = adapter.RecurrentHead(cfg["feature_dim"], cfg["memory_width"], mean, std).cuda()
initial = out / "adapter_initial.safetensors"
save_file({k: v.cpu().contiguous() for k, v in model.state_dict().items()}, str(initial))
opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
scenes = sorted(groups)
random.Random(cfg["seed"] + a.seed + 7919).shuffle(scenes)
print(
    json.dumps(dict(assets=len(scenes), episodes=len(loaded), per_asset={s: len(groups[s]) for s in scenes[:8]})),
    flush=True,
)
weights = torch.tensor([5.0] * 7 + [1.0, 1.0], device="cuda")
scales = torch.tensor(SCALES, device="cuda")[None, None, :, None]
peak = 0
acfg = dict(cfg, **{"augmentation_seed": cfg["augmentation_seed"] + a.seed})
for step in range(max_steps):
    jobs = [rng.choice(groups[scenes[(step * cfg["batch_size"] + j) % len(scenes)]]) for j in range(cfg["batch_size"])]
    n = max(len(loaded[j]["features"]) for j in jobs)
    b = len(jobs)
    feat = np.zeros((b, n, cfg["feature_dim"]), np.float32)
    q = np.zeros((b, n, 9), np.float32)
    target = np.zeros((b, n, 8, 9), np.float32)
    mask = np.zeros((b, n, 8), np.float32)
    for j, job in enumerate(jobs):
        d = loaded[job]
        t = len(d["features"])
        feat[j, :t] = d["features"]
        q[j, :t] = d["proprio"]
        target[j, :t] = d["targets"]
        mask[j, :t] = d["valid"]
    augmented, targets, aug = adapter.augment_proprio_and_targets(q, target, mask, acfg, step)
    motion = np.abs(target[:, :, 0, :7] * SCALES[0]).max(-1)
    motion_weight = 1.0 + cfg["motion_loss_gain"] * np.minimum(motion / cfg["motion_loss_scale_rad"], 1.0)
    ft = torch.from_numpy(feat).cuda()
    qt = torch.from_numpy(augmented).cuda()
    tt = torch.from_numpy(targets).cuda()
    valid = torch.from_numpy(mask[:, :, :, None]).cuda()
    mw = torch.from_numpy(motion_weight[:, :, None, None]).cuda()
    weighted = valid * mw
    opt.zero_grad(set_to_none=True)
    pred, _ = model(ft, qt)
    error = pred - tt
    loss = ((error.abs() + 0.1 * error.square()) * weights * weighted).sum() / (weighted.sum() * weights.sum())
    pv = weighted[:, :, 1:] * valid[:, :, :-1]
    de = (pred[:, :, 1:] - pred[:, :, :-1]) - (tt[:, :, 1:] - tt[:, :, :-1])
    temporal = ((de.abs() + 0.1 * de.square()) * weights * pv).sum() / (pv.sum() * weights.sum()).clamp_min(1.0)
    absolute = qt[:, :, :7][:, :, None, :] + pred[:, :, :, :7] * scales
    desired = qt[:, :, :7][:, :, None, :] + tt[:, :, :, :7] * scales
    ov = valid[:, :-1, 4:] * valid[:, 1:, :4]
    difference = (absolute[:, :-1, 4:] - absolute[:, 1:, :4]) - (desired[:, :-1, 4:] - desired[:, 1:, :4])
    overlap = (difference.abs() * ov).sum() / (ov.sum() * 7).clamp_min(1.0)
    total = loss + cfg["temporal_consistency_lambda"] * temporal + cfg["query_overlap_lambda"] * overlap
    if not torch.isfinite(total):
        raise RuntimeError("nonfinite_training_loss")
    total.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    factor = min(1.0, (step + 1) / cfg["warmup_steps"]) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / max_steps)))
    for g in opt.param_groups:
        g["lr"] = cfg["learning_rate"] * factor
    opt.step()
    if (step + 1) % 500 == 0 or step == 0:
        peak = max(peak, torch.cuda.max_memory_allocated())
        arm_mae = (error[:, :, :, :7].abs() * scales * valid).sum() / (valid.sum() * 7)
        print(
            json.dumps(
                dict(
                    step=step + 1,
                    loss=round(float(total), 5),
                    action_loss=round(float(loss), 5),
                    arm_delta_mae_rad=round(float(arm_mae), 5),
                    grad_norm=round(float(norm), 3),
                    s=round(time.time() - start, 1),
                )
            ),
            flush=True,
        )
final = out / "adapter_final.safetensors"
save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(final))
if sha(initial) == sha(final):
    raise RuntimeError("checkpoint_not_trained")
(out / "checkpoint_manifest.json").write_text(
    json.dumps(
        dict(
            base_checkpoint=cfg["base_checkpoint"],
            initial_adapter=str(initial.resolve()),
            final_adapter=str(final.resolve()),
            completed_steps=max_steps,
            horizon_arm_scale_rad=list(SCALES),
            proprio_mean=mean,
            proprio_std=std,
            dataset_manifest_sha256=sha(Path(a.dataset) / "manifest.json"),
            config_sha256=sha(a.config),
            episodes_file=a.episodes,
            seed=a.seed,
            assets=len(scenes),
            episodes=len(loaded),
            per_asset={s: len(groups[s]) for s in scenes},
            runtime_s=round(time.time() - start, 1),
            peak_memory_bytes=peak,
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            heldout_used=False,
            fixed_final_checkpoint=True,
        ),
        indent=1,
    )
)
print("training done", round(time.time() - start, 1), "s")
