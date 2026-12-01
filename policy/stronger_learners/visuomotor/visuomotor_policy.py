"""Visuomotor policy with a trainable image encoder for the ten composed scenes.

Inputs per query: the workspace crop and the wrist image the paper's head saw (320x240 PNG from the runner, resized to
160x120 with the same PIL call as build_dataset.py), the nine measured joint positions, and the scene index (one
learned embedding per scene). No language model; the instruction string is only used to look the scene up.
Output: eight future 9-D joint targets in the paper's encoding (arm: target minus chunk-start joints over the frozen
per-horizon scales; fingers: width/0.04*2-1); the unchanged runner executes the first four.

V1: two ResNet-18 trunks (ImageNet init, BatchNorm -> GroupNorm, 64-keypoint spatial softmax) + scene embedding, feeding
    the paper's RecurrentHead (exp3_oft_feedback_adapter_v0_167, copied unchanged) trained with the paper's loss.
V2: the same encoders and recurrent trunk (RecurrentHead without its output layer); the output is a conditional
    diffusion head (DDPM, 100 steps, squared-cosine schedule; DDIM 10 steps at test with a fixed noise seed per query).
"""

import io
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

W, H = 160, 120  # stored image size
CW, CH = 152, 114  # crop: 90 % of the area (side x sqrt(0.9)); random in training, centred at test
CHUNK, EXECUTE_PREFIX, FINGER_MAX = 8, 4, 0.04
KP, SCENE_DIM, WIDTH = 64, 32, 512
FEAT = 2 * 2 * KP + SCENE_DIM  # two cameras x 64 keypoints x (x, y) + scene embedding
T_DIFF, T_DDIM = 100, 10
KINDS = ("V1", "V2")


# ---------------------------------------------------------------- data contract
def small(raw):
    """320x240 PNG bytes -> uint8 (120, 160, 3); identical to build_dataset.small."""
    with Image.open(io.BytesIO(raw)) as im:
        im = im.convert("RGB")
        if im.size != (320, 240):
            raise ValueError("image_contract_changed")
        return np.asarray(im.resize((W, H), Image.BILINEAR), np.uint8)


def encode_batch(acts, q, scales):
    """acts (K, 8, 9) executed joint targets, q (K, 9) chunk-start proprio -> (K, 8, 9) in [-1, 1].
    The paper's encoding (vla/cache_features.py); the envelope factor is 1 inside the scales (the dataset scales are the
    observed maxima), so it only guards rounding."""
    delta = acts[..., :7] - q[:, None, :7]
    factor = np.maximum(1.0, np.abs(delta).max(-1, keepdims=True) / scales[None, :, None])
    return np.concatenate([delta / (scales[None, :, None] * factor), acts[..., 7:] / FINGER_MAX * 2 - 1], -1).astype(
        np.float32
    )


def decode(pred, q, scales):
    """(8, 9) normalized prediction -> (8, 9) joint targets, as the paper's serve_policy.py."""
    pred = np.clip(np.asarray(pred, np.float32), -1, 1)
    return np.concatenate([q[None, :7] + pred[:, :7] * scales[:, None], (pred[:, 7:] + 1) * 0.5 * FINGER_MAX], -1)


def augment_proprio_and_targets(proprio, encoded, valid, cfg, step, scales):
    """Copied from the paper's exp3_oft_feedback_adapter_v0_167 (HORIZON_ARM_SCALE = the dataset scales, as train_head.py
    sets it). Independent sensor/state noise; targets remain teacher desired positions, projected into the envelope."""
    rng = np.random.default_rng(cfg["augmentation_seed"] + step)
    q = np.asarray(proprio, np.float32)
    target = np.asarray(encoded, np.float32)
    mask = np.asarray(valid) > 0
    noise = np.zeros_like(q)
    selected = rng.random(len(q)) < cfg["proprio_augmentation_probability"]
    rho = cfg["proprio_noise_correlation"]
    for t in range(q.shape[1]):
        previous = noise[:, t - 1, :7] if t else np.zeros((len(q), 7))
        noise[:, t, :7] = rho * previous + cfg["proprio_noise_std_rad"] * np.sqrt(1 - rho * rho) * rng.standard_normal(
            (len(q), 7)
        )
    noise *= selected[:, None, None]
    noise *= mask.any(axis=2).astype(np.float32)[:, :, None]
    augmented = q + noise
    scale = np.asarray(scales, np.float32)[None, None, :, None]
    desired = q[:, :, None, :7] + target[:, :, :, :7] * scale
    delta = desired - augmented[:, :, None, :7]
    ratio = np.abs(delta).max(axis=-1, keepdims=True) / scale
    factor = np.maximum(1.0, ratio)
    repaired = np.concatenate([delta / factor / scale, target[:, :, :, 7:]], -1)
    projected = (factor[..., 0] > 1.000001) & mask
    return (
        augmented,
        repaired,
        dict(
            augmented_sequences=int(selected.sum()),
            projected_targets=int(projected.sum()),
            valid_targets=int(mask.sum()),
            maximum_added_proprio_noise_rad=float(np.abs(noise[:, :, :7]).max()),
        ),
    )


# ---------------------------------------------------------------- images on the GPU
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def _gray(x):
    return (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)


def _hue_shift(x, shift):
    """x (N, 3, h, w) in [0, 1]; shift (N,) in turns."""
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    maxc, _ = x.max(1)
    minc, _ = x.min(1)
    delta = maxc - minc
    d = delta.clamp_min(1e-8)
    s = torch.where(maxc > 0, delta / maxc.clamp_min(1e-8), torch.zeros_like(maxc))
    rc, gc, bc = (maxc - r) / d, (maxc - g) / d, (maxc - b) / d
    h = torch.where(r == maxc, bc - gc, torch.where(g == maxc, 2.0 + rc - bc, 4.0 + gc - rc))
    h = torch.where(delta > 0, (h / 6.0) % 1.0, torch.zeros_like(h))
    h = (h + shift[:, None, None]) % 1.0
    v = maxc
    i = torch.floor(h * 6.0)
    f = h * 6.0 - i
    i = i.long() % 6
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    rr = torch.stack([v, q, p, p, t, v], 1).gather(1, i[:, None]).squeeze(1)
    gg = torch.stack([t, v, v, q, p, p], 1).gather(1, i[:, None]).squeeze(1)
    bb = torch.stack([p, p, t, v, v, q], 1).gather(1, i[:, None]).squeeze(1)
    return torch.stack([rr, gg, bb], 1)


def to_input(u8, train, gen=None):
    """u8 (N, 120, 160, 3) uint8 on the device -> (N, 3, 114, 152) normalized float.
    Training: random 90 %-area crop and colour jitter per image (brightness 0.2, contrast and saturation [0.8, 1.2],
    hue 0.05, the OFT ranges as for the LoRA learner). Test: centred crop."""
    N, dev = u8.shape[0], u8.device
    if train:
        ox = torch.randint(0, W - CW + 1, (N,), device=dev, generator=gen)
        oy = torch.randint(0, H - CH + 1, (N,), device=dev, generator=gen)
    else:
        ox = torch.full((N,), (W - CW) // 2, device=dev, dtype=torch.long)
        oy = torch.full((N,), (H - CH) // 2, device=dev, dtype=torch.long)
    rows = oy[:, None] + torch.arange(CH, device=dev)[None]
    cols = ox[:, None] + torch.arange(CW, device=dev)[None]
    n = torch.arange(N, device=dev)[:, None, None]
    x = u8[n, rows[:, :, None], cols[:, None, :]]  # (N, CH, CW, 3)
    x = x.permute(0, 3, 1, 2).float() / 255.0
    if train:

        def u(lo, hi):
            return lo + (hi - lo) * torch.rand(N, 1, 1, 1, device=dev, generator=gen)

        x = (x * u(0.8, 1.2)).clamp(0, 1)
        m = _gray(x).mean((1, 2, 3), keepdim=True)
        x = ((x - m) * u(0.8, 1.2) + m).clamp(0, 1)
        g = _gray(x)
        x = ((x - g) * u(0.8, 1.2) + g).clamp(0, 1)
        x = _hue_shift(x, (torch.rand(N, device=dev, generator=gen) - 0.5) * 0.1).clamp(0, 1)
    mean = torch.tensor(_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(_STD, device=dev).view(1, 3, 1, 1)
    return (x - mean) / std


# ---------------------------------------------------------------- networks
class SpatialSoftmax(nn.Module):
    def __init__(self, c_in, n_kp):
        super().__init__()
        self.conv = nn.Conv2d(c_in, n_kp, 1)

    def forward(self, x):
        x = self.conv(x)
        B, K, h, w = x.shape
        p = F.softmax(x.reshape(B, K, h * w).float(), -1)
        gy, gx = torch.meshgrid(
            torch.linspace(-1, 1, h, device=x.device), torch.linspace(-1, 1, w, device=x.device), indexing="ij"
        )
        return torch.cat([(p * gx.reshape(1, 1, -1)).sum(-1), (p * gy.reshape(1, 1, -1)).sum(-1)], -1)


def resnet18_gn(weights=None):
    import torchvision

    m = torchvision.models.resnet18(weights=None)
    if weights:
        m.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))

    def swap(mod):
        for name, ch in mod.named_children():
            if isinstance(ch, nn.BatchNorm2d):
                setattr(mod, name, nn.GroupNorm(ch.num_features // 16, ch.num_features))
            else:
                swap(ch)

    swap(m)
    return nn.Sequential(*list(m.children())[:-2])


class Encoder(nn.Module):
    def __init__(self, weights=None):
        super().__init__()
        self.trunk = resnet18_gn(weights)
        self.kp = SpatialSoftmax(512, KP)

    def forward(self, x):
        return self.kp(self.trunk(x))


class RecurrentHead(nn.Module):
    """Copied unchanged from the paper's exp3_oft_feedback_adapter_v0_167 (hidden = feature width)."""

    def __init__(self, hidden=4096, width=512, proprio_mean=None, proprio_std=None):
        super().__init__()
        self.register_buffer(
            "proprio_mean", torch.tensor(proprio_mean if proprio_mean is not None else [0.0] * 9, dtype=torch.float32)
        )
        self.register_buffer(
            "proprio_std", torch.tensor(proprio_std if proprio_std is not None else [1.0] * 9, dtype=torch.float32)
        )
        self.vision_language = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width), nn.GELU())
        self.proprio = nn.Sequential(nn.Linear(9, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU())
        self.memory = nn.GRU(width + 128, width, num_layers=2, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(width + 128), nn.Linear(width + 128, width), nn.GELU(), nn.Linear(width, CHUNK * 9)
        )

    def forward(self, features, proprio, memory=None):
        robot = self.proprio((proprio.float() - self.proprio_mean) / self.proprio_std)
        x = torch.cat([self.vision_language(features.float()), robot], -1)
        y, memory = self.memory(x, memory)
        return torch.tanh(self.head(torch.cat([y, robot], -1))).reshape(*y.shape[:2], CHUNK, 9), memory


class Trunk(nn.Module):
    """RecurrentHead without its output layer (same modules): returns the 640-d input of the output layer."""

    def __init__(self, hidden, width, proprio_mean, proprio_std):
        super().__init__()
        self.register_buffer("proprio_mean", torch.tensor(proprio_mean, dtype=torch.float32))
        self.register_buffer("proprio_std", torch.tensor(proprio_std, dtype=torch.float32))
        self.vision_language = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width), nn.GELU())
        self.proprio = nn.Sequential(nn.Linear(9, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU())
        self.memory = nn.GRU(width + 128, width, num_layers=2, batch_first=True)

    def forward(self, features, proprio, memory=None):
        robot = self.proprio((proprio.float() - self.proprio_mean) / self.proprio_std)
        x = torch.cat([self.vision_language(features.float()), robot], -1)
        y, memory = self.memory(x, memory)
        return torch.cat([y, robot], -1), memory


def alphas_bar(T=T_DIFF, s=0.008):
    t = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    betas = (1 - ab[1:] / ab[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - betas, 0).float()


class Denoiser(nn.Module):
    def __init__(self, cond, width=1024, blocks=3, dim=CHUNK * 9):
        super().__init__()
        self.temb = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256))
        self.inp = nn.Linear(dim + 256 + cond, width)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
                for _ in range(blocks)
            ]
        )
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim))

    def forward(self, x, t, c):
        freqs = torch.exp(-math.log(10000.0) * torch.arange(64, device=x.device, dtype=torch.float32) / 64)
        e = t.float()[:, None] * freqs[None]
        h = self.inp(torch.cat([x, self.temb(torch.cat([e.sin(), e.cos()], -1)), c], -1))
        for blk in self.blocks:
            h = h + blk(h)
        return self.out(h)


class Policy(nn.Module):
    def __init__(self, kind, n_scenes, proprio_mean, proprio_std, weights=None):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        self.enc = nn.ModuleList([Encoder(weights), Encoder(weights)])
        self.scene = nn.Embedding(n_scenes, SCENE_DIM)
        if kind == "V1":
            self.head = RecurrentHead(FEAT, WIDTH, proprio_mean, proprio_std)
        else:
            self.trunk = Trunk(FEAT, WIDTH, proprio_mean, proprio_std)
            self.den = Denoiser(WIDTH + 128)
            self.register_buffer("ab", alphas_bar())

    def features(self, x_ws, x_wr, scene_idx):
        return torch.cat([self.enc[0](x_ws).float(), self.enc[1](x_wr).float(), self.scene(scene_idx)], -1)

    def step(self, feats, proprio, memory=None, gen=None):
        """feats (B, T, FEAT), proprio (B, T, 9) -> normalized chunks (B, T, 8, 9), memory."""
        if self.kind == "V1":
            return self.head(feats, proprio, memory)
        cond, memory = self.trunk(feats, proprio, memory)
        B, T = cond.shape[:2]
        return self.ddim(cond.reshape(B * T, -1), gen).reshape(B, T, CHUNK, 9), memory

    @torch.no_grad()
    def ddim(self, c, gen=None):
        N = c.shape[0]
        x = torch.randn(N, CHUNK * 9, device=c.device, generator=gen)
        ts = torch.linspace(T_DIFF - 1, 0, T_DDIM).round().long().tolist()
        for k, t in enumerate(ts):
            ab_t = self.ab[t]
            ab_prev = self.ab[ts[k + 1]] if k + 1 < len(ts) else torch.ones((), device=c.device)
            eps = self.den(x, torch.full((N,), t, device=c.device, dtype=torch.long), c)
            x0 = ((x - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()).clamp(-1, 1)
            eps = (x - ab_t.sqrt() * x0) / (1 - ab_t).sqrt()
            x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
        return x.clamp(-1, 1)
