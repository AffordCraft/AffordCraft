"""Shared pieces of the LoRA learner (LoRA fine-tuning of the paper's OpenVLA-OFT backbone):
model construction on top of the paper's sha-checked checkpoint loader, the OFT parallel-decoding
token layout (prompt, 56 empty action tokens, stop token; the 56 action-token states feed the L1 head),
image transforms and the paper's action encoding."""

import math

import numpy as np
import torch
from PIL import Image, ImageEnhance

FINGER_MAX = 0.04
CHUNK = 8
CROP_SIDE = math.sqrt(0.9)  # OFT recipe: random crop of 90 % of the image area in training, centre crop at test time


def build(cfg, device, lora_rank=32, grad_ckpt=False, lora_dir=None):
    """cfg: the round-2 configuration (base checkpoint, inventory, official source). Returns
    (peft_model, vla, action_head, proprio_projector, processor, adapter)."""
    import exp3_oft_recurrent_adapter_v0_166 as adapter  # the paper's loader: checks every checkpoint/source sha256

    base, processor = adapter.build_features(cfg, device)
    from peft import LoraConfig, PeftModel, get_peft_model
    from prismatic.models.action_heads import L1RegressionActionHead
    from prismatic.models.projectors import ProprioProjector
    from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK

    if (ACTION_DIM, NUM_ACTIONS_CHUNK) != (7, CHUNK):
        raise ValueError("native_latent_shape_changed")
    base.vision_backbone.set_num_images_in_input(2)  # workspace crop + wrist, one forward pass (OFT LIBERO layout)
    if lora_dir:
        model = PeftModel.from_pretrained(base, lora_dir, is_trainable=False)
    else:
        lcfg = LoraConfig(
            r=lora_rank,
            lora_alpha=min(lora_rank, 16),
            lora_dropout=0.0,
            target_modules="all-linear",
            init_lora_weights="gaussian",
        )
        model = get_peft_model(base, lcfg)
    vla = model.base_model.model
    if grad_ckpt:
        vla.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # 56 action-token states (8 chunk steps x 7 tokens) -> 8 x 9 (7 arm + 2 finger) with the official head
    head = L1RegressionActionHead(input_dim=4096, hidden_dim=4096, action_dim=9).to(device)
    proj = ProprioProjector(llm_dim=4096, proprio_dim=9).to(device)
    return model, vla, head, proj, processor, adapter


def prompt_ids(processor, adapter, instruction):
    ids = processor.tokenizer(adapter.prompt(instruction)).input_ids
    if ids[-1] != 29871:  # same trailing token as OFT predict_action and the paper's feature extraction
        ids = ids + [29871]
    return ids


def sequence(prompt):
    from prismatic.vla.constants import ACTION_DIM, ACTION_TOKEN_BEGIN_IDX, IGNORE_INDEX, NUM_ACTIONS_CHUNK, STOP_INDEX

    n = ACTION_DIM * NUM_ACTIONS_CHUNK
    ids = list(prompt) + [1] * n + [STOP_INDEX]
    labels = [IGNORE_INDEX] * len(prompt) + [ACTION_TOKEN_BEGIN_IDX + 1] * n + [STOP_INDEX]
    return ids, labels


def collate_tokens(seqs, pad_id):
    from prismatic.vla.constants import IGNORE_INDEX

    L = max(len(s) for s, _ in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    labels = torch.full((len(seqs), L), IGNORE_INDEX, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, (s, lab) in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        labels[i, : len(lab)] = torch.tensor(lab)
        mask[i, : len(s)] = 1
    return ids, mask, labels


def action_states(vla, proj, ids, mask, labels, pixel_values, proprio_n):
    """Last-layer states of the 56 action tokens (B, 56, 4096), as in OFT's L1-regression training pass."""
    from prismatic.training.train_utils import get_current_action_mask, get_next_actions_mask
    from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK

    emb = vla.get_input_embeddings()(ids)
    all_actions = vla._process_action_masks(labels)
    vision = vla._process_vision_features(pixel_values, None, False)
    pf = proj(proprio_n).unsqueeze(1).to(vision.dtype)
    vision = torch.cat([vision, pf], 1)  # OFT _process_proprio_features: proprio token after the patch tokens
    emb = emb * ~all_actions.unsqueeze(-1)  # action-token inputs are empty (parallel decoding)
    fused, fmask = vla._build_multimodal_attention(emb, vision, mask)
    h = vla.language_model.model(
        input_ids=None, attention_mask=fmask, inputs_embeds=fused, use_cache=False, return_dict=True
    ).last_hidden_state
    lab = labels[:, 1:]
    sel = get_current_action_mask(lab) | get_next_actions_mask(lab)
    return h[:, vision.shape[1] : -1][sel].reshape(ids.shape[0], ACTION_DIM * NUM_ACTIONS_CHUNK, -1)


def load_rgb(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def crop(img, rng=None):
    W, H = img.size
    w, h = int(round(W * CROP_SIDE)), int(round(H * CROP_SIDE))
    if rng is None:
        x0, y0 = (W - w) // 2, (H - h) // 2
    else:
        x0, y0 = int(rng.integers(0, W - w + 1)), int(rng.integers(0, H - h + 1))
    return img.crop((x0, y0, x0 + w, y0 + h)).resize((W, H), Image.BILINEAR)


def jitter(img, rng):
    """OFT colour augmentation: brightness 0.2, contrast and saturation [0.8, 1.2], hue 0.05."""
    img = ImageEnhance.Brightness(img).enhance(1.0 + rng.uniform(-0.2, 0.2))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.8, 1.2))
    img = ImageEnhance.Color(img).enhance(rng.uniform(0.8, 1.2))
    hsv = np.asarray(img.convert("HSV")).copy()
    hsv[..., 0] = ((hsv[..., 0].astype(np.int16) + int(round(rng.uniform(-0.05, 0.05) * 255))) % 256).astype(np.uint8)
    return Image.fromarray(hsv, "HSV").convert("RGB")


def pixels(processor, images):
    """(1, 12, 224, 224): the fused DINOv2+SigLIP pixels of both images, concatenated on channels (OFT layout)."""
    return torch.cat([processor.image_processor(im, return_tensors="pt")["pixel_values"] for im in images], 1)


def encode(actions, q, scales, proprio_in=None):
    """Teacher desired joint targets (8, 9) -> [-1, 1]. Arm: target minus the chunk-start joints over the per-horizon
    scales; when the input proprio is noised, the delta to the noised joints is projected into the scale envelope
    (the paper's augment_proprio_and_targets). Fingers: width/0.04*2-1."""
    qi = q if proprio_in is None else proprio_in
    delta = actions[:, :7] - qi[None, :7]
    factor = np.maximum(1.0, np.abs(delta).max(-1, keepdims=True) / scales[:, None])
    return np.concatenate([delta / (scales[:, None] * factor), actions[:, 7:] / FINGER_MAX * 2 - 1], -1).astype(
        np.float32
    )


def decode(pred, q, scales):
    pred = np.clip(np.asarray(pred, np.float32), -1, 1)
    return np.concatenate([q[None, :7] + pred[:, :7] * scales[:, None], (pred[:, 7:] + 1) * 0.5 * FINGER_MAX], -1)
