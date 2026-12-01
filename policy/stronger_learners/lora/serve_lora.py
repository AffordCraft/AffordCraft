"""Policy service for the LoRA learner (LoRA-tuned OpenVLA-OFT + L1 chunk head), with the paper's Unix-socket
contract (../../scenes/vla_head/serve_policy.py): request {rgb_png_base64 (320x240 workspace crop),
rgb_wrist_png_base64 (320x240), proprio[9], instruction} -> {joint_target_chunk[8][9]}, so the paper's
scene_runner.py evaluates it unchanged. One forward pass per query; no memory across queries."""

import argparse
import base64
import io
import json
import os
import signal
import socketserver
import struct
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--manifest", required=True, help="checkpoint_manifest.json written by train_lora.py")
p.add_argument("--gpu", type=int, required=True)
p.add_argument("--output", required=True)
p.add_argument("--socket", required=True)
p.add_argument("--variant", default="lora_vla")
a = p.parse_args()
cm = json.load(open(a.manifest))
cfg = json.load(open(cm["round2_configuration"]))
sys.path.insert(0, cfg["tools_dir"])
sys.path.insert(0, str(HERE))
out = Path(a.output)
out.mkdir(parents=True, exist_ok=False)
if Path(a.socket).exists():
    raise SystemExit("socket_already_owned")
os.environ["HF_MODULES_CACHE"] = str(out / "hf_local_code_cache")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import lora_common as C  # noqa: E402

torch.cuda.set_device(a.gpu)
device = torch.device("cuda", a.gpu)
t0 = time.time()
model, vla, head, proj, processor, adapter = C.build(cfg, device, lora_dir=cm["lora_dir"])
head.load_state_dict(torch.load(cm["action_head"], map_location=device))
proj.load_state_dict(torch.load(cm["proprio_projector"], map_location=device))
model.eval()
head.eval()
proj.eval()
SCALES = np.asarray(cm["horizon_arm_scale_rad"], np.float32)
PMEAN = np.asarray(cm["proprio_mean"], np.float32)
PSTD = np.asarray(cm["proprio_std"], np.float32)
KEYS = {"rgb_png_base64", "rgb_wrist_png_base64", "proprio", "instruction"}
prompts = {}
lock = threading.Lock()
load_s = time.time() - t0
(out / "policy_identity.json").write_text(
    json.dumps(
        dict(
            model_variant=a.variant,
            manifest=a.manifest,
            gpu_index=a.gpu,
            model_load_seconds=load_s,
            model_inputs=["raw RGB (workspace crop)", "wrist RGB", "robot joint proprioception", "instruction"],
        )
    )
)


def receive(sock, n):
    buf = b""
    while len(buf) < n:
        part = sock.recv(n - len(buf))
        if not part:
            raise ConnectionError("disconnected")
        buf += part
    return buf


def act(images, q, instruction):
    if instruction not in prompts:
        prompts[instruction] = C.prompt_ids(processor, adapter, instruction)
    ids, mask, labels = C.collate_tokens([C.sequence(prompts[instruction])], processor.tokenizer.pad_token_id)
    pv = C.pixels(processor, [C.crop(im) for im in images])
    pn = torch.tensor(((q - PMEAN) / PSTD)[None], dtype=torch.float32, device=device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        hs = C.action_states(
            vla, proj, ids.to(device), mask.to(device), labels.to(device), pv.to(device, torch.bfloat16), pn
        )
        pred = head.predict_action(hs)[0].float().cpu().numpy()
    return pred


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        qi = 0
        while True:
            try:
                size = struct.unpack("!I", receive(self.request, 4))[0]
                if size > 4 << 20:
                    raise ValueError("request_too_large")
                data = json.loads(receive(self.request, size))
                if set(data) != KEYS:
                    raise ValueError("unregistered_policy_input")
                q = np.asarray(data["proprio"], np.float32)
                if q.shape != (9,) or not np.isfinite(q).all():
                    raise ValueError("invalid_proprio")
                images = []
                for key in ("rgb_png_base64", "rgb_wrist_png_base64"):
                    with Image.open(io.BytesIO(base64.b64decode(data[key]))) as im:
                        if im.size != (320, 240):
                            raise ValueError("image_contract_changed")
                        images.append(im.convert("RGB"))
                with lock:
                    tick = time.monotonic()
                    pred = act(images, q, data["instruction"])
                    runtime = time.monotonic() - tick
                targets = C.decode(pred, q, SCALES)
                resp = dict(
                    status="ok",
                    joint_target_chunk=targets.tolist(),
                    normalized_prediction=pred.tolist(),
                    model_variant=a.variant,
                    frame="robot_joint_space",
                    control_hz=10,
                    model_runtime_seconds=runtime,
                    query_index=qi,
                )
                qi += 1
                enc = json.dumps(resp).encode()
                self.request.sendall(struct.pack("!I", len(enc)) + enc)
            except (ConnectionError, BrokenPipeError):
                return
            except Exception as exc:
                enc = json.dumps(
                    dict(status="failed", failure_reason=type(exc).__name__ + ":" + str(exc)[:200])
                ).encode()
                try:
                    self.request.sendall(struct.pack("!I", len(enc)) + enc)
                except Exception:
                    pass
                return


class Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True


with Server(a.socket, Handler) as server:
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    server.timeout = 0.5
    (out / "ready.json").write_text(
        json.dumps(dict(pid=os.getpid(), socket=a.socket, variant=a.variant, load_s=load_s))
    )
    print("ready", a.socket, flush=True)
    while not stop.is_set():
        server.handle_request()
(out / "service_status.json").write_text(
    json.dumps(dict(status="service_stopped", peak_memory_bytes=torch.cuda.max_memory_allocated(a.gpu)))
)
