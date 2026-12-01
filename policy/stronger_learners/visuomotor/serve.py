"""Policy service for the visuomotor policy (trainable image encoder) with the paper's Unix-socket contract
(../../scenes/vla_head/serve_policy.py): request {rgb_png_base64 (320x240 workspace crop), rgb_wrist_png_base64 (320x240),
proprio[9], instruction} -> {joint_target_chunk[8][9]}, so the paper's scene_runner.py evaluates it unchanged.
Model inputs: the two images, the nine joint positions and the scene index looked up from the instruction string
(no language model). GRU memory is zeroed per connection (one connection per episode, as the paper's service).
V2 draws its DDIM start noise from a generator seeded by the query index, so an episode is reproducible.

    $OPENVLA_OFT_PYTHON serve.py --manifest $V/runs/dev_V1_s100/checkpoint_manifest.json --gpu 3 --output <dir> --socket /tmp/x.sock
"""

import argparse
import base64
import hashlib
import json
import os
import signal
import socketserver
import struct
import threading
import time
from pathlib import Path

import numpy as np
import torch

import visuomotor_policy as P

p = argparse.ArgumentParser()
p.add_argument("--manifest", required=True)
p.add_argument("--gpu", type=int, required=True, help="-1 = CPU")
p.add_argument("--output", required=True)
p.add_argument("--socket", required=True)
p.add_argument("--variant", default="")
a = p.parse_args()
out = Path(a.output)
out.mkdir(parents=True, exist_ok=False)
if Path(a.socket).exists():
    raise SystemExit("socket_already_owned")


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


cm = json.load(open(a.manifest))
if sha_file(cm["final_checkpoint"]) != cm["final_sha256"]:
    raise SystemExit("checkpoint_changed")
variant = a.variant or f"visuomotor_{cm['kind']}_s{cm['seed']}"
if a.gpu >= 0:
    torch.cuda.set_device(a.gpu)
    dev = torch.device("cuda", a.gpu)
else:
    dev = torch.device("cpu")
    torch.set_num_threads(8)
t0 = time.time()
SCENES = cm["scenes"]
SCENE_OF = {ins: SCENES.index(s) for ins, s in cm["instruction_to_scene"].items()}
SCALES = np.asarray(cm["horizon_arm_scale_rad"], np.float32)
model = P.Policy(cm["kind"], len(SCENES), cm["proprio_mean"], cm["proprio_std"], None)
model.load_state_dict(torch.load(cm["final_checkpoint"], map_location="cpu", weights_only=True), strict=True)
model.to(dev).eval()
KEYS = {"rgb_png_base64", "rgb_wrist_png_base64", "proprio", "instruction"}
lock = threading.Lock()
load_s = time.time() - t0
(out / "policy_identity.json").write_text(
    json.dumps(
        dict(
            model_variant=variant,
            kind=cm["kind"],
            seed=cm["seed"],
            manifest=str(Path(a.manifest).resolve()),
            checkpoint_sha256=cm["final_sha256"],
            gpu_index=a.gpu,
            model_load_seconds=load_s,
            model_inputs=[
                "workspace RGB 320x240 -> 160x120 (PIL bilinear), centred 152x114 crop",
                "wrist RGB, same",
                "nine joint positions",
                "scene index looked up from the instruction string (no language model)",
            ],
            temporal_memory="GRU over prior queries of the episode; zero reset per connection",
            code_sha256=dict(serve=sha_file(__file__), policy=sha_file(P.__file__)),
        ),
        indent=1,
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


@torch.no_grad()
def act(u8, q, scene, memory, qi):
    x = torch.from_numpy(u8).to(dev)  # (2, 120, 160, 3)
    x_ws, x_wr = P.to_input(x[0:1], False), P.to_input(x[1:2], False)
    if dev.type == "cuda":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = model.features(x_ws, x_wr, torch.tensor([scene], device=dev))
    else:
        f = model.features(x_ws, x_wr, torch.tensor([scene], device=dev))
    gen = torch.Generator(device=dev).manual_seed(1000003 * qi + 7) if cm["kind"] == "V2" else None
    pred, memory = model.step(f[:, None].float(), torch.tensor(q[None, None], device=dev), memory, gen)
    return pred[0, 0].float().cpu().numpy(), memory


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        memory, qi = None, 0
        while True:
            try:
                size = struct.unpack("!I", receive(self.request, 4))[0]
                if size > 4 << 20:
                    raise ValueError("request_too_large")
                raw = receive(self.request, size)
                data = json.loads(raw)
                received = time.monotonic()
                if set(data) != KEYS:
                    raise ValueError("unregistered_policy_input")
                q = np.asarray(data["proprio"], np.float32)
                if q.shape != (9,) or not np.isfinite(q).all():
                    raise ValueError("invalid_proprio")
                scene = SCENE_OF[data["instruction"]]
                u8 = np.stack([P.small(base64.b64decode(data[k])) for k in ("rgb_png_base64", "rgb_wrist_png_base64")])
                with lock:
                    tick = time.monotonic()
                    pred, memory = act(u8, q, scene, memory, qi)
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                    runtime = time.monotonic() - tick
                targets = P.decode(pred, q, SCALES)
                resp = dict(
                    status="ok",
                    joint_target_chunk=targets.tolist(),
                    normalized_prediction=pred.tolist(),
                    input_sha256=hashlib.sha256(raw).hexdigest(),
                    model_variant=variant,
                    frame="robot_joint_space",
                    control_hz=10,
                    model_runtime_seconds=runtime,
                    queue_seconds=tick - received,
                    query_index=qi,
                    scene_index=scene,
                    fallback_used=False,
                )
                qi += 1
                with lock, (out / "inference.jsonl").open("a") as f:
                    f.write(json.dumps(resp, sort_keys=True) + "\n")
                enc = json.dumps(resp).encode()
                self.request.sendall(struct.pack("!I", len(enc)) + enc)
            except (ConnectionError, BrokenPipeError):
                return
            except Exception as exc:
                if "disconnected" in str(exc):
                    return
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
    (out / "ready.json").write_text(json.dumps(dict(pid=os.getpid(), socket=a.socket, variant=variant, load_s=load_s)))
    print("ready", a.socket, flush=True)
    while not stop.is_set():
        server.handle_request()
peak = torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else 0
(out / "service_status.json").write_text(
    json.dumps(dict(status="service_stopped", runtime_s=time.time() - t0, peak_memory_bytes=peak))
)
