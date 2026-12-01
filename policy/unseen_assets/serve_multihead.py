"""Policy service of the two policy studies: one frozen OpenVLA-OFT backbone (feature extraction of the single-asset adapters)
and many learned recurrent heads (architecture of policy/scenes/vla_head/train_head.py). Same Unix-socket contract as
policy/scenes/vla_head/serve_policy.py, plus a `head` field in each request naming "<training dir>" (trained) or
"<training dir>#untrained" (the same head at its saved random initial weights). Heads load on first use. GRU memory is zeroed
per connection (one connection per episode).
usage: serve_multihead.py --config CFG --gpu G --output DIR --socket S"""

import argparse, base64, hashlib, io, json, os, socketserver, struct, sys, time, threading, signal
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
p.add_argument("--gpu", type=int, required=True)
p.add_argument("--output", required=True)
p.add_argument("--socket", required=True)
a = p.parse_args()
cfg = json.load(open(a.config))
sys.path.insert(0, cfg["tools_dir"])
out = Path(a.output)
out.mkdir(parents=True, exist_ok=True)
if Path(a.socket).exists():
    raise SystemExit("socket_already_owned")
Path(a.socket).parent.mkdir(parents=True, exist_ok=True)
import numpy as np, torch
from PIL import Image
from safetensors.torch import load_file
import exp3_oft_recurrent_adapter_v0_166 as adapter
import exp3_oft_feedback_adapter_v0_167 as feedback

FINGER_MAX = 0.04
NIMG = int(cfg.get("num_images", 2))
IMG_KEYS = ["rgb_png_base64", "rgb_wrist_png_base64"][:NIMG]
KEYS = set(IMG_KEYS) | {"proprio", "instruction", "head"}
torch.cuda.set_device(a.gpu)
device = torch.device("cuda", a.gpu)
os.environ["HF_MODULES_CACHE"] = str(out / "hf_local_code_cache")
start = time.time()
base, processor = adapter.build_features(cfg, device)
load = time.time() - start
lock = threading.Lock()
heads = {}


def head_for(name):
    if name in heads:
        return heads[name]
    root, _, kind = name.partition("#")
    cm = json.load(open(Path(root) / "checkpoint_manifest.json"))
    key = "initial_adapter" if kind == "untrained" else "final_adapter"
    h = feedback.RecurrentHead(cfg["feature_dim"], cfg["memory_width"], cm["proprio_mean"], cm["proprio_std"]).to(
        device
    )
    h.load_state_dict(load_file(cm[key]), strict=True)
    h.eval()
    heads[name] = (h, np.asarray(cm["horizon_arm_scale_rad"], np.float32))
    return heads[name]


def receive(sock, n):
    buf = b""
    while len(buf) < n:
        part = sock.recv(n - len(buf))
        if not part:
            raise ConnectionError("disconnected")
        buf += part
    return buf


stats = dict(queries=0, busy_s=0.0)


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        memory = None
        qi = 0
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
                ins = []
                for key in IMG_KEYS:
                    with Image.open(io.BytesIO(base64.b64decode(data[key]))) as im:
                        if im.size != (320, 240):
                            raise ValueError("image_contract_changed")
                        ins.append(
                            processor(adapter.prompt(data["instruction"]), im.convert("RGB"), return_tensors="pt")
                        )
                with lock:
                    tick = time.monotonic()
                    head, scales = head_for(data["head"])
                    fts = []
                    for inputs in ins:
                        inputs = {k: v.to(device) for k, v in inputs.items()}
                        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                            fts.append(adapter.features(base, **inputs))
                    ft = torch.cat(fts, -1)
                    with torch.inference_mode():
                        pred, memory = head(ft[:, None], torch.tensor(q[None, None], device=device), memory)
                        pred = pred[0, 0].cpu().numpy()
                    torch.cuda.synchronize()
                    runtime = time.monotonic() - tick
                    stats["queries"] += 1
                    stats["busy_s"] += runtime
                targets = np.concatenate(
                    [q[None, :7] + pred[:, :7] * scales[:, None], (np.clip(pred[:, 7:], -1, 1) + 1) * 0.5 * FINGER_MAX],
                    -1,
                )
                enc = json.dumps(
                    dict(
                        status="ok",
                        joint_target_chunk=targets.tolist(),
                        head=data["head"],
                        model_runtime_seconds=runtime,
                        queue_seconds=tick - received,
                        query_index=qi,
                        fallback_used=False,
                    )
                ).encode()
                qi += 1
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
    (out / "ready.json").write_text(
        json.dumps(
            dict(
                pid=os.getpid(),
                socket=a.socket,
                load_s=load,
                peak_gb=round(torch.cuda.max_memory_allocated(a.gpu) / 1e9, 2),
            )
        )
    )
    print("ready", a.socket, flush=True)
    while not stop.is_set():
        server.handle_request()
(out / "execution_record.json").write_text(
    json.dumps(
        dict(
            status="service_stopped",
            runtime_s=time.time() - start,
            queries=stats["queries"],
            busy_s=stats["busy_s"],
            heads=len(heads),
            peak_memory_bytes=torch.cuda.max_memory_allocated(a.gpu),
        )
    )
)
