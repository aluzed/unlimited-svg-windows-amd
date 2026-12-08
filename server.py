r"""Serveur web local pour Unlimited-SVG : drag & drop d'une image, SVG streamé en direct.

Lancement : .venv-svg-win\Scripts\python.exe -X utf8 server.py   puis http://127.0.0.1:7860
"""
import io
import json
import os
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from PIL import Image, ImageOps
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer, StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

# Le PyTorch ROCm Windows n'a pas torch.distributed : on saute le test FSDP de transformers.
import transformers.integrations.fsdp as _fsdp
import transformers.generation.utils as _gen
_fsdp.is_fsdp_managed_module = lambda module: False
_gen.is_fsdp_managed_module = _fsdp.is_fsdp_managed_module

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "Unlimited-SVG"
WEB = ROOT / "web"
OUT = ROOT / "outputs"
HOST, PORT = "127.0.0.1", 7860
MAX_NEW_TOKENS = 30000


def flatten_alpha(image):
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


print("Chargement du modèle…", flush=True)
t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
options = {"low_cpu_mem_usage": True}
weights = list(MODEL_PATH.glob("model*.safetensors"))
if len(weights) == 1:
    with safe_open(weights[0], framework="pt", device="cpu") as shard:
        if shard.metadata() is None:
            options = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}
model = AutoModel.from_pretrained(
    MODEL_PATH, trust_remote_code=True, use_safetensors=True,
    torch_dtype=torch.bfloat16, attn_implementation="eager", **options,
).eval().cuda()
print(f"Modèle prêt en {time.time() - t0:.0f}s sur {torch.cuda.get_device_name(0)}", flush=True)

# Le job courant injecte son streamer et son critère d'arrêt dans generate().
_current = threading.local()
_original_generate = model.generate


def _generate(*args, **kwargs):
    kwargs.pop("temperature", None)
    kwargs.update(max_new_tokens=MAX_NEW_TOKENS, no_repeat_ngram_size=0,
                  do_sample=False, repetition_penalty=1)
    job = getattr(_current, "job", None)
    if job is not None:
        kwargs["streamer"] = job.streamer
        kwargs["stopping_criteria"] = StoppingCriteriaList([job.stopper])
    return _original_generate(*args, **kwargs)


model.generate = _generate
gpu_lock = threading.Lock()


class _Stop(StoppingCriteria):
    def __init__(self):
        self.flag = threading.Event()

    def __call__(self, input_ids, scores, **kwargs):
        return self.flag.is_set()


class Job:
    def __init__(self, image_bytes, name):
        self.id = uuid.uuid4().hex[:10]
        self.name = re.sub(r"[^\w.-]+", "_", Path(unquote(name or "image")).stem)[:60] or "image"
        self.image_bytes = image_bytes
        self.streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self.stopper = _Stop()
        self.error = None
        self.svg_path = None

    def run(self):
        with gpu_lock:
            _current.job = self
            try:
                with TemporaryDirectory() as directory:
                    prepared = Path(directory) / "input.png"
                    with Image.open(io.BytesIO(self.image_bytes)) as image:
                        ImageOps.pad(
                            flatten_alpha(ImageOps.exif_transpose(image)), (2048, 2048),
                            method=Image.Resampling.BICUBIC, color=(127, 127, 127),
                        ).save(prepared)
                    with torch.inference_mode():
                        raw = model.infer(
                            tokenizer, prompt="<image> SVG:", image_file=str(prepared),
                            output_path=directory, base_size=2048, image_size=2048,
                            crop_mode=False, eval_mode=True,
                        )
                match = re.search(r"<svg\b.*?</svg>", raw or "", re.DOTALL)
                if match:
                    OUT.mkdir(exist_ok=True)
                    self.svg_path = OUT / f"{self.name}-{self.id}.svg"
                    self.svg_path.write_text(match.group(), encoding="utf-8")
            except Exception as exc:  # remonté au navigateur
                self.error = f"{type(exc).__name__}: {exc}"
                self.streamer.end()
            finally:
                _current.job = None


jobs = {}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(200, (WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/status":
            return self._send(200, json.dumps({"device": torch.cuda.get_device_name(0),
                                               "busy": gpu_lock.locked()}))
        if self.path.startswith("/stream/"):
            return self._stream(self.path.split("/")[-1])
        self._send(404, "{}")

    def do_POST(self):
        if self.path == "/upload":
            length = int(self.headers.get("Content-Length", 0))
            job = Job(self.rfile.read(length), self.headers.get("X-Filename"))
            jobs[job.id] = job
            return self._send(200, json.dumps({"id": job.id, "queued": gpu_lock.locked()}))
        if self.path.startswith("/stop/"):
            job = jobs.get(self.path.split("/")[-1])
            if job:
                job.stopper.flag.set()
            return self._send(200, "{}")
        self._send(404, "{}")

    def _event(self, payload):
        self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
        self.wfile.flush()

    def _stream(self, job_id):
        job = jobs.get(job_id)
        if job is None:
            return self._send(404, "{}")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        worker = threading.Thread(target=job.run, daemon=True)
        try:
            if gpu_lock.locked():
                self._event({"type": "queued"})
            worker.start()
            for chunk in job.streamer:
                if chunk:
                    self._event({"type": "chunk", "text": chunk})
            worker.join()
            self._event({"type": "done", "error": job.error,
                         "stopped": job.stopper.flag.is_set(),
                         "saved": str(job.svg_path) if job.svg_path else None})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            job.stopper.flag.set()  # onglet fermé : on libère le GPU
        finally:
            jobs.pop(job_id, None)


if __name__ == "__main__":
    print(f"Ouvre http://{HOST}:{PORT}", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
