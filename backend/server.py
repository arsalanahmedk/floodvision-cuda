"""FloodVision dashboard server (Python standard library only + NumPy/Pillow).

Run:  python backend/server.py [--port 8000]
Open: http://localhost:8000

Processing route:
  * If a compiled CUDA binary is found (build/floodvision_cuda, ./floodvision_cuda
    or $FLOODVISION_CUDA_BIN) the request is executed by the real CUDA program
    and its per-kernel timings / validation results are returned.
  * Otherwise the identical NumPy CPU pipeline runs, so the dashboard works on
    any machine; the UI labels the backend honestly (CUDA vs CPU).
"""
import argparse
import base64
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline  # noqa: E402

MODEL = pipeline.load_model()
MAX_DIM = 2048


def find_cuda_binary():
    candidates = [os.environ.get("FLOODVISION_CUDA_BIN"),
                  ROOT / "build" / "floodvision_cuda",
                  ROOT / "floodvision_cuda",
                  ROOT / "build" / "floodvision_cuda.exe",
                  ROOT / "floodvision_cuda.exe"]
    for c in candidates:
        if c and Path(c).exists():
            return str(c)
    return None


def png_base64(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def run_cuda(binary, img, threshold, block):
    weights = ",".join(f"{w:.6f}" for w in MODEL["weights"])
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        Image.fromarray(img).save(tmp / "input.ppm")
        cmd = [binary, str(tmp / "input.ppm"), str(tmp / "out"),
               "--block", str(block), "--repeat", "3",
               "--threshold", str(threshold), "--weights", weights]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or "CUDA binary failed")
        metrics = json.loads((tmp / "out" / "metrics.json").read_text())
        outputs = {}
        for name, fname in [("blurred", "blurred.ppm"), ("score", "score.pgm"),
                            ("mask", "mask.pgm"), ("edges", "edges.pgm"),
                            ("overlay", "overlay.ppm")]:
            outputs[name] = np.asarray(Image.open(tmp / "out" / fname).convert(
                "RGB" if fname.endswith("ppm") else "L"))
        return outputs, metrics


def process_request(payload):
    raw = payload["image_base64"].split(",", 1)[-1]
    img = Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")
    resized = False
    if max(img.size) > MAX_DIM:
        img.thumbnail((MAX_DIM, MAX_DIM))
        resized = True
    arr = np.asarray(img)
    mode = payload.get("threshold_mode", "otsu")
    threshold = -1 if mode == "otsu" else int(payload.get(
        "threshold", MODEL["threshold"]))
    block = int(payload.get("block", 16))
    if block not in (8, 16, 32):
        block = 16

    binary = find_cuda_binary()
    if binary:
        outputs, metrics = run_cuda(binary, arr, threshold, block)
        result = {
            "backend": "cuda", "device": metrics["device"],
            "threshold": metrics["threshold"],
            "flood_percent": metrics["flood_percent"],
            "times_ms": {**metrics["gpu_ms"], "total": metrics["gpu_ms"]["end_to_end"]},
            "cpu_total_ms": metrics["cpu_ms"]["total"],
            "speedup_kernel": metrics["speedup_kernel"],
            "speedup_end_to_end": metrics["speedup_end_to_end"],
            "throughput_mp_per_s": metrics["throughput_mp_per_s"],
            "validation": metrics["validation"],
        }
    else:
        out = pipeline.process(arr, MODEL["weights"], threshold)
        outputs = {k: out[k] for k in ("blurred", "score", "mask", "edges", "overlay")}
        result = {
            "backend": "cpu", "device": "CPU (NumPy reference pipeline)",
            "threshold": out["threshold"], "flood_percent": out["flood_percent"],
            "times_ms": out["times_ms"], "cpu_total_ms": out["times_ms"]["total"],
            "speedup_kernel": None, "speedup_end_to_end": None,
            "throughput_mp_per_s": (arr.shape[0] * arr.shape[1] / 1e6)
                                   / (out["times_ms"]["total"] / 1000),
            "validation": None,
        }
    result.update({
        "width": int(arr.shape[1]), "height": int(arr.shape[0]),
        "resized_to_fit": resized, "block": block,
        "images": {k: png_base64(v) for k, v in outputs.items()},
        "original": png_base64(arr),
    })
    return result


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quieter console
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def send_json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = (ROOT / "frontend" / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/model":
            self.send_json({"model": MODEL,
                            "cuda_binary_found": bool(find_cuda_binary())})
        elif self.path == "/api/sample":
            data = (ROOT / "data" / "samples" / "sample_1024.jpg").read_bytes()
            self.send_json({"image_base64": "data:image/jpeg;base64,"
                            + base64.b64encode(data).decode()})
        elif self.path == "/api/benchmark":
            rows = []
            csv_path = ROOT / "results" / "benchmark.csv"
            if csv_path.exists():
                rows = list(csv.DictReader(open(csv_path)))
            self.send_json({"rows": rows})
        else:
            self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path != "/api/process":
            self.send_json({"error": "not found"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length))
            self.send_json(process_request(payload))
        except Exception as exc:  # surface a readable error to the UI
            self.send_json({"error": str(exc)}, 400)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    binary = find_cuda_binary()
    print(f"FloodVision dashboard: http://{args.host}:{args.port}")
    print(f"Backend route: {'CUDA binary ' + binary if binary else 'CPU NumPy pipeline (no CUDA binary found)'}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
