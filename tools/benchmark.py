"""Scaling + block-configuration benchmark for FloodVision.

Runs the compiled binary over multiple image sizes. On a CUDA machine it also
sweeps block sizes 8x8 / 16x16 / 32x32 and records kernel time separately
from end-to-end time (including host<->device transfers). On a CPU-only
machine it records the CPU reference scaling; rerun the same command in the
lab / Colab to fill in the GPU rows - no code changes needed.

Usage:
  python tools/benchmark.py [--sizes 512,1024,2048,4096] [--repeat 3]
Outputs: results/benchmark.csv, results/benchmark_chart.png
"""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
import pipeline  # noqa: E402


def find_binary(name):
    for c in [ROOT / "build" / name, ROOT / name,
              ROOT / "build" / (name + ".exe"), ROOT / (name + ".exe")]:
        if c.exists():
            return str(c)
    return None


def make_input(size, tmp):
    """Tile/resize the 1024 sample to the requested square size as PPM."""
    base = Image.open(ROOT / "data" / "samples" / "sample_1024.jpg").convert("RGB")
    if size <= 1024:
        img = base.resize((size, size), Image.LANCZOS)
    else:
        img = Image.new("RGB", (size, size))
        for y in range(0, size, 1024):
            for x in range(0, size, 1024):
                img.paste(base, (x, y))
    path = tmp / f"input_{size}.ppm"
    img.save(path)
    return path


def run_binary(binary, inp, tmp, block, repeat, weights, cpu_only=False):
    out = tmp / f"out_{Path(binary).stem}_{block}_{cpu_only}"
    cmd = [binary, str(inp), str(out), "--block", str(block),
           "--repeat", str(repeat), "--weights", weights]
    if cpu_only:
        cmd.append("--cpu-only")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
    if proc.returncode != 0:
        raise RuntimeError(f"{binary} failed: {proc.stderr.strip()}")
    return json.loads((out / "metrics.json").read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="512,1024,2048,4096")
    ap.add_argument("--repeat", type=int, default=3)
    args = ap.parse_args()
    sizes = [int(s) for s in args.sizes.split(",")]

    model = pipeline.load_model()
    weights = ",".join(f"{w:.6f}" for w in model["weights"])
    cuda_bin = find_binary("floodvision_cuda")
    cpu_bin = find_binary("floodvision_cpu")
    if not cuda_bin and not cpu_bin:
        sys.exit("No binary found. Build first:  make cpu   (and/or: make cuda)")

    rows = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for size in sizes:
            inp = make_input(size, tmp)
            # CPU reference row (from whichever binary is available)
            ref_bin = cpu_bin or cuda_bin
            m = run_binary(ref_bin, inp, tmp, 16, args.repeat, weights,
                           cpu_only=bool(cuda_bin and not cpu_bin))
            cpu_ms = m["cpu_ms"]["total"]
            rows.append({
                "width": size, "height": size, "backend": "cpu", "block": 16,
                "cpu_ms": round(cpu_ms, 3), "kernel_ms": round(cpu_ms, 3),
                "end_to_end_ms": round(cpu_ms, 3), "h2d_ms": 0, "d2h_ms": 0,
                "speedup_kernel": 1.0, "speedup_end_to_end": 1.0,
                "throughput_mp_per_s": round(m["throughput_mp_per_s"], 3),
                "flood_percent": m["flood_percent"], "threshold": m["threshold"],
                "mask_agreement_percent": "",
            })
            print(f"{size}x{size} CPU  total {cpu_ms:.2f} ms")
            if cuda_bin:
                for block in (8, 16, 32):
                    m = run_binary(cuda_bin, inp, tmp, block, args.repeat, weights)
                    rows.append({
                        "width": size, "height": size, "backend": "cuda",
                        "block": block, "cpu_ms": round(m["cpu_ms"]["total"], 3),
                        "kernel_ms": round(m["gpu_ms"]["kernel_total"], 3),
                        "end_to_end_ms": round(m["gpu_ms"]["end_to_end"], 3),
                        "h2d_ms": round(m["gpu_ms"]["h2d"], 3),
                        "d2h_ms": round(m["gpu_ms"]["d2h"], 3),
                        "speedup_kernel": round(m["speedup_kernel"], 2),
                        "speedup_end_to_end": round(m["speedup_end_to_end"], 2),
                        "throughput_mp_per_s": round(m["throughput_mp_per_s"], 3),
                        "flood_percent": m["flood_percent"],
                        "threshold": m["threshold"],
                        "mask_agreement_percent":
                            m["validation"]["mask_agreement_percent"],
                    })
                    print(f"{size}x{size} CUDA block {block}x{block}  "
                          f"kernel {m['gpu_ms']['kernel_total']:.3f} ms  "
                          f"e2e {m['gpu_ms']['end_to_end']:.3f} ms  "
                          f"speedup {m['speedup_end_to_end']:.1f}x")

    (ROOT / "results").mkdir(exist_ok=True)
    csv_path = ROOT / "results" / "benchmark.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {csv_path} ({len(rows)} rows)")

    # --- chart -------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    cpu_rows = [r for r in rows if r["backend"] == "cpu"]
    axes[0].plot([r["width"] for r in cpu_rows],
                 [r["end_to_end_ms"] for r in cpu_rows],
                 marker="o", lw=2, color="#0b6fa4", label="CPU reference")
    for block, colour in [(8, "#7fb3d5"), (16, "#e4572e"), (32, "#2ecc8f")]:
        gpu = [r for r in rows if r["backend"] == "cuda" and r["block"] == block]
        if gpu:
            axes[0].plot([r["width"] for r in gpu],
                         [r["end_to_end_ms"] for r in gpu], marker="s", lw=2,
                         color=colour, label=f"CUDA {block}x{block} (end-to-end)")
            axes[0].plot([r["width"] for r in gpu],
                         [r["kernel_ms"] for r in gpu], marker="^", lw=1.5,
                         ls="--", color=colour, label=f"CUDA {block}x{block} (kernel only)")
    axes[0].set_xscale("log", base=2); axes[0].set_yscale("log")
    axes[0].set_xlabel("Image width (px, square images)")
    axes[0].set_ylabel("Time (ms, log scale)")
    axes[0].set_title("Execution time vs image size")
    axes[0].grid(alpha=0.3, which="both"); axes[0].legend(fontsize=8)

    labels = [f"{r['width']}²" for r in cpu_rows]
    axes[1].bar(labels, [r["throughput_mp_per_s"] for r in cpu_rows],
                color="#0b6fa4", label="CPU")
    gpu16 = [r for r in rows if r["backend"] == "cuda" and r["block"] == 16]
    if gpu16:
        x = np.arange(len(labels))
        axes[1].bar(x + 0.35, [r["throughput_mp_per_s"] for r in gpu16],
                    width=0.35, color="#e4572e", label="CUDA 16x16")
        axes[1].set_xticks(x + 0.17, labels)
    axes[1].set_xlabel("Image size"); axes[1].set_ylabel("Throughput (MP/s)")
    axes[1].set_title("Throughput"); axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "benchmark_chart.png", dpi=160)
    print("Wrote results/benchmark_chart.png")


if __name__ == "__main__":
    main()
