"""Generate the FloodVision CCP presentation (PPTX) from measured results.

Requires: pip install python-pptx
Usage: python tools/make_presentation.py
Output: presentation/FloodVision_CUDA_Presentation.pptx
"""
import csv
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
MODEL = json.loads((ROOT / "model.json").read_text())
BENCH = list(csv.DictReader(open(ROOT / "results" / "benchmark.csv"))) \
    if (ROOT / "results" / "benchmark.csv").exists() else []
GPU = [r for r in BENCH if r["backend"] == "cuda"]
CPU = [r for r in BENCH if r["backend"] == "cpu"]
TEST = MODEL["metrics"]["test_trained_threshold"]

BG = RGBColor(0x07, 0x12, 0x1D)
ACCENT = RGBColor(0x19, 0xB5, 0xE6)
TEXT = RGBColor(0xE8, 0xF2, 0xFA)
MUTED = RGBColor(0x93, 0xAE, 0xC4)

prs = Presentation()
prs.slide_width = Inches(13.33)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def slide(title, bullets=None, image=None, subtitle=None):
    s = prs.slides.add_slide(BLANK)
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = BG
    box = s.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.9))
    tf = box.text_frame
    tf.word_wrap = True
    run = tf.paragraphs[0].add_run()
    run.text = title
    run.font.size = Pt(34)
    run.font.bold = True
    run.font.color.rgb = ACCENT
    y = 1.25
    if subtitle:
        box = s.shapes.add_textbox(Inches(0.6), Inches(y), Inches(12.1), Inches(0.6))
        run = box.text_frame.paragraphs[0].add_run()
        run.text = subtitle
        run.font.size = Pt(19)
        run.font.color.rgb = MUTED
        y += 0.75
    if bullets:
        width = 6.1 if image else 12.1
        box = s.shapes.add_textbox(Inches(0.6), Inches(y), Inches(width), Inches(5.6))
        tf = box.text_frame
        tf.word_wrap = True
        for i, b in enumerate(bullets):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.space_after = Pt(13)
            run = para.add_run()
            run.text = "•  " + b
            run.font.size = Pt(20)
            run.font.color.rgb = TEXT
    if image and (ROOT / image).exists():
        s.shapes.add_picture(str(ROOT / image), Inches(7.0), Inches(y),
                             width=Inches(5.7))
    return s


slide("FloodVision CUDA",
      subtitle="GPU-Accelerated Intelligent Image Processing for Rapid Flood-Impact Screening",
      bullets=["COMP-460 — Parallel and Distributed Computing (CCP)",
               "PAF-IAST, School of Computing Sciences · BS-AI, Fall 2026",
               "Instructor: Dr. Inayat Khan",
               "Student name / ID: ______________________"],
      image="results/sample_2048_overlay.png")

slide("The problem", bullets=[
    "After floods, teams must inspect huge aerial/satellite images to prioritise response",
    "4096×4096 image = 16.8 million pixels; multi-stage processing is slow sequentially",
    "But every pixel needs almost the same operations → perfect data parallelism for GPU",
    "Goal: highlight candidate flooded regions (blue) + structural edges (yellow) for human review",
    "Screening aid, not an automated decision — human stays in the loop"])

slide("Our solution: 7-stage pipeline", bullets=[
    "1. Gaussian blur — noise suppression (shared-memory tile + halo)",
    "2. Learned water score — trained logistic model inside the kernel",
    "3. Histogram + Otsu — data-driven threshold",
    "4. Threshold mask → 5. Majority cleanup",
    "6. Sobel edges (roads/boundaries) → 7. Fused overlay + flood-area %",
    "Same mathematics on CPU reference and GPU → exact validation"])

slide("The 'intelligent' part: trained model", bullets=[
    f"Labelled aerial dataset: {MODEL['dataset']['scenes']} scenes with ground-truth masks "
    f"({MODEL['dataset']['train']} train / {MODEL['dataset']['val']} val / {MODEL['dataset']['test']} test)",
    f"Logistic model trained on {MODEL['dataset']['training_pixels']:,} pixels, 5 colour features",
    "Hard negatives included: blue roofs, cloud shadows, muddy water",
    f"Held-out test: IoU {TEST['mean_iou']:.3f} · Dice {TEST['mean_dice']:.3f} · "
    f"Precision {TEST['precision']:.3f} · Recall {TEST['recall']:.3f}",
    "Learned weights live in CUDA constant memory"],
    image="results/training_curve.png")

slide("CUDA design", bullets=[
    "One thread per pixel; threadIdx.x → column for coalesced global access",
    "Grid = ⌈W/block⌉ × ⌈H/block⌉; block 8×8 / 16×16 / 32×32 compared experimentally",
    "Shared-memory tiling: 25 global reads/pixel → ~1 for stencil kernels",
    "Privatised histogram: shared atomics, one global merge per block",
    "Constant memory for Gaussian + learned weights; pinned host buffers",
    "cudaEvents per stage; occupancy reported; every call error-checked"])

slide("Correctness", bullets=[
    "GPU output validated against CPU reference inside the same program",
    "Max score difference + mask agreement % reported on every run",
    "6 automated tests: Otsu, scoring, cleanup, end-to-end IoU, C++ vs NumPy agreement",
    "Segmentation quality vs ground-truth masks on held-out test split",
    "Identical constants and border handling on both paths"],
    image="results/test_examples.png")

cpu_lines = [f"{r['width']}×{r['height']}: CPU {float(r['cpu_ms']):.1f} ms "
             f"({r['throughput_mp_per_s']} MP/s)" for r in CPU]
slide("Performance: CPU baseline scaling", bullets=cpu_lines + [
    "Linear scaling with pixel count — compute-bound per pixel",
    "Blur dominates stage time → biggest GPU win from shared-memory tiling"],
    image="results/benchmark_chart.png")

if GPU:
    gpu_lines = []
    for r in GPU:
        if r["block"] == "16":
            gpu_lines.append(
                f"{r['width']}×{r['height']}: kernel {r['kernel_ms']} ms, "
                f"end-to-end {r['end_to_end_ms']} ms, speedup {r['speedup_end_to_end']}×")
    slide("Performance: GPU results", bullets=gpu_lines + [
        "Kernel time reported separately from transfer time",
        "GPU advantage grows with image size as transfers amortise"])
else:
    slide("Performance: GPU evaluation", bullets=[
        "Benchmark sweeps sizes 512²–4096² × block 8×8/16×16/32×32",
        "Kernel time vs end-to-end time (incl. H2D/D2H) reported separately",
        "Speedup (kernel), speedup (end-to-end), throughput MP/s, mask agreement",
        "One command on lab GPU / Colab: python tools/benchmark.py",
        "Live demo will show the dashboard executing on the GPU"])

slide("Trade-offs we analysed", bullets=[
    "Transfer overhead vs computation: small images may not repay PCIe transfers",
    "Occupancy vs tile size: bigger blocks amortise halo, cost shared memory",
    "Atomics: privatised histogram avoids global contention",
    "Accuracy vs speed: blur + cleanup improve IoU at measurable cost",
    "Amdahl's law: serial Otsu + I/O bound end-to-end speedup"])

slide("Live demonstration", bullets=[
    "Web dashboard: upload any aerial image or load the sample scene",
    "Choose Otsu / trained / manual threshold and CUDA block size",
    "View original, overlay, mask, score map, edges, blur",
    "Per-stage timing bars: transfers vs kernels, flood-area %, speedup",
    "Backend labelled honestly: CUDA when GPU binary present, CPU otherwise"])

slide("Limitations & responsible use", bullets=[
    "Training data is procedurally generated — real FloodNet/Sen1Floods11 training is next step",
    "RGB-only: no near-infrared NDWI; blue roofs/shadows remain hard cases",
    "Candidate highlights for human review — never sole basis for evacuation decisions",
    "Respect imagery licences and privacy in populated areas",
    "Future: streams overlap, CNN + TensorRT, multi-GPU tiling, GeoTIFF"])

slide("Thank you — questions?",
      subtitle="FloodVision CUDA · COMP-460 CCP",
      bullets=["Full source, dataset, training, benchmark, tests and report included",
               "Reproduce: make cuda → run → python tools/benchmark.py",
               "Dashboard: python3 backend/server.py → localhost:8000"])

out = ROOT / "presentation" / "FloodVision_CUDA_Presentation.pptx"
out.parent.mkdir(exist_ok=True)
prs.save(out)
print(f"Wrote {out} ({len(prs.slides.__iter__.__self__._sldIdLst)} slides)")
