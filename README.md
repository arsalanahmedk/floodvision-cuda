# FloodVision CUDA 🌊

**GPU-Accelerated Intelligent Image Processing System Using CUDA** — rapid
flood-impact screening of aerial/satellite imagery for disaster response.

![CUDA](https://img.shields.io/badge/CUDA-C%2B%2B17-76B900?logo=nvidia&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-6%2F6%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-blue)

**▶ Live demo:** https://arsalanahmedk.github.io/floodvision-cuda/

COMP-460 Parallel and Distributed Computing · Complex Computing Problem (CCP) ·
PAF-IAST, School of Computing Sciences · BS-AI, Fall 2026 ·
Instructor: Dr. Inayat Khan

A learned MLP water-score model (trained on real Sen1Floods11 Sentinel-2
flood imagery) runs inside
seven CUDA kernels — Gaussian blur, water scoring, privatised histogram + Otsu
thresholding, majority cleanup, Sobel edges and a fused overlay — validated
against an identical CPU reference, with a web dashboard for live demonstration.
Candidate flooded regions are highlighted in blue, strong structural edges
(roads/boundaries) in yellow, and the flood-area percentage is reported for
human review.

![Flood overlay on a real Sentinel-2 flood chip (India event)](docs/hero_overlay.jpg)

## Pipeline

```mermaid
flowchart LR
    A[Aerial image] --> B[1. Gaussian blur<br/>shared-memory tile + halo]
    B --> C[2. MLP water score, 13 features<br/>constant-memory weights]
    C --> D[3. Histogram + Otsu<br/>privatised shared atomics]
    D --> E[4. Threshold mask]
    E --> F[5. Majority cleanup x2<br/>shared-memory tile]
    B --> G[6. Sobel edges]
    F --> H[7. Fused overlay<br/>+ flood-area %]
    G --> H
```

## CUDA kernels

| Kernel | Pattern | Key optimisation |
|---|---|---|
| `blurKernel` | 2D stencil, 1 thread/pixel | Shared-memory tile + 2px halo; weights in constant memory |
| `scoreKernel` | 2D pointwise | MLP24 (13 rich-RGB+texture features) in constant memory; coalesced reads |
| `histKernel` | Grid-stride reduction | Privatised shared-memory histogram, one global merge/block |
| `thresholdKernel` | 1D pointwise | Fully coalesced streaming access |
| `majorityKernel` | 2D stencil | Shared-memory tile + 1px halo |
| `sobelKernel` | 2D stencil | Luminance tile cached in shared memory |
| `overlayKernel` | 1D pointwise + reduction | Fused highlight; atomic flood-pixel count |

Thread/block/grid: one thread per pixel, `threadIdx.x` → image column for
coalesced access, grid = ⌈W/block⌉ × ⌈H/block⌉, block sizes 8×8 / 16×16 /
32×32 experimentally compared. Pinned host buffers, `cudaEvents` per-stage
timing, occupancy reporting and full error checking are included.

## Results (measured)

**Segmentation quality** — real Sen1Floods11 hand-labeled Sentinel-2 chips,
official splits (252 train / 89 validation / 90 test), MLP24 with 13
rich-RGB + texture features, threshold 150 + majority cleanup x2
(selected on validation):

| Metric | Validation (89 chips) | Test (90 chips) |
|---|---|---|
| Mean IoU | 0.240 | **0.197** |
| Mean Dice | 0.315 | 0.271 |
| Precision | 0.275 | 0.253 |
| Recall | 0.710 | 0.665 |
| Pixel accuracy | 0.763 | 0.784 |

**Flaw analysis (honest):** RGB-only flood segmentation is fundamentally
limited — muddy water, wet soil, shadows and dark vegetation look alike in
visible bands, so precision is low. The same pipeline with an NDWI feature
from the Sentinel-2 NIR band reaches **0.572 test IoU**, which quantifies
the ceiling: adding NIR/SAR input is the top future-work item, ahead of a
CNN segmenter. The deployed model stays RGB-only because the dashboard and
CUDA program accept ordinary RGB imagery. Sample chip (India event):
predicted flood 17.17% vs 13.98% ground truth.

**GPU vs CPU** — pipeline benchmark measured on a Tesla T4 (kernel timings
from the benchmark run; the score kernel now also evaluates the MLP) (Google Colab, CUDA 12.8), block 16×16,
kernel time reported separately from end-to-end time (incl. transfers).
CPU-vs-GPU mask agreement: **100.0%** at every size and block configuration.

| Image | CPU | GPU kernel | GPU end-to-end | Speedup (kernel) | Speedup (e2e) | Throughput |
|---|---|---|---|---|---|---|
| 512×512 | 39.9 ms | 0.185 ms | 0.835 ms | 221× | 49× | 314 MP/s |
| 1024×1024 | 152.0 ms | 0.589 ms | 2.837 ms | 356× | 74× | 370 MP/s |
| 2048×2048 | 624.9 ms | 3.474 ms | 12.122 ms | 175× | 50× | 346 MP/s |
| 4096×4096 | 2764.7 ms | 9.696 ms | 41.378 ms | 282× | 66× | 405 MP/s |

Full sweep (8×8 / 16×16 / 32×32 blocks) in `results/benchmark.csv`;
sample-run stage timings in `results/gpu_sample_metrics.json`.
Device-to-host transfer dominates end-to-end time because all five stage
outputs are returned for the dashboard — see the report for analysis.

![CPU vs GPU benchmark](results/benchmark_chart.png)


## Quick start

### Dashboard (any machine)
```bash
pip install -r requirements.txt
python3 backend/server.py          # http://localhost:8000
```
Load the sample scene or upload any aerial image. If a compiled CUDA binary is
found, runs execute on the GPU; otherwise the identical CPU pipeline runs and
the UI says so.

### CUDA program (NVIDIA GPU machine / lab / Colab)
```bash
make cuda                          # nvcc build -> build/floodvision_cuda
./build/floodvision_cuda data/samples/sample_1024.ppm out --block 16
cat out/metrics.json               # kernel vs end-to-end time, speedup, validation
```
GPU architecture: default `sm_75` (T4 / RTX 20xx). For RTX 30xx use
`make cuda ARCH=sm_86`, RTX 40xx `ARCH=sm_89`, GTX 10xx `ARCH=sm_61`.
Check your GPU with `nvidia-smi`.

No GPU handy? Open **FloodVision_Colab.ipynb** in Google Colab
(Runtime → Change runtime type → T4 GPU), upload this project ZIP, and run all
cells — it builds the CUDA program, runs the sample, sweeps the benchmark and
downloads the results.

### CPU reference (any machine)
```bash
make cpu
./build/floodvision_cpu data/samples/sample_1024.ppm out --repeat 3
```

### Benchmark (sizes × block configurations)
```bash
python3 tools/benchmark.py         # results/benchmark.csv + chart
```
On a CUDA machine this also records GPU kernel time, transfer time, end-to-end
time, both speedups, throughput and CPU-vs-GPU mask agreement for block sizes
8×8 / 16×16 / 32×32. Afterwards regenerate report/presentation to insert the
measured GPU numbers:
```bash
pip install reportlab python-pptx
python3 tools/make_report.py
python3 tools/make_presentation.py
```

### Dataset + training (reproduce the model)
```bash
# Downloads Sen1Floods11 hand-labeled chips (official splits) and retrains:
python3 tools/train_real.py        # subset logistic baseline
python3 tools/train_real_v2.py     # full-split experiments
python3 tools/train_real_v3.py     # MLP + texture features (chosen model)
# Chosen model + metrics: results/real_training_v2.json -> model.json
```

### Tests
```bash
python3 tests/test_pipeline.py     # 6 correctness tests
```

## Project structure
```
cuda/floodvision.cu        CPU reference + 7 CUDA kernels (one source, two builds)
backend/pipeline.py        NumPy pipeline, identical mathematics
backend/server.py          Dashboard backend (stdlib HTTP, CUDA-aware)
frontend/index.html        Dashboard UI
tools/                     dataset, training, benchmark, convert, report, slides
data/                      real Sen1Floods11 sample chip + splits (raw chips not in git)
model.json                 trained MLP weights + threshold + real test metrics
results/                   benchmark CSV/chart, training figures, sample outputs
report/                    technical report (PDF)
presentation/              CCP presentation (PPTX)
docs/VIVA_QA.md            viva preparation notes
tests/                     correctness tests
FloodVision_Colab.ipynb    run the GPU benchmark on free Colab T4
```

## Documentation
- Technical report: `report/FloodVision_CUDA_Report.pdf`
- Presentation: `presentation/FloodVision_CUDA_Presentation.pptx`
- Viva preparation: `docs/VIVA_QA.md`

## Notes
- Input to the CUDA CLI is binary PPM; convert with
  `python3 tools/convert.py input.jpg input.ppm`.
- The dashboard accepts PNG/JPG directly and caps images at 2048px.
- This is a screening aid for human reviewers, not an automated disaster
  decision system. See the report for limitations and responsible use.
