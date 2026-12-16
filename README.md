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

A learned water-score model (trained on a labelled aerial dataset) runs inside
seven CUDA kernels — Gaussian blur, water scoring, privatised histogram + Otsu
thresholding, majority cleanup, Sobel edges and a fused overlay — validated
against an identical CPU reference, with a web dashboard for live demonstration.
Candidate flooded regions are highlighted in blue, strong structural edges
(roads/boundaries) in yellow, and the flood-area percentage is reported for
human review.

![Flood overlay on a 2048×2048 aerial scene](results/sample_2048_overlay.png)

## Pipeline

```mermaid
flowchart LR
    A[Aerial image] --> B[1. Gaussian blur<br/>shared-memory tile + halo]
    B --> C[2. Learned water score<br/>constant-memory weights]
    C --> D[3. Histogram + Otsu<br/>privatised shared atomics]
    D --> E[4. Threshold mask]
    E --> F[5. Majority cleanup<br/>shared-memory tile]
    B --> G[6. Sobel edges]
    F --> H[7. Fused overlay<br/>+ flood-area %]
    G --> H
```

## CUDA kernels

| Kernel | Pattern | Key optimisation |
|---|---|---|
| `blurKernel` | 2D stencil, 1 thread/pixel | Shared-memory tile + 2px halo; weights in constant memory |
| `scoreKernel` | 2D pointwise | Learned weights in constant memory; coalesced reads |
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

**Segmentation quality** — held-out test split, full pipeline:

| Metric | Trained threshold | Otsu auto-threshold |
|---|---|---|
| Mean IoU | **0.857** | 0.860 |
| Mean Dice | **0.922** | 0.924 |
| Precision | 0.883 | 0.871 |
| Recall | 0.971 | 0.989 |
| Pixel accuracy | 0.959 | 0.959 |

**GPU vs CPU** — measured on a Tesla T4 (Google Colab, CUDA 12.8), block 16×16,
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

![Test examples: input, ground truth, prediction, overlay](results/test_examples.png)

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
python3 tools/generate_dataset.py  # 72 labelled scenes + samples
python3 tools/train_model.py       # trains model, writes model.json + figures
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
data/                      labelled dataset (72 scenes), samples, manifest
model.json                 trained weights + threshold + test metrics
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
