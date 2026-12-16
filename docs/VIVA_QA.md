# FloodVision CUDA — Viva Preparation

Short answers to likely questions. Understand these, do not memorise blindly.

**Q1. Why is this problem suitable for a GPU?**
Every pixel needs almost identical operations (blur, scoring, thresholding) with
little dependence between pixels — data parallelism. A 4096×4096 image gives
16.8M independent work items, enough to saturate thousands of GPU threads.

**Q2. What are your kernels and what does each do?**
blurKernel (5×5 Gaussian, shared-memory tile+halo), scoreKernel (learned water
probability), histKernel (privatised histogram), thresholdKernel (binary mask),
majorityKernel (3×3 cleanup x2), sobelKernel (edges), overlayKernel (fused
highlight + atomic flood count).

**Q3. How are threads/blocks/grids organised?**
One thread per pixel for 2D stages. Block is 8×8, 16×16 or 32×32 (configurable);
grid = ⌈W/block⌉ × ⌈H/block⌉. threadIdx.x maps to the image column so threads in
a warp read consecutive addresses → coalesced global-memory access.

**Q4. Why shared memory in the blur?**
Naively each output pixel reads 25 neighbours from global memory. With tiling,
the block loads its tile plus a 2-pixel halo once into shared memory, then all
threads reuse it. Global reads drop from 25/pixel to ~1/pixel. __syncthreads()
ensures loading finishes before computation.

**Q5. What is constant memory used for?**
The 25 Gaussian weights and MLP parameters (mu/sd/W1/b1/W2): read by every thread,
never written during execution. Constant cache broadcasts one value to a whole
warp efficiently.

**Q6. Why a privatised histogram?**
Millions of threads atomically incrementing 256 global bins would serialise on
contention. Each block builds its own histogram in shared memory (fast atomics),
then merges 256 bins into global memory once per block.

**Q7. Kernel time vs end-to-end time?**
Kernel time = sum of the 7 kernels. End-to-end also includes host→device and
device→host transfers over PCIe. We report both, plus both speedups, because
transfers are a fixed cost that matters for small images.

**Q8. When would the GPU be slower than the CPU?**
Small images: transfer + launch overhead exceeds the tiny computation. Also if
the algorithm were mostly serial (Amdahl's law) or needed frequent host
synchronisation.

**Q9. How did you validate correctness?**
The CUDA program runs the CPU reference on the same input and reports max score
difference and mask agreement %. Plus 6 automated tests and ground-truth
segmentation metrics (IoU/Dice) on a held-out test split.

**Q10. What is the 'intelligent' part?**
An MLP (24 tanh hidden units) over 13 features — rich RGB ratios plus texture
vs a large-scale blur — trained on real Sen1Floods11 Sentinel-2 hand-labeled
chips, official splits 252 train / 89 validation / 90 test. Weights live in
constant memory; threshold 150 + majority cleanup x2 selected on validation.
Test IoU 0.197, Dice 0.271, precision 0.253, recall 0.665 (validation IoU 0.240).

**Q11. Why Otsu as well as a trained threshold?**
Trained threshold (150, chosen on validation) is optimal for training-like
imagery. Otsu adapts per image from its own score histogram, robust when
lighting/sensor changes.

**Q12. What is occupancy and why report it?**
Ratio of active warps to the maximum per SM. Higher occupancy hides memory
latency. Block size and shared-memory use affect it; we query it with
cudaOccupancyMaxActiveBlocksPerMultiprocessor.

**Q13. How do you handle image borders?**
Clamped (edge-replicated) coordinates with min/max arithmetic — identical on CPU
and GPU, and branch-free so no warp divergence.

**Q14. Where is thread divergence in your code?**
Overlay kernel branches on mask/edge; neighbouring pixels usually agree, so
divergence is minor. Boundary handling avoids branches entirely.

**Q15. Memory usage / scalability?**
~11 bytes/pixel across device buffers, O(N) time and memory. 4096×4096 ≈ 185 MB.
Gigapixel images would need streamed tiling / multi-GPU.

**Q16. Limitations?**
Trained on real Sen1Floods11 data, but RGB-only sensing caps quality: test
IoU 0.197, while an NDWI model using the NIR band reaches 0.572 — the input
bands are the bottleneck, not the classifier. Muddy water, wet soil, shadows
and dark vegetation are false positives. Output is a screening highlight for
human review, not an authoritative flood map.

**Q17. Why pinned memory?**
cudaMallocHost gives page-locked host buffers → faster DMA transfers and true
asynchronous copies, reducing H2D/D2H time.

**Q18. What would you optimise next?**
CUDA streams to overlap transfers with kernels, texture memory for stencil
reads, separable Gaussian blur (5+5 taps instead of 25), and a CNN segmenter
with TensorRT.

**Demo script (2 minutes):** open dashboard → Load sample scene → Run (Otsu,
16×16) → show overlay + flood % → switch tabs (mask/score/edges) → point at
stage timing bars (transfers vs kernels) → change block size, rerun → show
model metrics + benchmark table → state limitation + human-in-the-loop.
