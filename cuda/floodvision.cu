// FloodVision CUDA - GPU-Accelerated Intelligent Image Processing System
// COMP-460 Parallel and Distributed Computing (CCP), PAF-IAST
//
// Pipeline (identical mathematics on CPU reference and GPU):
//   1. 5x5 Gaussian blur          (shared-memory tiled kernel, halo exchange)
//   2. Learned water-score map    (logistic model trained on labelled dataset)
//   3. Score histogram            (privatised shared-memory histogram + atomics)
//   4. Otsu threshold             (host, from the 256-bin histogram)
//   5. Threshold -> binary mask
//   6. 3x3 majority cleanup       (shared-memory tiled kernel)
//   7. Sobel edge magnitude       (shared-memory tiled kernel)
//   8. Fused overlay              (flood highlight + strong-edge highlight)
//
// The same source builds two ways:
//   nvcc -O3 -std=c++17 floodvision.cu -o floodvision_cuda   (GPU + CPU reference)
//   g++  -O3 -std=c++17 -x c++ floodvision.cu -o floodvision_cpu (CPU reference only)
//
// Usage:
//   ./floodvision_cuda input.ppm output_dir [--block 16] [--repeat 3]
//                      [--threshold -1] [--weights "b,w1,w2,w3,w4,w5"] [--cpu-only]
// Input must be binary PPM (P6). tools/convert.py converts PNG/JPG -> PPM.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define FV_HD __host__ __device__
#else
#define FV_HD
#endif

// ---------------------------------------------------------------- utilities
static void die(const std::string& msg) {
    std::fprintf(stderr, "ERROR: %s\n", msg.c_str());
    std::exit(1);
}

#ifdef __CUDACC__
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s at %s:%d -> %s\n", #call,       \
                         __FILE__, __LINE__, cudaGetErrorString(err_));         \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)
#endif

struct Image {
    int w = 0, h = 0;
    std::vector<unsigned char> rgb;  // w*h*3, row-major, R,G,B interleaved
};

static Image readPPM(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) die("cannot open input file: " + path);
    auto nextToken = [&]() -> std::string {
        std::string tok;
        int c;
        do {  // skip whitespace and comments
            c = std::fgetc(f);
            if (c == '#') { while (c != '\n' && c != EOF) c = std::fgetc(f); }
        } while (c == ' ' || c == '\t' || c == '\n' || c == '\r');
        while (c != EOF && c != ' ' && c != '\t' && c != '\n' && c != '\r') {
            tok.push_back(static_cast<char>(c));
            c = std::fgetc(f);
        }
        return tok;
    };
    std::string magic = nextToken();
    if (magic != "P6") die("input must be binary PPM (P6), got: " + magic);
    Image img;
    img.w = std::stoi(nextToken());
    img.h = std::stoi(nextToken());
    int maxv = std::stoi(nextToken());
    if (img.w <= 0 || img.h <= 0 || maxv != 255) die("unsupported PPM header");
    img.rgb.resize(static_cast<size_t>(img.w) * img.h * 3);
    size_t got = std::fread(img.rgb.data(), 1, img.rgb.size(), f);
    std::fclose(f);
    if (got != img.rgb.size()) die("truncated PPM pixel data");
    return img;
}

static void writePPM(const std::string& path, const unsigned char* rgb, int w, int h) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) die("cannot write: " + path);
    std::fprintf(f, "P6\n%d %d\n255\n", w, h);
    std::fwrite(rgb, 1, static_cast<size_t>(w) * h * 3, f);
    std::fclose(f);
}

static void writePGM(const std::string& path, const unsigned char* g, int w, int h) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) die("cannot write: " + path);
    std::fprintf(f, "P5\n%d %d\n255\n", w, h);
    std::fwrite(g, 1, static_cast<size_t>(w) * h, f);
    std::fclose(f);
}

// ------------------------------------------------------------- shared maths
// 5x5 Gaussian kernel (sigma ~= 1.0), normalised so weights sum to 1.
static const float kGaussHost[25] = {
    1/273.f,  4/273.f,  7/273.f,  4/273.f, 1/273.f,
    4/273.f, 16/273.f, 26/273.f, 16/273.f, 4/273.f,
    7/273.f, 26/273.f, 41/273.f, 26/273.f, 7/273.f,
    4/273.f, 16/273.f, 26/273.f, 16/273.f, 4/273.f,
    1/273.f,  4/273.f,  7/273.f,  4/273.f, 1/273.f};

// Learned logistic water model: score = sigmoid(bias + sum wi * fi)
//   f1 = (B-R)/255   f2 = (G-R)/255   f3 = (B-G)/255
//   f4 = brightness/255               f5 = (max-min)/255  (saturation proxy)
// Default weights are replaced by the trained values from model.json
// (see tools/train_model.py) through --weights.
struct Weights { float v[6]; };
static Weights g_weights = {{-0.35f, 6.0f, 3.0f, 1.0f, -1.2f, -0.6f}};

FV_HD inline unsigned char clampByte(float x) {
    x = x < 0.f ? 0.f : (x > 255.f ? 255.f : x);
    return static_cast<unsigned char>(x + 0.5f);
}

FV_HD inline unsigned char waterScore(unsigned char R, unsigned char G,
                                     unsigned char B, const float* w) {
    float r = R / 255.f, g = G / 255.f, b = B / 255.f;
    float mx = fmaxf(r, fmaxf(g, b));
    float mn = fminf(r, fminf(g, b));
    float z = w[0] + w[1] * (b - r) + w[2] * (g - r) + w[3] * (b - g) +
              w[4] * ((r + g + b) / 3.f) + w[5] * (mx - mn);
    float s = 1.f / (1.f + expf(-z));
    return clampByte(s * 255.f);
}

static int otsuThreshold(const unsigned int hist[256], long long total) {
    double sum = 0;
    for (int i = 0; i < 256; ++i) sum += static_cast<double>(i) * hist[i];
    double sumB = 0;
    long long wB = 0;
    double best = -1;
    int thr = 127;
    for (int i = 0; i < 256; ++i) {
        wB += hist[i];
        if (wB == 0) continue;
        long long wF = total - wB;
        if (wF == 0) break;
        sumB += static_cast<double>(i) * hist[i];
        double mB = sumB / wB;
        double mF = (sum - sumB) / wF;
        double between = static_cast<double>(wB) * wF * (mB - mF) * (mB - mF);
        if (between > best) { best = between; thr = i; }
    }
    return thr;
}

// ------------------------------------------------------------ CPU reference
struct StageTimes {
    double blur = 0, score = 0, hist = 0, threshold = 0, majority = 0,
           sobel = 0, overlay = 0, total = 0;
};

struct Outputs {
    std::vector<unsigned char> blurred, score, mask, edges, overlay;
    int threshold = 127;
    double floodPercent = 0;
};

static double nowMs() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static Outputs runCPU(const Image& img, int fixedThr, StageTimes& t) {
    const int W = img.w, H = img.h;
    const size_t N = static_cast<size_t>(W) * H;
    Outputs o;
    o.blurred.resize(N * 3);
    o.score.resize(N);
    o.mask.resize(N);
    o.edges.resize(N);
    o.overlay.resize(N * 3);
    double t0 = nowMs();

    // 1) Gaussian blur, clamped borders
    double s = nowMs();
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float acc[3] = {0, 0, 0};
            for (int ky = -2; ky <= 2; ++ky) {
                int yy = std::min(H - 1, std::max(0, y + ky));
                for (int kx = -2; kx <= 2; ++kx) {
                    int xx = std::min(W - 1, std::max(0, x + kx));
                    float wgt = kGaussHost[(ky + 2) * 5 + (kx + 2)];
                    const unsigned char* p = &img.rgb[(static_cast<size_t>(yy) * W + xx) * 3];
                    acc[0] += wgt * p[0]; acc[1] += wgt * p[1]; acc[2] += wgt * p[2];
                }
            }
            unsigned char* q = &o.blurred[(static_cast<size_t>(y) * W + x) * 3];
            q[0] = clampByte(acc[0]); q[1] = clampByte(acc[1]); q[2] = clampByte(acc[2]);
        }
    t.blur = nowMs() - s;

    // 2) Water score
    s = nowMs();
    for (size_t i = 0; i < N; ++i)
        o.score[i] = waterScore(o.blurred[i * 3], o.blurred[i * 3 + 1],
                                o.blurred[i * 3 + 2], g_weights.v);
    t.score = nowMs() - s;

    // 3) Histogram + Otsu
    s = nowMs();
    unsigned int hist[256] = {0};
    for (size_t i = 0; i < N; ++i) hist[o.score[i]]++;
    o.threshold = (fixedThr >= 0) ? fixedThr : otsuThreshold(hist, N);
    t.hist = nowMs() - s;

    // 4) Threshold
    s = nowMs();
    std::vector<unsigned char> mask0(N);
    for (size_t i = 0; i < N; ++i) mask0[i] = (o.score[i] > o.threshold) ? 255 : 0;
    t.threshold = nowMs() - s;

    // 5) 3x3 majority cleanup
    s = nowMs();
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            int cnt = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                int yy = std::min(H - 1, std::max(0, y + dy));
                for (int dx = -1; dx <= 1; ++dx) {
                    int xx = std::min(W - 1, std::max(0, x + dx));
                    if (mask0[static_cast<size_t>(yy) * W + xx]) ++cnt;
                }
            }
            o.mask[static_cast<size_t>(y) * W + x] = (cnt >= 5) ? 255 : 0;
        }
    t.majority = nowMs() - s;

    // 6) Sobel edges on blurred luminance
    s = nowMs();
    auto gray = [&](int x, int y) -> float {
        x = std::min(W - 1, std::max(0, x));
        y = std::min(H - 1, std::max(0, y));
        const unsigned char* p = &o.blurred[(static_cast<size_t>(y) * W + x) * 3];
        return 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
    };
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float gx = -gray(x-1,y-1) - 2*gray(x-1,y) - gray(x-1,y+1)
                       + gray(x+1,y-1) + 2*gray(x+1,y) + gray(x+1,y+1);
            float gy = -gray(x-1,y-1) - 2*gray(x,y-1) - gray(x+1,y-1)
                       + gray(x-1,y+1) + 2*gray(x,y+1) + gray(x+1,y+1);
            o.edges[static_cast<size_t>(y) * W + x] =
                clampByte(sqrtf(gx * gx + gy * gy) * 0.25f);
        }
    t.sobel = nowMs() - s;

    // 7) Overlay
    s = nowMs();
    long long flood = 0;
    for (size_t i = 0; i < N; ++i) {
        unsigned char r = img.rgb[i * 3], g = img.rgb[i * 3 + 1], b = img.rgb[i * 3 + 2];
        if (o.mask[i]) {
            ++flood;
            r = clampByte(0.35f * r + 0.65f * 0);
            g = clampByte(0.35f * g + 0.65f * 170);
            b = clampByte(0.35f * b + 0.65f * 255);
        } else if (o.edges[i] > 180) {
            r = clampByte(0.6f * r + 0.4f * 255);
            g = clampByte(0.6f * g + 0.4f * 210);
            b = clampByte(0.6f * b + 0.4f * 0);
        }
        o.overlay[i * 3] = r; o.overlay[i * 3 + 1] = g; o.overlay[i * 3 + 2] = b;
    }
    o.floodPercent = 100.0 * flood / static_cast<double>(N);
    t.overlay = nowMs() - s;
    t.total = nowMs() - t0;
    return o;
}

// ---------------------------------------------------------------- CUDA part
#ifdef __CUDACC__
__constant__ float c_gauss[25];
__constant__ float c_weights[6];

// Tiled blur: each block cooperatively loads its tile plus a 2-pixel halo
// into shared memory once, then every thread reads neighbours from shared
// memory instead of global memory (25 global reads/pixel -> ~1).
__global__ void blurKernel(const unsigned char* __restrict__ in,
                           unsigned char* __restrict__ out, int W, int H) {
    __shared__ unsigned char tile[36][36][3];  // max block 32 + halo 4
    const int bx = blockIdx.x * blockDim.x, by = blockIdx.y * blockDim.y;
    const int tw = blockDim.x + 4, th = blockDim.y + 4;
    for (int i = threadIdx.y * blockDim.x + threadIdx.x; i < tw * th;
         i += blockDim.x * blockDim.y) {
        int ty = i / tw, tx = i % tw;
        int gx = min(W - 1, max(0, bx + tx - 2));
        int gy = min(H - 1, max(0, by + ty - 2));
        const unsigned char* p = in + (static_cast<size_t>(gy) * W + gx) * 3;
        tile[ty][tx][0] = p[0]; tile[ty][tx][1] = p[1]; tile[ty][tx][2] = p[2];
    }
    __syncthreads();
    int x = bx + threadIdx.x, y = by + threadIdx.y;
    if (x >= W || y >= H) return;
    float acc[3] = {0, 0, 0};
    for (int ky = 0; ky < 5; ++ky)
        for (int kx = 0; kx < 5; ++kx) {
            float wgt = c_gauss[ky * 5 + kx];
            const unsigned char* p = tile[threadIdx.y + ky][threadIdx.x + kx];
            acc[0] += wgt * p[0]; acc[1] += wgt * p[1]; acc[2] += wgt * p[2];
        }
    unsigned char* q = out + (static_cast<size_t>(y) * W + x) * 3;
    q[0] = clampByte(acc[0]); q[1] = clampByte(acc[1]); q[2] = clampByte(acc[2]);
}

__global__ void scoreKernel(const unsigned char* __restrict__ blurred,
                            unsigned char* __restrict__ score, int W, int H) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    size_t i = static_cast<size_t>(y) * W + x;  // consecutive threads -> coalesced
    score[i] = waterScore(blurred[i * 3], blurred[i * 3 + 1], blurred[i * 3 + 2],
                          c_weights);
}

// Privatised histogram: each block builds a shared-memory histogram with
// fast shared atomics, then merges 256 bins into global memory once.
__global__ void histKernel(const unsigned char* __restrict__ score,
                           unsigned int* __restrict__ hist, size_t N) {
    __shared__ unsigned int local[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) local[i] = 0;
    __syncthreads();
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += stride)
        atomicAdd(&local[score[i]], 1u);
    __syncthreads();
    for (int i = threadIdx.x; i < 256; i += blockDim.x)
        if (local[i]) atomicAdd(&hist[i], local[i]);
}

__global__ void thresholdKernel(const unsigned char* __restrict__ score,
                                unsigned char* __restrict__ mask, size_t N,
                                int thr) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < N) mask[i] = (score[i] > thr) ? 255 : 0;
}

__global__ void majorityKernel(const unsigned char* __restrict__ in,
                               unsigned char* __restrict__ out, int W, int H) {
    __shared__ unsigned char tile[34][34];  // max block 32 + halo 2
    const int bx = blockIdx.x * blockDim.x, by = blockIdx.y * blockDim.y;
    const int tw = blockDim.x + 2, th = blockDim.y + 2;
    for (int i = threadIdx.y * blockDim.x + threadIdx.x; i < tw * th;
         i += blockDim.x * blockDim.y) {
        int ty = i / tw, tx = i % tw;
        int gx = min(W - 1, max(0, bx + tx - 1));
        int gy = min(H - 1, max(0, by + ty - 1));
        tile[ty][tx] = in[static_cast<size_t>(gy) * W + gx];
    }
    __syncthreads();
    int x = bx + threadIdx.x, y = by + threadIdx.y;
    if (x >= W || y >= H) return;
    int cnt = 0;
    for (int dy = 0; dy < 3; ++dy)
        for (int dx = 0; dx < 3; ++dx)
            if (tile[threadIdx.y + dy][threadIdx.x + dx]) ++cnt;
    out[static_cast<size_t>(y) * W + x] = (cnt >= 5) ? 255 : 0;
}

__global__ void sobelKernel(const unsigned char* __restrict__ blurred,
                            unsigned char* __restrict__ edges, int W, int H) {
    __shared__ float tile[34][34];
    const int bx = blockIdx.x * blockDim.x, by = blockIdx.y * blockDim.y;
    const int tw = blockDim.x + 2, th = blockDim.y + 2;
    for (int i = threadIdx.y * blockDim.x + threadIdx.x; i < tw * th;
         i += blockDim.x * blockDim.y) {
        int ty = i / tw, tx = i % tw;
        int gx = min(W - 1, max(0, bx + tx - 1));
        int gy = min(H - 1, max(0, by + ty - 1));
        const unsigned char* p = blurred + (static_cast<size_t>(gy) * W + gx) * 3;
        tile[ty][tx] = 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
    }
    __syncthreads();
    int x = bx + threadIdx.x, y = by + threadIdx.y;
    if (x >= W || y >= H) return;
    int tx = threadIdx.x + 1, ty = threadIdx.y + 1;
    float gx = -tile[ty-1][tx-1] - 2*tile[ty][tx-1] - tile[ty+1][tx-1]
               + tile[ty-1][tx+1] + 2*tile[ty][tx+1] + tile[ty+1][tx+1];
    float gy = -tile[ty-1][tx-1] - 2*tile[ty-1][tx] - tile[ty-1][tx+1]
               + tile[ty+1][tx-1] + 2*tile[ty+1][tx] + tile[ty+1][tx+1];
    edges[static_cast<size_t>(y) * W + x] =
        clampByte(sqrtf(gx * gx + gy * gy) * 0.25f);
}

__global__ void overlayKernel(const unsigned char* __restrict__ in,
                              const unsigned char* __restrict__ mask,
                              const unsigned char* __restrict__ edges,
                              unsigned char* __restrict__ out, size_t N,
                              unsigned long long* __restrict__ floodCount) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    unsigned char r = in[i * 3], g = in[i * 3 + 1], b = in[i * 3 + 2];
    if (mask[i]) {
        atomicAdd(floodCount, 1ull);
        r = clampByte(0.35f * r); g = clampByte(0.35f * g + 0.65f * 170);
        b = clampByte(0.35f * b + 0.65f * 255);
    } else if (edges[i] > 180) {
        r = clampByte(0.6f * r + 0.4f * 255);
        g = clampByte(0.6f * g + 0.4f * 210);
        b = clampByte(0.6f * b);
    }
    out[i * 3] = r; out[i * 3 + 1] = g; out[i * 3 + 2] = b;
}

struct GpuTimes {
    double h2d = 0, blur = 0, score = 0, hist = 0, threshold = 0,
           majority = 0, sobel = 0, overlay = 0, d2h = 0, kernelTotal = 0,
           endToEnd = 0;
    std::string device;
    int occupancyBlocksPerSM = 0;
};

static Outputs runGPU(const Image& img, int fixedThr, int block, int repeat,
                      GpuTimes& gt) {
    const int W = img.w, H = img.h;
    const size_t N = static_cast<size_t>(W) * H;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    gt.device = prop.name;

    CUDA_CHECK(cudaMemcpyToSymbol(c_gauss, kGaussHost, sizeof(kGaussHost)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_weights, g_weights.v, sizeof(g_weights.v)));

    // Pinned host buffers -> faster, truly asynchronous-capable transfers.
    unsigned char *hIn = nullptr, *hOverlay = nullptr;
    CUDA_CHECK(cudaMallocHost(&hIn, N * 3));
    CUDA_CHECK(cudaMallocHost(&hOverlay, N * 3));
    std::memcpy(hIn, img.rgb.data(), N * 3);

    unsigned char *dIn, *dBlur, *dScore, *dMask0, *dMask, *dEdges, *dOverlay;
    unsigned int* dHist;
    unsigned long long* dFlood;
    CUDA_CHECK(cudaMalloc(&dIn, N * 3));
    CUDA_CHECK(cudaMalloc(&dBlur, N * 3));
    CUDA_CHECK(cudaMalloc(&dScore, N));
    CUDA_CHECK(cudaMalloc(&dMask0, N));
    CUDA_CHECK(cudaMalloc(&dMask, N));
    CUDA_CHECK(cudaMalloc(&dEdges, N));
    CUDA_CHECK(cudaMalloc(&dOverlay, N * 3));
    CUDA_CHECK(cudaMalloc(&dHist, 256 * sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&dFlood, sizeof(unsigned long long)));

    dim3 block2d(block, block);
    dim3 grid2d((W + block - 1) / block, (H + block - 1) / block);
    int threads1d = block * block;
    int blocks1d = static_cast<int>((N + threads1d - 1) / threads1d);
    int histBlocks = std::min(blocks1d, 1024);

    int occ = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &occ, scoreKernel, block * block, 0));
    gt.occupancyBlocksPerSM = occ;

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    auto timed = [&](auto&& fn) -> double {
        CUDA_CHECK(cudaEventRecord(e0));
        fn();
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        return ms;
    };

    Outputs o;
    o.blurred.resize(N * 3); o.score.resize(N); o.mask.resize(N);
    o.edges.resize(N); o.overlay.resize(N * 3);
    unsigned int hist[256];

    // One warm-up pass (context/module loading) is excluded from timings.
    for (int iter = 0; iter <= repeat; ++iter) {
        bool measure = iter > 0;
        double h2d = timed([&] {
            CUDA_CHECK(cudaMemcpy(dIn, hIn, N * 3, cudaMemcpyHostToDevice));
        });
        double blur = timed([&] { blurKernel<<<grid2d, block2d>>>(dIn, dBlur, W, H); });
        CUDA_CHECK(cudaGetLastError());
        double score = timed([&] { scoreKernel<<<grid2d, block2d>>>(dBlur, dScore, W, H); });
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemset(dHist, 0, 256 * sizeof(unsigned int)));
        double histMs = timed([&] { histKernel<<<histBlocks, 256>>>(dScore, dHist, N); });
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(hist, dHist, sizeof(hist), cudaMemcpyDeviceToHost));
        o.threshold = (fixedThr >= 0) ? fixedThr : otsuThreshold(hist, N);
        double thr = timed([&] {
            thresholdKernel<<<blocks1d, threads1d>>>(dScore, dMask0, N, o.threshold);
        });
        CUDA_CHECK(cudaGetLastError());
        double maj = timed([&] { majorityKernel<<<grid2d, block2d>>>(dMask0, dMask, W, H); });
        CUDA_CHECK(cudaGetLastError());
        double sob = timed([&] { sobelKernel<<<grid2d, block2d>>>(dBlur, dEdges, W, H); });
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemset(dFlood, 0, sizeof(unsigned long long)));
        double ovl = timed([&] {
            overlayKernel<<<blocks1d, threads1d>>>(dIn, dMask, dEdges, dOverlay, N, dFlood);
        });
        CUDA_CHECK(cudaGetLastError());
        double d2h = timed([&] {
            CUDA_CHECK(cudaMemcpy(hOverlay, dOverlay, N * 3, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(o.blurred.data(), dBlur, N * 3, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(o.score.data(), dScore, N, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(o.mask.data(), dMask, N, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(o.edges.data(), dEdges, N, cudaMemcpyDeviceToHost));
        });
        if (measure) {
            gt.h2d += h2d / repeat; gt.blur += blur / repeat;
            gt.score += score / repeat; gt.hist += histMs / repeat;
            gt.threshold += thr / repeat; gt.majority += maj / repeat;
            gt.sobel += sob / repeat; gt.overlay += ovl / repeat;
            gt.d2h += d2h / repeat;
        }
    }
    unsigned long long flood = 0;
    CUDA_CHECK(cudaMemcpy(&flood, dFlood, sizeof(flood), cudaMemcpyDeviceToHost));
    o.floodPercent = 100.0 * flood / static_cast<double>(N);
    std::memcpy(o.overlay.data(), hOverlay, N * 3);
    gt.kernelTotal = gt.blur + gt.score + gt.hist + gt.threshold + gt.majority +
                     gt.sobel + gt.overlay;
    gt.endToEnd = gt.h2d + gt.kernelTotal + gt.d2h;

    cudaFree(dIn); cudaFree(dBlur); cudaFree(dScore); cudaFree(dMask0);
    cudaFree(dMask); cudaFree(dEdges); cudaFree(dOverlay); cudaFree(dHist);
    cudaFree(dFlood); cudaFreeHost(hIn); cudaFreeHost(hOverlay);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return o;
}
#endif  // __CUDACC__

// --------------------------------------------------------------------- main
int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
            "Usage: %s input.ppm output_dir [--block 8|16|32] [--repeat N]\n"
            "       [--threshold -1|0..255] [--weights \"b,w1,w2,w3,w4,w5\"] [--cpu-only]\n",
            argv[0]);
        return 1;
    }
    std::string inPath = argv[1], outDir = argv[2];
    int block = 16, repeat = 3, fixedThr = -1;
    bool cpuOnly = false;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--block" && i + 1 < argc) block = std::atoi(argv[++i]);
        else if (a == "--repeat" && i + 1 < argc) repeat = std::max(1, std::atoi(argv[++i]));
        else if (a == "--threshold" && i + 1 < argc) fixedThr = std::atoi(argv[++i]);
        else if (a == "--cpu-only") cpuOnly = true;
        else if (a == "--weights" && i + 1 < argc) {
            std::string s = argv[++i];
            char* p = const_cast<char*>(s.c_str());
            for (int k = 0; k < 6; ++k) {
                g_weights.v[k] = std::strtof(p, &p);
                if (*p == ',') ++p;
            }
        } else die("unknown argument: " + a);
    }
    if (block != 8 && block != 16 && block != 32)
        die("--block must be 8, 16 or 32 (shared-memory tile limit)");

    Image img = readPPM(inPath);
    const size_t N = static_cast<size_t>(img.w) * img.h;

    // CPU reference (averaged over repeats)
    StageTimes ct;
    Outputs cpu;
    for (int i = 0; i < repeat; ++i) {
        StageTimes one;
        cpu = runCPU(img, fixedThr, one);
        ct.blur += one.blur / repeat; ct.score += one.score / repeat;
        ct.hist += one.hist / repeat; ct.threshold += one.threshold / repeat;
        ct.majority += one.majority / repeat; ct.sobel += one.sobel / repeat;
        ct.overlay += one.overlay / repeat; ct.total += one.total / repeat;
    }

    Outputs finalOut = cpu;
    std::string backend = "cpu";
    double gpuKernel = 0, gpuE2E = 0, h2d = 0, d2h = 0;
    double gBlur = 0, gScore = 0, gHist = 0, gThr = 0, gMaj = 0, gSob = 0, gOvl = 0;
    std::string device = "none (CPU-only build or --cpu-only)";
    int occ = 0;
    int scoreMaxDiff = -1;
    double maskAgreement = -1;

#ifdef __CUDACC__
    if (!cpuOnly) {
        int devCount = 0;
        if (cudaGetDeviceCount(&devCount) != cudaSuccess || devCount == 0)
            die("no CUDA-capable GPU found; rerun with --cpu-only or use lab/Colab GPU");
        GpuTimes gt;
        Outputs gpu = runGPU(img, fixedThr, block, repeat, gt);
        backend = "cuda";
        device = gt.device;
        occ = gt.occupancyBlocksPerSM;
        gpuKernel = gt.kernelTotal; gpuE2E = gt.endToEnd;
        h2d = gt.h2d; d2h = gt.d2h;
        gBlur = gt.blur; gScore = gt.score; gHist = gt.hist; gThr = gt.threshold;
        gMaj = gt.majority; gSob = gt.sobel; gOvl = gt.overlay;
        // Correctness validation against the CPU reference
        scoreMaxDiff = 0;
        long long agree = 0;
        for (size_t i = 0; i < N; ++i) {
            int d = std::abs(static_cast<int>(gpu.score[i]) - cpu.score[i]);
            if (d > scoreMaxDiff) scoreMaxDiff = d;
            if (gpu.mask[i] == cpu.mask[i]) ++agree;
        }
        maskAgreement = 100.0 * agree / static_cast<double>(N);
        finalOut = gpu;
    }
#else
    (void)cpuOnly;
#endif

    std::string mk = "mkdir -p \"" + outDir + "\"";
    if (std::system(mk.c_str()) != 0) die("cannot create output dir");
    writePPM(outDir + "/blurred.ppm", finalOut.blurred.data(), img.w, img.h);
    writePGM(outDir + "/score.pgm", finalOut.score.data(), img.w, img.h);
    writePGM(outDir + "/mask.pgm", finalOut.mask.data(), img.w, img.h);
    writePGM(outDir + "/edges.pgm", finalOut.edges.data(), img.w, img.h);
    writePPM(outDir + "/overlay.ppm", finalOut.overlay.data(), img.w, img.h);

    double mp = N / 1e6;
    char json[4096];
    std::snprintf(json, sizeof(json),
        "{\n"
        "  \"backend\": \"%s\",\n  \"device\": \"%s\",\n"
        "  \"width\": %d, \"height\": %d, \"megapixels\": %.4f,\n"
        "  \"block\": %d, \"repeat\": %d, \"threshold\": %d,\n"
        "  \"flood_percent\": %.3f,\n"
        "  \"cpu_ms\": {\"blur\": %.3f, \"score\": %.3f, \"hist_otsu\": %.3f, "
        "\"threshold\": %.3f, \"majority\": %.3f, \"sobel\": %.3f, \"overlay\": %.3f, "
        "\"total\": %.3f},\n"
        "  \"gpu_ms\": {\"h2d\": %.3f, \"blur\": %.3f, \"score\": %.3f, \"hist\": %.3f, "
        "\"threshold\": %.3f, \"majority\": %.3f, \"sobel\": %.3f, \"overlay\": %.3f, "
        "\"d2h\": %.3f, \"kernel_total\": %.3f, \"end_to_end\": %.3f},\n"
        "  \"speedup_kernel\": %.3f, \"speedup_end_to_end\": %.3f,\n"
        "  \"throughput_mp_per_s\": %.3f,\n"
        "  \"occupancy_blocks_per_sm\": %d,\n"
        "  \"validation\": {\"score_max_abs_diff\": %d, \"mask_agreement_percent\": %.4f}\n"
        "}\n",
        backend.c_str(), device.c_str(), img.w, img.h, mp, block, repeat,
        finalOut.threshold, finalOut.floodPercent,
        ct.blur, ct.score, ct.hist, ct.threshold, ct.majority, ct.sobel,
        ct.overlay, ct.total,
        h2d, gBlur, gScore, gHist, gThr, gMaj, gSob, gOvl, d2h, gpuKernel, gpuE2E,
        gpuKernel > 0 ? ct.total / gpuKernel : 0.0,
        gpuE2E > 0 ? ct.total / gpuE2E : 0.0,
        gpuE2E > 0 ? mp / (gpuE2E / 1000.0) : mp / (ct.total / 1000.0),
        occ, scoreMaxDiff, maskAgreement);
    FILE* jf = std::fopen((outDir + "/metrics.json").c_str(), "w");
    if (jf) { std::fputs(json, jf); std::fclose(jf); }
    std::fputs(json, stdout);
    return 0;
}
