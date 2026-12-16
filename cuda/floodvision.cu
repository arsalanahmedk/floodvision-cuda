// FloodVision CUDA - GPU-Accelerated Intelligent Image Processing System
// COMP-460 Parallel and Distributed Computing (CCP), PAF-IAST
//
// Pipeline (identical mathematics on CPU reference and GPU):
//   1. 5x5 Gaussian blur          (shared-memory tiled kernel, halo exchange)
//   2. Learned water-score map    (MLP24, 13 rich-RGB+texture features,
//                                  trained on real Sen1Floods11 Sentinel-2 chips)
//   3. Score histogram            (privatised shared-memory histogram + atomics)
//   4. Otsu threshold             (host, from the 256-bin histogram)
//   5. Threshold -> binary mask
//   6. 3x3 majority cleanup x2    (shared-memory tiled kernel, two passes)
//   7. Sobel edge magnitude       (shared-memory tiled kernel)
//   8. Fused overlay              (flood highlight + strong-edge highlight)
//
// The same source builds two ways:
//   nvcc -O3 -std=c++17 floodvision.cu -o floodvision_cuda   (GPU + CPU reference)
//   g++  -O3 -std=c++17 -x c++ floodvision.cu -o floodvision_cpu (CPU reference only)
//
// Usage:
//   ./floodvision_cuda input.ppm output_dir [--block 16] [--repeat 3]
//                      [--threshold -1] [--cpu-only]  (MLP weights embedded)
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

// Learned MLP water model (real Sen1Floods11, official 252/89/90 splits):
// 13 features = rich RGB (8) + texture vs 6x-blurred RGB (5), standardised
// by mu/sd, 24 tanh hidden units. Weights embedded; identical host/device.
static const float kMu[13] = {0.048993364f, 0.037971705f, 0.01105094f, 0.33996534f, 0.080159627f, -0.021502728f, 0.10510176f, 0.02695954f, 0.0015187921f, -0.00029938627f, 5.2411346e-05f, 0.00042385474f, 0.0089429086f};
static const float kSd[13] = {0.075272344f, 0.056472007f, 0.030603638f, 0.11088698f, 0.043801501f, 0.046931468f, 0.12271667f, 0.05088079f, 0.021477489f, 0.01417046f, 0.01141771f, 0.015034213f, 0.012231772f};
static const float kW1[13*24] = {-0.035964616f, -0.12519811f, 0.20007749f, -0.84893841f, -0.078816235f, -0.37569612f, 0.23738335f, 0.38775209f, -0.13632995f, -0.44615638f, 0.037867654f, -0.072770625f, 0.065520264f, -0.86829305f, 0.1485692f, 0.1836777f, -0.074965492f, -0.34146896f, -0.67618918f, -0.53503931f, -0.65796685f, -0.33790013f, -0.60708731f, 0.4934046f, -0.049219314f, -0.3626568f, -0.37063009f, -0.96310776f, 0.023379434f, -0.095758453f, -0.30404916f, -0.1511962f, -0.34184664f, -0.48969829f, 0.30354503f, -0.25441933f, -0.026203878f, -0.34536412f, 0.027825771f, -0.12672068f, 0.42119816f, -0.065842211f, -0.50863624f, -0.15739661f, 0.50950891f, -0.62809038f, 0.091716312f, 0.37076893f, 0.17255257f, 0.86162597f, 0.39779127f, -0.18302177f, 0.37861419f, 0.44105154f, 0.1054136f, -0.012504307f, 0.14755337f, 0.19735427f, 0.38299543f, -0.94941443f, 0.26188573f, -0.41327676f, 0.08817967f, -0.32154629f, -0.26723969f, -0.62021524f, 0.55646688f, 0.53169858f, -0.3421098f, -0.35909411f, 0.35099429f, -0.18904506f, -0.39984587f, -0.45507026f, 0.42386827f, 1.0614532f, -0.053955946f, 0.16000453f, 0.39207932f, 0.4084838f, 0.057661865f, 0.14500773f, -0.031674687f, 1.2222501f, 0.2741262f, -0.79501581f, -0.9278177f, 0.040891171f, 0.35891274f, 0.29640177f, 0.31717211f, 1.0252299f, 0.39409208f, 0.015039758f, -0.27273661f, 0.64433211f, -1.0166001f, 0.97275025f, -0.1120657f, 0.015604461f, 0.30987346f, -1.0697913f, 0.45719406f, 0.40647915f, -0.35565299f, -0.011560231f, 0.16035296f, 0.65523362f, 0.087073021f, -0.65234917f, -0.50078988f, 0.2645379f, -0.1821346f, -0.11398172f, -0.10679446f, -0.93144816f, 0.50561523f, -0.075476646f, 0.32367089f, 0.35963255f, 0.47043008f, 0.36788759f, -0.14905658f, -1.3841307f, -0.31353158f, -0.031118849f, -1.0255852f, 0.23266768f, -0.42746586f, 0.043704242f, -0.39031073f, 1.0173101f, -0.13602826f, -0.93768138f, 0.84565312f, 0.76424712f, -0.15229785f, -0.11587983f, 0.063492298f, -0.53316844f, 1.026171f, -0.45694929f, -0.043236744f, -0.12560979f, 0.25060746f, -0.30685344f, 0.21928586f, -0.33409408f, 0.77798671f, -0.085412167f, 0.27440301f, -0.10014554f, -0.16949472f, -0.073142521f, -0.24570477f, -0.29498023f, -0.2999464f, -0.59046602f, 0.5509665f, -0.3087388f, -0.25218353f, -0.038795508f, 0.73011392f, -0.14763092f, -0.13030849f, -0.080482557f, -0.59441817f, 0.39037317f, -0.15726791f, -0.31655073f, -0.13862941f, -0.76964998f, -0.20979613f, -0.18362014f, -0.14517856f, -0.363507f, 0.46949533f, -0.36050776f, 0.064268813f, 0.21033952f, -0.20066053f, -0.76519769f, 0.37331575f, -0.21352611f, 0.31475365f, 0.013644336f, 0.28445581f, 0.016469624f, 0.17160866f, -0.22128926f, -0.71294874f, 0.57098657f, 0.52301323f, -0.5102675f, -0.12197941f, 0.039254151f, 0.45756954f, 0.0016667544f, -0.22360934f, 0.93047804f, -0.54832196f, 0.40702209f, 0.15991366f, 0.15257254f, 1.0560868f, 0.1758457f, -0.54383296f, -0.77491796f, 0.38211671f, -0.31025222f, -0.34265932f, -0.31567425f, -0.59081692f, -0.78924656f, -0.39998209f, 0.19443046f, 0.087609991f, 0.70597631f, -0.67074466f, -0.49720085f, 0.027271897f, -0.090168394f, -0.32245857f, -0.31665811f, -0.058536638f, -0.16394821f, -0.69488287f, -0.50232816f, -0.056464497f, -0.075302199f, 0.023474146f, -0.25178209f, 0.41563123f, 0.23719198f, 0.4713577f, -0.37283376f, 0.08505968f, -0.0086593721f, 0.093944952f, -0.45683005f, -0.71023697f, 0.26610965f, 0.072798714f, -0.020155905f, -0.038095683f, 0.37187162f, 0.28103006f, -1.0611346f, -0.25597686f, -0.5225932f, -0.75689352f, 0.21371445f, -0.12997881f, 0.6947639f, -1.1481587f, -0.34104246f, 0.93071389f, 0.35792646f, -0.041836094f, 0.26208931f, 0.11059793f, 0.62011385f, 0.28737894f, -0.20514631f, -0.35009167f, 0.1353772f, -0.35729432f, 0.16074184f, -0.36504242f, -0.12073323f, 0.074017301f, -0.36736831f, 0.50977916f, 0.47044179f, -0.16224225f, 0.17539971f, 0.25274935f, -0.76551205f, -0.4038341f, -0.16107634f, 0.38261288f, -0.26276976f, -0.31987068f, -0.30131423f, 0.38698921f, 0.14508098f, -0.22785322f, 0.58386475f, -0.47100893f, -0.54200917f, -0.73876858f, 0.45777008f, 0.42395031f, 0.11700321f, 0.61115593f, -0.2688311f, 0.19897877f, -0.32105139f, 0.18045862f, 0.084333703f, 0.96820927f, 0.28664941f, 0.51656181f, -0.71923554f, -0.54212683f, 0.32185051f, 0.72569466f, 0.67113119f, -0.06546618f, 0.079618759f, 0.03393136f, -0.14060088f};
static const float kB1[24] = {0.36787221f, 0.39079246f, -0.53505415f, 0.10850855f, 0.67223728f, -0.61625409f, 0.25042492f, 0.083706699f, 0.019264162f, 0.55667889f, -0.6920349f, 0.4614633f, -0.64042008f, 0.62404078f, 0.15114026f, 0.6239602f, -0.88348657f, -0.034563269f, -0.2650319f, -1.0503753f, 0.78171861f, 0.78504986f, -0.92866403f, -0.69536209f};
static const float kW2[24] = {-0.78138387f, -0.79727495f, 0.23635198f, 0.564107f, -1.035296f, -0.38072953f, -0.35820597f, 0.44411498f, -0.12054393f, 0.19032535f, 0.5815993f, -0.95127392f, -0.47832289f, 0.52363414f, -0.44366392f, -0.57432681f, 0.42586431f, 0.5087443f, -0.63802826f, -0.62491894f, -0.85146749f, 0.28897187f, -0.75904495f, -0.44690505f};
static const float kB2 = 0.059060179f;

FV_HD inline unsigned char clampByte(float x) {
    x = x < 0.f ? 0.f : (x > 255.f ? 255.f : x);
    return static_cast<unsigned char>(x + 0.5f);
}

FV_HD inline unsigned char waterScore(unsigned char R, unsigned char G,
                                     unsigned char B, unsigned char Rb,
                                     unsigned char Gb, unsigned char Bb,
                                     const float* mu, const float* sd,
                                     const float* W1, const float* b1,
                                     const float* W2, float b2) {
    float r = R / 255.f, g = G / 255.f, b = B / 255.f;
    float br = Rb / 255.f, bg = Gb / 255.f, bb = Bb / 255.f;
    float bright = (r + g + b) / 3.f;
    float mx = fmaxf(r, fmaxf(g, b)), mn = fminf(r, fminf(g, b));
    float dr = r - br, dg = g - bg, db = b - bb;
    float f[13] = {b - r, g - r, b - g, bright, mx - mn,
                   (g - b) / (g + b + 1e-6f), (b - r) / (b + r + 1e-6f),
                   2.f * g - r - b, dr, dg, db,
                   bright - (br + bg + bb) / 3.f,
                   (fabsf(dr) + fabsf(dg) + fabsf(db)) / 3.f};
    float z = b2;
    for (int j = 0; j < 24; ++j) {
        float h = b1[j];
        for (int i = 0; i < 13; ++i) h += ((f[i] - mu[i]) / sd[i]) * W1[i * 24 + j];
        z += tanhf(h) * W2[j];
    }
    return clampByte(255.f / (1.f + expf(-z)));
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

    // 1) Gaussian blur, clamped borders (+ 6 extra passes for texture feats)
    auto blurPass = [&](const std::vector<unsigned char>& in,
                        std::vector<unsigned char>& out) {
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                float acc[3] = {0, 0, 0};
                for (int ky = -2; ky <= 2; ++ky) {
                    int yy = std::min(H - 1, std::max(0, y + ky));
                    for (int kx = -2; kx <= 2; ++kx) {
                        int xx = std::min(W - 1, std::max(0, x + kx));
                        float wgt = kGaussHost[(ky + 2) * 5 + (kx + 2)];
                        const unsigned char* p = &in[(static_cast<size_t>(yy) * W + xx) * 3];
                        acc[0] += wgt * p[0]; acc[1] += wgt * p[1]; acc[2] += wgt * p[2];
                    }
                }
                unsigned char* q = &out[(static_cast<size_t>(y) * W + x) * 3];
                q[0] = clampByte(acc[0]); q[1] = clampByte(acc[1]); q[2] = clampByte(acc[2]);
            }
    };
    double s = nowMs();
    blurPass(img.rgb, o.blurred);
    t.blur = nowMs() - s;

    // 2) Water score (MLP13feat; large-scale blur = 6 more blur passes)
    s = nowMs();
    std::vector<unsigned char> bigA = o.blurred, bigB(N * 3);
    for (int pass = 0; pass < 6; ++pass) {
        blurPass(bigA, bigB);
        bigA.swap(bigB);
    }
    for (size_t i = 0; i < N; ++i)
        o.score[i] = waterScore(o.blurred[i*3], o.blurred[i*3+1], o.blurred[i*3+2],
                                bigA[i*3], bigA[i*3+1], bigA[i*3+2],
                                kMu, kSd, kW1, kB1, kW2, kB2);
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

    // 5) 3x3 majority cleanup x2 (as selected on validation split)
    s = nowMs();
    std::vector<unsigned char> majIn = mask0, majOut(N);
    for (int pass = 0; pass < 2; ++pass) {
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                int cnt = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    int yy = std::min(H - 1, std::max(0, y + dy));
                    for (int dx = -1; dx <= 1; ++dx) {
                        int xx = std::min(W - 1, std::max(0, x + dx));
                        if (majIn[static_cast<size_t>(yy) * W + xx]) ++cnt;
                    }
                }
                majOut[static_cast<size_t>(y) * W + x] = (cnt >= 5) ? 255 : 0;
            }
        majIn.swap(majOut);
    }
    o.mask = majIn;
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
__constant__ float c_mu[13];
__constant__ float c_sd[13];
__constant__ float c_W1[13 * 24];
__constant__ float c_b1[24];
__constant__ float c_W2[24];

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
                            const unsigned char* __restrict__ big,
                            unsigned char* __restrict__ score, int W, int H) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    size_t i = static_cast<size_t>(y) * W + x;  // consecutive threads -> coalesced
    score[i] = waterScore(blurred[i*3], blurred[i*3+1], blurred[i*3+2],
                          big[i*3], big[i*3+1], big[i*3+2],
                          c_mu, c_sd, c_W1, c_b1, c_W2, kB2);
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
    CUDA_CHECK(cudaMemcpyToSymbol(c_mu, kMu, sizeof(kMu)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_sd, kSd, sizeof(kSd)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_W1, kW1, sizeof(kW1)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_b1, kB1, sizeof(kB1)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_W2, kW2, sizeof(kW2)));

    // Pinned host buffers -> faster, truly asynchronous-capable transfers.
    unsigned char *hIn = nullptr, *hOverlay = nullptr;
    CUDA_CHECK(cudaMallocHost(&hIn, N * 3));
    CUDA_CHECK(cudaMallocHost(&hOverlay, N * 3));
    std::memcpy(hIn, img.rgb.data(), N * 3);

    unsigned char *dIn, *dBlur, *dBigA, *dBigB, *dScore, *dMask0, *dMask, *dEdges, *dOverlay;
    unsigned int* dHist;
    unsigned long long* dFlood;
    CUDA_CHECK(cudaMalloc(&dIn, N * 3));
    CUDA_CHECK(cudaMalloc(&dBlur, N * 3));
    CUDA_CHECK(cudaMalloc(&dBigA, N * 3));
    CUDA_CHECK(cudaMalloc(&dBigB, N * 3));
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
        double score = timed([&] {
            // large-scale texture blur: 6 extra blur passes, ping-pong buffers
            CUDA_CHECK(cudaMemcpy(dBigA, dBlur, N * 3, cudaMemcpyDeviceToDevice));
            for (int pass = 0; pass < 6; ++pass) {
                blurKernel<<<grid2d, block2d>>>(dBigA, dBigB, W, H);
                std::swap(dBigA, dBigB);
            }
            scoreKernel<<<grid2d, block2d>>>(dBlur, dBigA, dScore, W, H);
        });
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
        double maj = timed([&] {  // majority x2 via dEdges as ping-pong temp
            majorityKernel<<<grid2d, block2d>>>(dMask0, dEdges, W, H);
            majorityKernel<<<grid2d, block2d>>>(dEdges, dMask, W, H);
        });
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

    cudaFree(dIn); cudaFree(dBlur); cudaFree(dBigA); cudaFree(dBigB); cudaFree(dScore); cudaFree(dMask0);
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
            "       [--threshold -1|0..255] [--cpu-only]  (MLP weights embedded)\n",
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
        else if (a == "--weights" && i + 1 < argc) { ++i; /* embedded MLP; ignored */ }
        else die("unknown argument: " + a);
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
