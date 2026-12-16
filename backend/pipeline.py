"""FloodVision reference pipeline (NumPy).

Mirrors cuda/floodvision.cu exactly: same Gaussian weights, same 13-feature
MLP water-score model (trained on real Sen1Floods11 Sentinel-2 chips,
official 252/89/90 hand-labeled splits), same Otsu threshold, majority
cleanup x2, Sobel edges and overlay colours, so dashboard results match
the CUDA program's output.
"""
import json
import time
from pathlib import Path

import numpy as np

GAUSS = np.array(
    [[1, 4, 7, 4, 1],
     [4, 16, 26, 16, 4],
     [7, 26, 41, 26, 7],
     [4, 16, 26, 16, 4],
     [1, 4, 7, 4, 1]], dtype=np.float32) / 273.0

EPS = 1e-6  # feature ratio epsilon, exactly as in training


def load_model(path=None):
    """Load trained weights/threshold from model.json if present."""
    candidates = []
    if path:
        candidates.append(Path(path))
    root = Path(__file__).resolve().parent.parent
    candidates += [root / "model.json", root / "results" / "model.json"]
    for c in candidates:
        if c.exists():
            return json.loads(c.read_text())
    raise FileNotFoundError("model.json not found (real Sen1Floods11 MLP)")


def gaussian_blur(img):
    """5x5 Gaussian blur with clamped (edge-replicated) borders."""
    padded = np.pad(img.astype(np.float32), ((2, 2), (2, 2), (0, 0)), mode="edge")
    out = np.zeros(img.shape, dtype=np.float32)
    h, w = img.shape[:2]
    for ky in range(5):
        for kx in range(5):
            out += GAUSS[ky, kx] * padded[ky:ky + h, kx:kx + w]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def pixel_features(blurred):
    """13 features exactly as trained (tools/train_real_v2.py + v3 texture).

    small = blurred/255; big = 6 extra Gaussian-blur passes on blurred.
    rich RGB (8): B-R, G-R, B-G, brightness, saturation,
                  (G-B)/(G+B+eps), (B-R)/(B+R+eps), 2G-R-B
    texture (5):  R,G,B minus big RGB, brightness minus big brightness,
                  mean |small-big|
    Returns float32 array of shape (H, W, 13).
    """
    small = blurred.astype(np.float32) / 255.0
    big_u8 = blurred
    for _ in range(6):
        big_u8 = gaussian_blur(big_u8)
    big = big_u8.astype(np.float32) / 255.0
    r, g, b = small[..., 0], small[..., 1], small[..., 2]
    bright = (r + g + b) / 3.0
    diff = small - big
    cols = [b - r, g - r, b - g, bright, small.max(axis=2) - small.min(axis=2),
            (g - b) / (g + b + EPS), (b - r) / (b + r + EPS), 2 * g - r - b,
            diff[..., 0], diff[..., 1], diff[..., 2],
            bright - big.mean(axis=2), np.abs(diff).mean(axis=2)]
    return np.stack(cols, axis=2).astype(np.float32)


def score_map(blurred, model):
    """MLP24 tanh forward pass; model = model.json dict (or its 'mlp')."""
    mlp = model["mlp"] if "mlp" in model else model
    feats = pixel_features(blurred)
    xn = ((feats - np.asarray(mlp["mu"], np.float32))
          / np.asarray(mlp["sd"], np.float32)).astype(np.float32)
    h = np.tanh(xn @ np.asarray(mlp["W1"], np.float32)
                + np.asarray(mlp["b1"], np.float32))
    z = h @ np.asarray(mlp["W2"], np.float32) + np.float32(mlp["b2"])
    prob = 1.0 / (1.0 + np.exp(-z))
    return np.clip(np.rint(prob * 255), 0, 255).astype(np.uint8)


def otsu_threshold(score):
    hist = np.bincount(score.ravel(), minlength=256).astype(np.float64)
    total = score.size
    levels = np.arange(256, dtype=np.float64)
    sum_total = (levels * hist).sum()
    w_b = np.cumsum(hist)
    w_f = total - w_b
    sum_b = np.cumsum(levels * hist)
    with np.errstate(invalid="ignore", divide="ignore"):
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        between = w_b * w_f * (m_b - m_f) ** 2
    between[~np.isfinite(between)] = -1
    return int(np.argmax(between))


def majority_cleanup(mask):
    """3x3 majority filter: pixel stays flood if >=5 of 9 neighbours are."""
    m = (mask > 0).astype(np.int32)
    padded = np.pad(m, 1, mode="edge")
    h, w = m.shape
    cnt = np.zeros_like(m)
    for dy in range(3):
        for dx in range(3):
            cnt += padded[dy:dy + h, dx:dx + w]
    return np.where(cnt >= 5, 255, 0).astype(np.uint8)


def sobel_edges(blurred):
    gray = (0.299 * blurred[..., 0] + 0.587 * blurred[..., 1]
            + 0.114 * blurred[..., 2]).astype(np.float32)
    p = np.pad(gray, 1, mode="edge")
    gx = (-p[:-2, :-2] - 2 * p[1:-1, :-2] - p[2:, :-2]
          + p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:])
    gy = (-p[:-2, :-2] - 2 * p[:-2, 1:-1] - p[:-2, 2:]
          + p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:])
    return np.clip(np.rint(np.sqrt(gx * gx + gy * gy) * 0.25), 0, 255).astype(np.uint8)


def make_overlay(img, mask, edges):
    out = img.astype(np.float32).copy()
    flood = mask > 0
    strong_edge = (~flood) & (edges > 180)
    blue = np.array([0, 170, 255], dtype=np.float32)
    yellow = np.array([255, 210, 0], dtype=np.float32)
    out[flood] = 0.35 * out[flood] + 0.65 * blue
    out[strong_edge] = 0.6 * out[strong_edge] + 0.4 * yellow
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def process(img, model=None, threshold=-1):
    """Run the full pipeline. threshold=-1 -> Otsu auto-threshold.

    Returns dict with blurred/score/mask/edges/overlay arrays, the threshold
    used, flood percentage and per-stage timings in milliseconds.
    """
    if model is None:
        model = load_model()
    times = {}
    t0 = time.perf_counter()

    s = time.perf_counter(); blurred = gaussian_blur(img)
    times["blur"] = (time.perf_counter() - s) * 1000
    s = time.perf_counter(); score = score_map(blurred, model)
    times["score"] = (time.perf_counter() - s) * 1000
    s = time.perf_counter()
    thr = otsu_threshold(score) if threshold is None or threshold < 0 else int(threshold)
    times["hist_otsu"] = (time.perf_counter() - s) * 1000
    s = time.perf_counter()
    mask0 = np.where(score > thr, 255, 0).astype(np.uint8)
    times["threshold"] = (time.perf_counter() - s) * 1000
    s = time.perf_counter(); mask = majority_cleanup(majority_cleanup(mask0))  # majority x2, as trained
    times["majority"] = (time.perf_counter() - s) * 1000
    s = time.perf_counter(); edges = sobel_edges(blurred)
    times["sobel"] = (time.perf_counter() - s) * 1000
    s = time.perf_counter(); overlay = make_overlay(img, mask, edges)
    times["overlay"] = (time.perf_counter() - s) * 1000
    times["total"] = (time.perf_counter() - t0) * 1000

    return {
        "blurred": blurred, "score": score, "mask": mask, "edges": edges,
        "overlay": overlay, "threshold": thr,
        "flood_percent": float((mask > 0).mean() * 100),
        "times_ms": times,
    }
