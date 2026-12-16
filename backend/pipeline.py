"""FloodVision reference pipeline (NumPy).

Mirrors cuda/floodvision.cu exactly: same Gaussian weights, same learned
water-score features, same Otsu threshold, majority cleanup, Sobel edges and
overlay colours, so dashboard results match the CUDA program's output.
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

DEFAULT_WEIGHTS = [-0.35, 6.0, 3.0, 1.0, -1.2, -0.6]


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
    return {"weights": DEFAULT_WEIGHTS, "threshold": 128, "metrics": {}}


def gaussian_blur(img):
    """5x5 Gaussian blur with clamped (edge-replicated) borders."""
    padded = np.pad(img.astype(np.float32), ((2, 2), (2, 2), (0, 0)), mode="edge")
    out = np.zeros(img.shape, dtype=np.float32)
    h, w = img.shape[:2]
    for ky in range(5):
        for kx in range(5):
            out += GAUSS[ky, kx] * padded[ky:ky + h, kx:kx + w]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def pixel_features(img):
    """Five per-pixel features used by the learned water model.

    f1=(B-R)/255  f2=(G-R)/255  f3=(B-G)/255
    f4=brightness/255            f5=(max-min)/255 (saturation proxy)
    Returns float32 array of shape (H, W, 5).
    """
    f = img.astype(np.float32) / 255.0
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    return np.stack([b - r, g - r, b - g, (r + g + b) / 3.0,
                     f.max(axis=2) - f.min(axis=2)], axis=2)


def score_map(blurred, weights):
    feats = pixel_features(blurred)
    z = weights[0] + feats @ np.asarray(weights[1:], dtype=np.float32)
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


def process(img, weights=None, threshold=-1):
    """Run the full pipeline. threshold=-1 -> Otsu auto-threshold.

    Returns dict with blurred/score/mask/edges/overlay arrays, the threshold
    used, flood percentage and per-stage timings in milliseconds.
    """
    if weights is None:
        weights = load_model()["weights"]
    times = {}
    t0 = time.perf_counter()

    s = time.perf_counter(); blurred = gaussian_blur(img)
    times["blur"] = (time.perf_counter() - s) * 1000
    s = time.perf_counter(); score = score_map(blurred, weights)
    times["score"] = (time.perf_counter() - s) * 1000
    s = time.perf_counter()
    thr = otsu_threshold(score) if threshold is None or threshold < 0 else int(threshold)
    times["hist_otsu"] = (time.perf_counter() - s) * 1000
    s = time.perf_counter()
    mask0 = np.where(score > thr, 255, 0).astype(np.uint8)
    times["threshold"] = (time.perf_counter() - s) * 1000
    s = time.perf_counter(); mask = majority_cleanup(mask0)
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
