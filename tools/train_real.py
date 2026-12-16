#!/usr/bin/env python3
"""Train FloodVision water-score model on REAL Sen1Floods11 data.

Downloads a subset of the official hand-labeled Sentinel-2 chips
(S2Hand) + labels (LabelHand) from the public GCS bucket, trains the
same logistic model form as backend/pipeline.py, selects the threshold
on the validation split, and evaluates on the held-out test split.
Also evaluates the previous synthetic-trained weights on the same real
test chips for an honest comparison.

RGB conversion: reflectance = uint16 / 10000, clip to [0, 0.35],
scale linearly to [0, 255], round to uint8.
Bands: index 1 = B2 Blue, 2 = B3 Green, 3 = B4 Red.
Features (on the Gaussian-blurred RGB, exactly as the deployed
pipeline computes them): [B-R, G-R, B-G, brightness, saturation]
on 0..1 RGB, plus bias. Labels: 1 = water, 0 = not water, -1 excluded.

Outputs: results/real_training_metrics.json,
         data/real/real_sample.jpg, data/real/real_sample_mask.png
Does NOT overwrite model.json.
"""
import csv
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from pipeline import gaussian_blur, majority_cleanup, otsu_threshold, pixel_features  # noqa: E402

BASE = ("https://storage.googleapis.com/sen1floods11/v1.1/data/"
        "flood_events/HandLabeled")
SPLITS = {"train": ("flood_train_data.csv", 100),
          "valid": ("flood_valid_data.csv", 35),
          "test": ("flood_test_data.csv", 35)}
OLD_WEIGHTS = [-0.252828, 6.859419, 1.652764, 5.135217, -0.159275, 0.070616]
OLD_THRESHOLD = 130
RNG = np.random.default_rng(42)


def chip_ids(csv_name, limit):
    path = ROOT / "data" / "real" / "splits" / csv_name
    ids = []
    with open(path) as fh:
        for row in csv.reader(fh):
            if row:
                ids.append(row[0].replace("_S1Hand.tif", ""))
    return ids[:limit]


def download_one(args):
    split, cid = args
    out_dir = ROOT / "data" / "real" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    ok = True
    for kind in ("S2Hand", "LabelHand"):
        dest = out_dir / f"{cid}_{kind}.tif"
        if dest.exists() and dest.stat().st_size > 0:
            continue
        url = f"{BASE}/{kind}/{cid}_{kind}.tif"
        try:
            urllib.request.urlretrieve(url, dest)
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL {url}: {exc}")
            ok = False
    return split, cid, ok


def load_chip(split, cid):
    """Return (rgb uint8 HxWx3, label int16 HxW) or None."""
    d = ROOT / "data" / "real" / split
    try:
        s2 = tifffile.imread(d / f"{cid}_S2Hand.tif")
        lab = tifffile.imread(d / f"{cid}_LabelHand.tif")
    except Exception as exc:  # noqa: BLE001
        print(f"LOAD FAIL {split}/{cid}: {exc}")
        return None
    if s2.ndim != 3:
        print(f"SHAPE FAIL {split}/{cid}: {s2.shape}")
        return None
    # tifffile may give (bands,H,W) or (H,W,bands); normalise to H,W,bands
    if s2.shape[0] == 13 and s2.shape[1] > 13:
        s2 = np.moveaxis(s2, 0, -1)
    if s2.shape[2] < 4:
        print(f"BAND FAIL {split}/{cid}: {s2.shape}")
        return None
    rgb16 = s2[:, :, [3, 2, 1]].astype(np.float32)  # R,G,B
    refl = np.clip(rgb16 / 10000.0, 0.0, 0.35)
    rgb = np.clip(np.rint(refl / 0.35 * 255.0), 0, 255).astype(np.uint8)
    lab = np.asarray(lab).reshape(rgb.shape[:2]).astype(np.int16)
    return rgb, lab


def score_from_feats(feats, weights):
    z = weights[0] + feats @ np.asarray(weights[1:], dtype=np.float32)
    prob = 1.0 / (1.0 + np.exp(-z))
    return np.clip(np.rint(prob * 255), 0, 255).astype(np.uint8)


def chip_metrics(pred_mask, label):
    valid = label >= 0
    y = (label == 1) & valid
    p = pred_mask & valid
    tp = int((p & y).sum()); fp = int((p & ~y).sum())
    fn = int((~p & y).sum()); tn = int((~p & ~y & valid).sum())
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0
    dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    return {"iou": iou, "dice": dice, "precision": prec,
            "recall": rec, "pixel_accuracy": acc}


def mean_metrics(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def evaluate(chips, weights, mode, threshold=None):
    """Per-chip metrics with majority cleanup, mirroring the pipeline."""
    rows = []
    for rgb, lab in chips:
        blurred = gaussian_blur(rgb)
        score = score_from_feats(pixel_features(blurred), weights)
        thr = otsu_threshold(score) if mode == "otsu" else threshold
        mask = majority_cleanup(np.where(score > thr, 255, 0).astype(np.uint8)) > 0
        rows.append(chip_metrics(mask, lab))
    return mean_metrics(rows)


def main():
    # ---- 1. download subset ----
    jobs, wanted = [], {}
    for split, (csv_name, limit) in SPLITS.items():
        ids = chip_ids(csv_name, limit)
        wanted[split] = ids
        jobs += [(split, cid) for cid in ids]
    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(download_one, jobs))
    downloaded = {s: [c for sp, c, ok in results if sp == s and ok]
                  for s in SPLITS}
    for s in SPLITS:
        print(f"{s}: downloaded {len(downloaded[s])}/{len(wanted[s])}")

    # ---- 2. load chips ----
    data = {}
    for split in SPLITS:
        chips = []
        for cid in downloaded[split]:
            loaded = load_chip(split, cid)
            if loaded is not None:
                chips.append((cid, loaded[0], loaded[1]))
        data[split] = chips
        print(f"{split}: loaded {len(chips)} chips")

    # ---- 3. balanced pixel sampling from train ----
    pos, neg = [], []
    per_chip = 6000
    for cid, rgb, lab in data["train"]:
        feats = pixel_features(gaussian_blur(rgb)).reshape(-1, 5)
        y = lab.ravel()
        for cls, bucket in ((1, pos), (0, neg)):
            idx = np.flatnonzero(y == cls)
            if len(idx) > per_chip:
                idx = RNG.choice(idx, per_chip, replace=False)
            bucket.append(feats[idx])
    pos = np.concatenate(pos); neg = np.concatenate(neg)
    n = min(len(pos), len(neg), 200_000)
    X = np.concatenate([pos[RNG.choice(len(pos), n, replace=False)],
                        neg[RNG.choice(len(neg), n, replace=False)]])
    y = np.concatenate([np.ones(n), np.zeros(n)]).astype(np.float64)
    print(f"training pixels: {len(X)} ({n} water / {n} not water)")
    Xb = np.concatenate([np.ones((len(X), 1)), X.astype(np.float64)], axis=1)

    # ---- 4. logistic regression via IRLS (Newton) with light L2 ----
    w = np.zeros(6)
    lam = 1e-4 * len(X)
    for it in range(30):
        z = Xb @ w
        p = 1.0 / (1.0 + np.exp(-z))
        g = Xb.T @ (p - y) + lam * np.r_[0, w[1:]]
        s = np.maximum(p * (1 - p), 1e-9)
        H = (Xb * s[:, None]).T @ Xb + lam * np.diag([0, 1, 1, 1, 1, 1])
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            print(f"IRLS converged at iteration {it + 1}")
            break
    weights = [float(v) for v in w]
    print("new weights:", [round(v, 6) for v in weights])

    # ---- 5. threshold sweep on valid (mean IoU, with cleanup) ----
    valid_chips = [(rgb, lab) for _, rgb, lab in data["valid"]]
    valid_scores = []
    for rgb, lab in valid_chips:
        score = score_from_feats(pixel_features(gaussian_blur(rgb)), weights)
        valid_scores.append((score, lab))
    best_thr, best_iou = None, -1.0
    for thr in range(20, 241, 5):
        rows = []
        for score, lab in valid_scores:
            mask = majority_cleanup(
                np.where(score > thr, 255, 0).astype(np.uint8)) > 0
            rows.append(chip_metrics(mask, lab)["iou"])
        m = float(np.mean(rows))
        if m > best_iou:
            best_iou, best_thr = m, thr
    print(f"chosen threshold {best_thr} (valid mean IoU {best_iou:.4f})")

    # ---- 6. evaluate ----
    test_chips = [(rgb, lab) for _, rgb, lab in data["test"]]
    out = {
        "dataset": "Sen1Floods11 v1.1 hand-labeled (Sentinel-2 S2Hand + LabelHand)",
        "source_bucket": "gs://sen1floods11/v1.1/data/flood_events/HandLabeled/",
        "chips_requested": {s: len(wanted[s]) for s in SPLITS},
        "chips_downloaded": {s: len(downloaded[s]) for s in SPLITS},
        "chips_loaded": {s: len(data[s]) for s in SPLITS},
        "rgb_conversion": ("reflectance = uint16/10000; clip [0,0.35]; "
                           "uint8 = round(reflectance/0.35*255); "
                           "bands R=B4(idx3) G=B3(idx2) B=B2(idx1)"),
        "features": "[B-R, G-R, B-G, brightness, saturation] on blurred 0..1 RGB + bias",
        "training_pixels": int(len(X)),
        "training_pixels_per_class": int(n),
        "weights": weights,
        "threshold": int(best_thr),
        "valid_trained": evaluate(valid_chips, weights, "trained", best_thr),
        "valid_otsu": evaluate(valid_chips, weights, "otsu"),
        "test_trained": evaluate(test_chips, weights, "trained", best_thr),
        "test_otsu": evaluate(test_chips, weights, "otsu"),
        "old_weights": OLD_WEIGHTS,
        "old_threshold": OLD_THRESHOLD,
        "test_old_weights": evaluate(test_chips, OLD_WEIGHTS, "trained",
                                     OLD_THRESHOLD),
        "test_old_weights_otsu": evaluate(test_chips, OLD_WEIGHTS, "otsu"),
    }
    for k in ("valid_trained", "valid_otsu", "test_trained", "test_otsu",
              "test_old_weights", "test_old_weights_otsu"):
        print(k, {m: round(v, 4) for m, v in out[k].items()})

    # ---- 7. real sample chip: clear flooding, good model agreement ----
    best = None
    for cid, rgb, lab in data["test"]:
        valid = lab >= 0
        flood_pct = float(((lab == 1) & valid).sum() / max(valid.sum(), 1) * 100)
        if not (8.0 <= flood_pct <= 45.0):
            continue
        score = score_from_feats(pixel_features(gaussian_blur(rgb)), weights)
        mask = majority_cleanup(
            np.where(score > best_thr, 255, 0).astype(np.uint8)) > 0
        iou = chip_metrics(mask, lab)["iou"]
        if best is None or iou > best[0]:
            best = (iou, cid, rgb, lab, flood_pct)
    if best is None:  # fall back to highest flood fraction
        cid, rgb, lab = max(
            data["test"],
            key=lambda c: float(((c[2] == 1)).mean()))
        valid = lab >= 0
        flood_pct = float(((lab == 1) & valid).sum() / max(valid.sum(), 1) * 100)
        best = (None, cid, rgb, lab, flood_pct)
    iou, cid, rgb, lab, flood_pct = best
    Image.fromarray(rgb).resize((1024, 1024), Image.LANCZOS).save(
        ROOT / "data" / "real" / "real_sample.jpg", quality=92)
    mask_png = np.where(lab == 1, 255, 0).astype(np.uint8)
    Image.fromarray(mask_png).resize((1024, 1024), Image.NEAREST).save(
        ROOT / "data" / "real" / "real_sample_mask.png")
    out["sample_chip"] = {
        "chip_id": cid,
        "event": cid.rsplit("_", 1)[0],
        "true_flood_percent": flood_pct,
        "model_iou_on_chip": iou,
        "files": ["data/real/real_sample.jpg",
                  "data/real/real_sample_mask.png"],
    }
    print("sample chip:", out["sample_chip"])

    dest = ROOT / "results" / "real_training_metrics.json"
    dest.write_text(json.dumps(out, indent=2))
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
