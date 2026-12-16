"""Train the FloodVision learned water-score model.

A logistic-regression pixel classifier (5 colour features) is trained with
full-batch gradient descent on the labelled training split, its decision
threshold is selected on the validation split by maximising mean IoU of the
full pipeline (blur -> score -> threshold -> majority cleanup), and final
metrics are reported on the held-out test split. The learned weights are the
exact values passed to the CUDA kernels via --weights / constant memory.

Usage: python tools/train_model.py
Outputs: model.json, results/training_metrics.json,
         results/training_curve.png, results/test_examples.png
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
import pipeline  # noqa: E402


def load_split(split):
    rows = list(csv.DictReader(open(ROOT / "data" / "manifest.csv")))
    items = []
    for r in rows:
        if r["split"] != split:
            continue
        img = np.asarray(Image.open(ROOT / "data" / "images" / f"{r['name']}.jpg")
                         .convert("RGB"))
        mask = np.asarray(Image.open(ROOT / "data" / "masks" / f"{r['name']}.png")) > 0
        items.append((r["name"], img, mask))
    return items


def sample_pixels(items, rng, per_image=6000):
    """Balanced positive/negative pixel samples from blurred images."""
    xs, ys = [], []
    for _, img, mask in items:
        feats = pipeline.pixel_features(pipeline.gaussian_blur(img)).reshape(-1, 5)
        labels = mask.ravel()
        pos = np.flatnonzero(labels)
        neg = np.flatnonzero(~labels)
        take_pos = rng.choice(pos, size=min(per_image // 2, len(pos)), replace=False)
        take_neg = rng.choice(neg, size=min(per_image // 2, len(neg)), replace=False)
        idx = np.concatenate([take_pos, take_neg])
        xs.append(feats[idx])
        ys.append(labels[idx].astype(np.float32))
    return np.vstack(xs), np.concatenate(ys)


def train_logistic(x, y, epochs=400, lr=0.6, l2=1e-4):
    rng = np.random.default_rng(7)
    w = rng.normal(0, 0.05, size=6).astype(np.float64)
    history = []
    xb = np.hstack([np.ones((len(x), 1)), x]).astype(np.float64)
    for epoch in range(epochs):
        z = xb @ w
        p = 1.0 / (1.0 + np.exp(-z))
        grad = xb.T @ (p - y) / len(y) + l2 * np.r_[0, w[1:]]
        w -= lr * grad
        if epoch % 20 == 0 or epoch == epochs - 1:
            loss = -np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))
            acc = np.mean((p > 0.5) == (y > 0.5))
            history.append({"epoch": epoch, "loss": float(loss), "accuracy": float(acc)})
    return w, history


def evaluate(items, weights, threshold):
    """Full-pipeline segmentation metrics. threshold=-1 -> Otsu per image."""
    ious, dices = [], []
    tp = fp = fn = tn = 0
    for _, img, mask in items:
        pred = pipeline.process(img, weights, threshold)["mask"] > 0
        inter = np.logical_and(pred, mask).sum()
        union = np.logical_or(pred, mask).sum()
        ious.append(inter / union if union else 1.0)
        dices.append(2 * inter / (pred.sum() + mask.sum()) if pred.sum() + mask.sum() else 1.0)
        tp += int(np.logical_and(pred, mask).sum())
        fp += int(np.logical_and(pred, ~mask).sum())
        fn += int(np.logical_and(~pred, mask).sum())
        tn += int(np.logical_and(~pred, ~mask).sum())
    return {
        "mean_iou": float(np.mean(ious)), "mean_dice": float(np.mean(dices)),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "pixel_accuracy": (tp + tn) / (tp + fp + fn + tn),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def main():
    rng = np.random.default_rng(42)
    train, val, test = load_split("train"), load_split("val"), load_split("test")
    print(f"Splits: train={len(train)} val={len(val)} test={len(test)}")

    x, y = sample_pixels(train, rng)
    print(f"Training pixels: {len(y)} (positive {int(y.sum())})")
    w, history = train_logistic(x, y)
    weights = [float(v) for v in w]
    print("Learned weights [bias, B-R, G-R, B-G, brightness, saturation]:")
    print("  " + ", ".join(f"{v:.4f}" for v in weights))

    # Threshold selection on validation split (full pipeline IoU)
    sweep = []
    for thr in range(60, 201, 10):
        m = evaluate(val, weights, thr)
        sweep.append({"threshold": thr, "val_mean_iou": m["mean_iou"]})
    best = max(sweep, key=lambda s: s["val_mean_iou"])
    threshold = best["threshold"]
    print(f"Best validation threshold: {threshold} (IoU {best['val_mean_iou']:.4f})")

    test_trained = evaluate(test, weights, threshold)
    test_otsu = evaluate(test, weights, -1)
    val_metrics = evaluate(val, weights, threshold)
    print(f"TEST trained-threshold: IoU {test_trained['mean_iou']:.4f} "
          f"Dice {test_trained['mean_dice']:.4f} "
          f"P {test_trained['precision']:.4f} R {test_trained['recall']:.4f}")
    print(f"TEST Otsu auto-threshold: IoU {test_otsu['mean_iou']:.4f} "
          f"Dice {test_otsu['mean_dice']:.4f}")

    model = {
        "weights": weights,
        "threshold": threshold,
        "feature_names": ["bias", "B-R", "G-R", "B-G", "brightness", "saturation"],
        "dataset": {"scenes": len(train) + len(val) + len(test),
                    "train": len(train), "val": len(val), "test": len(test),
                    "training_pixels": int(len(y))},
        "metrics": {"val": val_metrics, "test_trained_threshold": test_trained,
                    "test_otsu": test_otsu},
    }
    (ROOT / "model.json").write_text(json.dumps(model, indent=2))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "training_metrics.json").write_text(json.dumps(
        {"history": history, "threshold_sweep": sweep, "model": model}, indent=2))

    # --- figures -----------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot([h["epoch"] for h in history], [h["loss"] for h in history],
                 color="#0b6fa4", lw=2)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Binary cross-entropy")
    axes[0].set_title("Training loss"); axes[0].grid(alpha=0.3)
    axes[1].plot([s["threshold"] for s in sweep],
                 [s["val_mean_iou"] for s in sweep], marker="o", color="#0b6fa4")
    axes[1].axvline(threshold, color="#e4572e", ls="--",
                    label=f"selected = {threshold}")
    axes[1].set_xlabel("Decision threshold (0-255)"); axes[1].set_ylabel("Val mean IoU")
    axes[1].set_title("Threshold selection"); axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "training_curve.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for row, (name, img, mask) in enumerate(test[:3]):
        out = pipeline.process(img, weights, threshold)
        for col, (title, arr, cmap) in enumerate([
                ("Input aerial image", img, None),
                ("Ground-truth flood", mask, "Blues"),
                ("Predicted mask", out["mask"], "Blues"),
                ("Overlay highlight", out["overlay"], None)]):
            axes[row, col].imshow(arr, cmap=cmap)
            axes[row, col].set_title(f"{name} - {title}" if row == 0 else title,
                                     fontsize=10)
            axes[row, col].axis("off")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "test_examples.png", dpi=140)
    plt.close(fig)
    print("Saved model.json, results/training_metrics.json, figures.")


if __name__ == "__main__":
    main()
