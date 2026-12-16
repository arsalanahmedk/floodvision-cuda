"""Generate the FloodVision labelled aerial benchmark dataset.

Real flood datasets (FloodNet ~12 GB, Sen1Floods11) are too large to bundle
with a course submission, so this generator procedurally creates realistic
aerial scenes - fields, roads, buildings (including blue roofs, a classic
false-positive source), trees, shadows and flooded regions - with exact
pixel-level ground-truth masks. The pipeline accepts any real aerial/satellite
image at run time; see report for dataset discussion and references.

Usage: python tools/generate_dataset.py [--count 72] [--size 320] [--seed 42]
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent


def smooth_noise(rng, h, w, scale):
    """Low-frequency random field via upscaled coarse noise."""
    ch, cw = max(2, h // scale), max(2, w // scale)
    coarse = rng.random((ch, cw)).astype(np.float32)
    img = Image.fromarray((coarse * 255).astype(np.uint8)).resize(
        (w, h), Image.BICUBIC)
    return np.asarray(img, dtype=np.float32) / 255.0


FIELD_COLOURS = [(86, 128, 54), (112, 150, 62), (140, 160, 74), (168, 150, 84),
                 (128, 104, 62), (96, 118, 48), (154, 132, 70), (74, 110, 58)]
ROOF_COLOURS = [(150, 84, 66), (120, 120, 124), (96, 108, 128), (70, 96, 140),
                (170, 160, 148), (110, 74, 58)]
WATER_COLOURS = [(28, 84, 140), (24, 104, 150), (36, 116, 138), (52, 104, 116),
                 (74, 96, 92), (44, 78, 128)]  # incl. muddy/teal flood water


def make_scene(rng, size):
    h = w = size
    img = np.zeros((h, w, 3), dtype=np.float32)

    # --- agricultural / land parcels -------------------------------------
    y = 0
    while y < h:
        ph = rng.integers(size // 8, size // 3)
        x = 0
        while x < w:
            pw = rng.integers(size // 8, size // 3)
            colour = np.array(FIELD_COLOURS[rng.integers(len(FIELD_COLOURS))],
                              dtype=np.float32)
            colour *= rng.uniform(0.85, 1.12)
            img[y:y + ph, x:x + pw] = colour
            x += pw
        y += ph
    texture = 0.82 + 0.36 * smooth_noise(rng, h, w, 6)[..., None]
    img *= texture

    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(pil, "RGBA")

    # --- roads ------------------------------------------------------------
    for _ in range(rng.integers(2, 5)):
        if rng.random() < 0.5:
            yy = rng.integers(0, h); width = rng.integers(5, 11)
            draw.line([(0, yy), (w, yy + rng.integers(-30, 31))],
                      fill=(104, 104, 108, 255), width=int(width))
        else:
            xx = rng.integers(0, w); width = rng.integers(5, 11)
            draw.line([(xx, 0), (xx + rng.integers(-30, 31), h)],
                      fill=(98, 98, 102, 255), width=int(width))

    # --- buildings (blue/grey roofs are hard negatives for water) ---------
    for _ in range(rng.integers(14, 42)):
        bw, bh = rng.integers(8, 30), rng.integers(8, 26)
        x, y = rng.integers(0, w - bw), rng.integers(0, h - bh)
        colour = ROOF_COLOURS[rng.integers(len(ROOF_COLOURS))]
        draw.rectangle([x + 2, y + 3, x + bw + 2, y + bh + 3],
                       fill=(40, 44, 48, 120))           # shadow
        draw.rectangle([x, y, x + bw, y + bh], fill=colour + (255,))

    # --- tree canopy -------------------------------------------------------
    for _ in range(rng.integers(30, 90)):
        r = rng.integers(4, 13)
        x, y = rng.integers(0, w), rng.integers(0, h)
        shade = int(rng.integers(38, 78))
        draw.ellipse([x - r, y - r, x + r, y + r],
                     fill=(shade // 2, shade + 34, shade // 2, 235))

    img = np.asarray(pil, dtype=np.float32)

    # --- flood mask: meandering river + pooled lowland regions ------------
    field = smooth_noise(rng, h, w, 28) * 0.75 + smooth_noise(rng, h, w, 9) * 0.25
    coverage = rng.uniform(0.07, 0.34)
    mask = field > np.quantile(field, 1 - coverage)
    # river band
    phase, amp = rng.uniform(0, 6.28), rng.uniform(0.08, 0.2) * w
    centre = w * rng.uniform(0.25, 0.75) + amp * np.sin(
        np.linspace(0, rng.uniform(2.5, 5), h) + phase)
    half = rng.uniform(0.02, 0.055) * w * (1 + 0.5 * np.sin(np.linspace(0, 9, h)))
    xs = np.arange(w)[None, :]
    mask |= np.abs(xs - centre[:, None]) < half[:, None]

    # --- paint water with depth variation + muddy shoreline ---------------
    water = np.array(WATER_COLOURS[rng.integers(len(WATER_COLOURS))],
                     dtype=np.float32)
    depth = 0.72 + 0.55 * smooth_noise(rng, h, w, 12)[..., None]
    streaks = 0.94 + 0.12 * smooth_noise(rng, h, w, 3)[..., None]
    water_img = np.clip(water * depth * streaks, 0, 255)
    # shoreline ring (dilated mask minus mask) gets wet-mud colour
    dilated = mask.copy()
    for _ in range(2):  # 3x3 dilation, twice (no scipy dependency)
        p = np.pad(dilated, 1, mode="edge")
        dilated = np.zeros_like(mask)
        for dy in range(3):
            for dx in range(3):
                dilated |= p[dy:dy + h, dx:dx + w]
    ring = dilated & ~mask
    img[ring] = img[ring] * 0.55 + np.array([96, 78, 54], dtype=np.float32) * 0.45
    img[mask] = water_img[mask]

    # --- cloud/building shadows: dark blue-grey hard negatives ------------
    shadow_field = smooth_noise(rng, h, w, 40)
    shadow = shadow_field > np.quantile(shadow_field, 0.93)
    img[shadow & ~mask] *= np.array([0.52, 0.58, 0.72], dtype=np.float32)

    # --- sensor noise + slight optical blur --------------------------------
    img += rng.normal(0, 5.5, img.shape).astype(np.float32)
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    pil = pil.filter(ImageFilter.GaussianBlur(radius=0.7))
    return pil, (mask.astype(np.uint8) * 255)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=72)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    img_dir = ROOT / "data" / "images"
    mask_dir = ROOT / "data" / "masks"
    sample_dir = ROOT / "data" / "samples"
    for d in (img_dir, mask_dir, sample_dir):
        d.mkdir(parents=True, exist_ok=True)

    order = rng.permutation(args.count)
    n_train = int(args.count * 0.61)
    n_val = int(args.count * 0.195)
    split_of = {}
    for rank, idx in enumerate(order):
        split_of[idx] = "train" if rank < n_train else (
            "val" if rank < n_train + n_val else "test")

    rows = []
    for i in range(args.count):
        scene_rng = np.random.default_rng(args.seed * 1000 + i)
        image, mask = make_scene(scene_rng, args.size)
        name = f"scene_{i:03d}"
        image.save(img_dir / f"{name}.jpg", quality=88)
        Image.fromarray(mask).save(mask_dir / f"{name}.png")
        rows.append({"name": name, "split": split_of[i],
                     "flood_percent": round(float((mask > 0).mean() * 100), 2)})

    with open(ROOT / "data" / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "split", "flood_percent"])
        writer.writeheader()
        writer.writerows(rows)

    # Large demo samples (for CPU/GPU scaling + live demonstration)
    for size, tag in [(1024, "sample_1024"), (2048, "sample_2048")]:
        image, mask = make_scene(np.random.default_rng(args.seed + size), size)
        image.save(sample_dir / f"{tag}.jpg", quality=90)
        Image.fromarray(mask).save(sample_dir / f"{tag}_mask.png")
        image.save(sample_dir / f"{tag}.ppm")  # direct CUDA CLI input

    counts = {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")}
    print(f"Dataset written: {args.count} scenes {args.size}x{args.size} {counts}")
    print(f"Samples: {sample_dir}/sample_1024.jpg/.ppm, sample_2048.jpg/.ppm")


if __name__ == "__main__":
    main()
