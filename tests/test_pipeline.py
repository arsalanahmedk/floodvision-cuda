"""Correctness tests. Run: python tests/test_pipeline.py  (or pytest)."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
import pipeline  # noqa: E402


def test_otsu_bimodal():
    score = np.concatenate([np.full(5000, 40, np.uint8),
                            np.full(5000, 210, np.uint8)])
    thr = pipeline.otsu_threshold(score.reshape(100, 100))
    assert 40 <= thr < 210, thr


def test_water_scores_higher_than_land():
    model = pipeline.load_model()
    water = np.array([[[28, 96, 150]]], dtype=np.uint8)
    land = np.array([[[96, 128, 54]]], dtype=np.uint8)
    assert pipeline.score_map(water, model["weights"])[0, 0] > 180
    assert pipeline.score_map(land, model["weights"])[0, 0] < 80


def test_majority_removes_isolated_pixel():
    mask = np.zeros((9, 9), np.uint8)
    mask[4, 4] = 255
    assert pipeline.majority_cleanup(mask).max() == 0
    block = np.zeros((9, 9), np.uint8)
    block[3:6, 3:6] = 255
    assert pipeline.majority_cleanup(block)[4, 4] == 255


def test_full_pipeline_on_sample():
    model = pipeline.load_model()
    img = np.asarray(Image.open(ROOT / "data/samples/sample_1024.jpg").convert("RGB"))
    gt = np.asarray(Image.open(ROOT / "data/samples/sample_1024_mask.png")) > 0
    out = pipeline.process(img, model["weights"], model["threshold"])
    pred = out["mask"] > 0
    iou = (pred & gt).sum() / (pred | gt).sum()
    assert iou > 0.85, iou
    assert abs(out["flood_percent"] - gt.mean() * 100) < 3.0


def test_model_metrics_are_sane():
    model = json.loads((ROOT / "model.json").read_text())
    m = model["metrics"]["test_trained_threshold"]
    assert 0.7 < m["mean_iou"] < 0.99
    assert len(model["weights"]) == 6


def test_cpp_cpu_matches_python():
    """The compiled C++ CPU reference must agree with the NumPy pipeline."""
    model = pipeline.load_model()
    weights = ",".join(f"{w:.6f}" for w in model["weights"])
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        binary = td / "floodvision_cpu"
        build = subprocess.run(
            ["g++", "-O2", "-std=c++17", "-x", "c++",
             str(ROOT / "cuda/floodvision.cu"), "-o", str(binary)],
            capture_output=True, text=True)
        assert build.returncode == 0, build.stderr
        proc = subprocess.run(
            [str(binary), str(ROOT / "data/samples/sample_1024.ppm"),
             str(td / "out"), "--repeat", "1", "--weights", weights,
             "--threshold", str(model["threshold"])],
            capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
        metrics = json.loads((td / "out/metrics.json").read_text())
        cpp_mask = np.asarray(Image.open(td / "out/mask.pgm")) > 0
        cpp_score = np.asarray(Image.open(td / "out/score.pgm")).astype(int)

    # Same PPM pixels the C++ binary read (JPG recompression would differ)
    img = np.asarray(Image.open(ROOT / "data/samples/sample_1024.ppm").convert("RGB"))
    out = pipeline.process(img, model["weights"], model["threshold"])
    agreement = (cpp_mask == (out["mask"] > 0)).mean() * 100
    score_diff = np.abs(cpp_score - out["score"].astype(int)).max()
    assert agreement > 99.5, agreement
    assert score_diff <= 2, score_diff
    assert abs(metrics["flood_percent"] - out["flood_percent"]) < 0.5


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
