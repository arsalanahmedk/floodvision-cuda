"""Convert images between PNG/JPG and the PPM/PGM formats used by the CUDA CLI.

Usage:
  python tools/convert.py input.jpg output.ppm
  python tools/convert.py overlay.ppm overlay.png
"""
import sys
from pathlib import Path

from PIL import Image


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    img = Image.open(src)
    if dst.suffix.lower() == ".ppm":
        img = img.convert("RGB")
    elif dst.suffix.lower() == ".pgm":
        img = img.convert("L")
    img.save(dst)
    print(f"{src} -> {dst} ({img.size[0]}x{img.size[1]})")


if __name__ == "__main__":
    main()
