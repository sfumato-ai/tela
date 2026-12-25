"""Compare two renders pixel for pixel: PSNR, mean and worst channel difference.

  python3 scripts/compare_images.py <a.png> <b.png>
"""

import argparse
import pathlib

import numpy as np
from PIL import Image


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=pathlib.Path)
    ap.add_argument("b", type=pathlib.Path)
    args = ap.parse_args()

    a = np.asarray(Image.open(args.a).convert("RGB"), dtype=np.float64)
    b = np.asarray(Image.open(args.b).convert("RGB"), dtype=np.float64)
    if a.shape != b.shape:
        raise SystemExit(f"{args.a} is {a.shape} and {args.b} is {b.shape}")

    diff = np.abs(a - b)
    mse = float((diff**2).mean())
    psnr = float("inf") if mse == 0.0 else 10.0 * np.log10(255.0**2 / mse)
    within = [int((diff <= t).sum()) for t in (1, 2, 4, 8)]
    total = diff.size
    print(f"{a.shape[1]}x{a.shape[0]}  psnr={psnr:.2f} dB  mean={diff.mean():.3f}  worst={diff.max():.0f}")
    for t, count in zip((1, 2, 4, 8), within):
        print(f"  within {t:2d}: {100.0 * count / total:6.2f}%")


if __name__ == "__main__":
    main()
