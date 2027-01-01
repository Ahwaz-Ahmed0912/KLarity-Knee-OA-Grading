"""SYNTHETIC test data only -- never used for results. Builds a fake K3/K4 layout under <root>/data/raw so the
whole pipeline can be smoke-tested before the real datasets arrive. Images are noise plus a dark horizontal
'joint space' band whose width depends on the fake grade, so models have something learnable.

    python scripts/make_synthetic.py --root <tmp project copy> --n 40
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def fake_knee(grade: int, rng, size=224) -> np.ndarray:
    img = rng.normal(150, 20, (size, size))
    gap = 26 - 5 * grade + rng.normal(0, 1.5)  # narrower "joint space" for higher grade
    c = size // 2 + int(rng.normal(0, 3))
    img[int(c - gap / 2):int(c + gap / 2), :] -= 70
    img += 15 * grade * (rng.random((size, size)) > 0.97)  # "osteophyte" speckle
    return np.clip(cv2.GaussianBlur(img, (5, 5), 0), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--n", type=int, default=40, help="images per grade per split")
    a = ap.parse_args()
    root = Path(a.root)
    rng = np.random.default_rng(0)
    sid = 9000000
    for split, mult in (("train", 1.0), ("val", 0.3), ("test", 0.5)):
        for g in range(5):
            d = root / "data/raw/K3/SYNTHETIC_kneeKL224" / split / str(g)
            d.mkdir(parents=True, exist_ok=True)
            for i in range(max(2, int(a.n * mult))):
                sid += 1
                cv2.imwrite(str(d / f"{sid}{'L' if i % 2 else 'R'}.png"), fake_knee(g, rng))
    names = ["0Normal", "1Doubtful", "2Mild", "3Moderate", "4Severe"]
    for g, nm in enumerate(names):
        for e in ("MedicalExpert-I", "MedicalExpert-II"):
            (root / "data/raw/K4/SYNTHETIC" / e / nm).mkdir(parents=True, exist_ok=True)
        for i in range(max(3, a.n // 3)):
            img = fake_knee(g, rng, size=300)
            cv2.imwrite(str(root / "data/raw/K4/SYNTHETIC/MedicalExpert-I" / nm / f"img{g}_{i}.png"), img)
            g2 = g if i % 5 else min(4, g + 1)  # experts disagree on 20 %
            (root / "data/raw/K4/SYNTHETIC/MedicalExpert-II" / names[g2]).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(root / "data/raw/K4/SYNTHETIC/MedicalExpert-II" / names[g2] / f"img{g}_{i}.png"), img)
    print(f"synthetic data written under {root / 'data/raw'}")


if __name__ == "__main__":
    main()
