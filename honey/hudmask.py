"""HUD mask: pixels that stay the same across many frames and aren't field green = screen UI.

usage: python -m honey.hudmask FRAMES_DIR [OUT_PNG]   (default honey/hud_mask.png)
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import cv2
import numpy as np

DEFAULT = Path(__file__).with_name("hud_mask.png")


def build(frames: list[np.ndarray]) -> np.ndarray:
    stack = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]).astype(np.float32)
    std = stack.std(axis=0)
    med = np.median(np.stack(frames), axis=0).astype(np.uint8)
    hsv = cv2.cvtColor(med, cv2.COLOR_BGR2HSV)
    field = cv2.inRange(hsv, (35, 60, 40), (85, 255, 255)) > 0
    hud = (std < 12) & ~field
    hud = cv2.morphologyEx(hud.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.dilate(hud, np.ones((9, 9), np.uint8))


def load(path=DEFAULT) -> np.ndarray | None:
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if Path(path).exists() else None


if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(sys.argv[1], "*.png")))
    step = max(1, len(files) // 150)
    m = build([cv2.imread(f) for f in files[::step]])
    out = sys.argv[2] if len(sys.argv) > 2 else str(DEFAULT)
    cv2.imwrite(out, m)
    print(f"HUD mask from {len(files[::step])} frames -> {out}, {100 * (m > 0).mean():.1f}% of screen")
