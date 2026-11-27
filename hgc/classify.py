"""Tiny token-vs-not classifier applied to detector candidates.

Each candidate is cut out of the frame, rotated so its long axis is horizontal and
shrunk to 32x32. Features: HOG of the grey patch + colour histogram + blob geometry.
A logistic-regression model (one weight vector) scores it, so inference costs a few
microseconds per candidate. Weights ship in `token_model.npz`.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

PATCH = 32
COLORS = ["gold", "cyan", "blue", "red", "red2", "purple", "lime", "white", "palecyan"]
DEFAULT_MODEL = Path(__file__).with_name("token_model.npz")



def hog(gray: np.ndarray, cell: int = 8, bins: int = 9) -> np.ndarray:
    """Minimal HOG: unsigned gradient histograms per cell, 2x2-cell block L2 norm."""
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    b = ((ang % 180.0) / (180.0 / bins)).astype(np.int32) % bins
    nc = PATCH // cell
    cells = np.zeros((nc, nc, bins), np.float32)
    idx = (np.arange(PATCH) // cell)
    np.add.at(cells, (idx[:, None], idx[None, :], b), mag)
    blocks = []
    for i in range(nc - 1):
        for j in range(nc - 1):
            v = cells[i : i + 2, j : j + 2].ravel()
            blocks.append(v / (np.linalg.norm(v) + 1e-3))
    return np.concatenate(blocks)


def rotated_patch(img: np.ndarray, x: float, y: float, angle: float, side: float) -> np.ndarray:
    """Square crop of `side` px centred on (x, y), rotated by -angle, resized to PATCH."""
    r = int(side * 0.75) + 2
    pad = cv2.copyMakeBorder(img, r, r, r, r, cv2.BORDER_REPLICATE)
    cx, cy = int(round(x)) + r, int(round(y)) + r
    crop = pad[cy - r : cy + r, cx - r : cx + r]
    M = cv2.getRotationMatrix2D((r, r), angle, 1.0)
    rot = cv2.warpAffine(crop, M, (2 * r, 2 * r), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    half = int(side / 2)
    sq = rot[r - half : r + half, r - half : r + half]
    return cv2.resize(sq, (PATCH, PATCH), interpolation=cv2.INTER_AREA)


def features(bgr: np.ndarray, hsv: np.ndarray, det, h: int) -> np.ndarray:
    side = max(2.4 * det.length, 16.0)
    hp = rotated_patch(hsv, det.x, det.y, det.angle, side)
    bp = rotated_patch(bgr, det.x, det.y, det.angle, side)
    gray = cv2.cvtColor(bp, cv2.COLOR_BGR2GRAY)
    hogf = hog(gray)
    H, S, V = hp[..., 0], hp[..., 1], hp[..., 2]
    field = (H >= 40) & (H < 80) & (S >= 70)
    sat = (~field) & (S > 60) & (V > 90)
    n = float(PATCH * PATCH)
    hue_hist = np.bincount((H[sat] // 15).astype(np.int64), minlength=12)[:12] / n
    white = (~field) & (S < 70) & (V > 165)
    dark = (~field) & (V < 115)
    # Centre strip (the bar itself) vs surroundings.
    c0, c1 = PATCH // 2 - 4, PATCH // 2 + 4
    cs = hp[c0:c1, 6:-6]
    centre = [cs[..., 1].mean() / 255.0, cs[..., 2].mean() / 255.0, cs[..., 2].std() / 255.0]
    stats = [field.mean(), sat.mean(), white.mean(), dark.mean(),
             S[~field].mean() / 255.0 if (~field).any() else 0.0,
             V[~field].mean() / 255.0 if (~field).any() else 0.0]
    geom = [det.length / det.thick / 5.0, det.fill, det.solidity, det.clutter * 5.0,
            det.length / h * 20.0, det.thick / h * 50.0]
    onehot = [1.0 if det.color == c else 0.0 for c in COLORS]
    return np.concatenate([hogf, hue_hist, centre, stats, geom, onehot]).astype(np.float32)


class TokenClassifier:
    def __init__(self, path: str | Path = DEFAULT_MODEL, threshold: float | None = None):
        d = np.load(path)
        self.mean, self.std, self.w, self.b = d["mean"], d["std"], d["w"], float(d["b"])
        self.threshold = float(d["threshold"]) if threshold is None else threshold

    def prob(self, X: np.ndarray) -> np.ndarray:
        z = ((X - self.mean) / self.std) @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-z))

    def filter(self, bgr, hsv, field_m, dets, h):
        X = np.stack([features(bgr, hsv, d, h) for d in dets])
        p = self.prob(X)
        out = []
        for d, pi in zip(dets, p):
            d.prob = float(pi)
            if pi >= self.threshold:
                d.score = float(pi)
                out.append(d)
        return out


def load_default(threshold: float | None = None) -> TokenClassifier | None:
    return TokenClassifier(DEFAULT_MODEL, threshold) if DEFAULT_MODEL.exists() else None
