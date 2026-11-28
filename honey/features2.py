"""Extra features that separate gold coins from yellow/black bees.

Measured on an oriented patch around the candidate: inside the bar (the coin edge/face) vs the
ring around it. Coins: smooth saturated gold, no black. Bees: pale yellow + black stripes, grey-teal
level plates with white digits nearby.
"""
from __future__ import annotations

import cv2
import numpy as np

from hgc.classify import features as base_features, rotated_patch

P = 48


def extra_features(bgr: np.ndarray, hsv: np.ndarray, det, h: int) -> np.ndarray:
    side = max(2.4 * det.length, 20.0)
    hp = cv2.resize(rotated_patch(hsv, det.x, det.y, det.angle, side), (P, P), interpolation=cv2.INTER_NEAREST)
    H, S, V = hp[..., 0].astype(np.float32), hp[..., 1].astype(np.float32), hp[..., 2].astype(np.float32)
    yy, xx = np.mgrid[0:P, 0:P]
    cx = cy = P / 2
    L = det.length / side * P
    T = max(det.thick / side * P, 2.0)
    inside = (np.abs(xx - cx) <= L / 2) & (np.abs(yy - cy) <= T / 2 + 1)
    ring = ~inside & (np.hypot(xx - cx, yy - cy) < P / 2)
    field = (H >= 40) & (H < 80) & (S >= 70)

    def frac(mask, region):
        n = region.sum()
        return float((mask & region).sum()) / n if n else 0.0

    gold = (H >= 12) & (H <= 30) & (S >= 150) & (V >= 140)
    pale = (H >= 18) & (H <= 36) & (S >= 60) & (S < 150) & (V >= 190)
    dark = V < 70
    plate = (H >= 75) & (H <= 105) & (S >= 25) & (S <= 110) & (V >= 110) & (V <= 215)
    white = (S < 40) & (V > 215)
    feats = []
    for reg in (inside, ring):
        feats += [frac(gold, reg), frac(pale, reg), frac(dark, reg), frac(plate, reg), frac(white, reg),
                  frac(field, reg)]
    gin = inside & ~field
    if gin.any():
        feats += [H[gin].mean() / 180, S[gin].mean() / 255, V[gin].mean() / 255, V[gin].std() / 255,
                  S[gin].std() / 255]
    else:
        feats += [0.0] * 5
    # Fine hue histogram (yellow-orange range) of non-field inside pixels.
    hh = H[gin]
    hist = np.histogram(hh, bins=8, range=(8, 40))[0] / max(len(hh), 1)
    # Stripe energy along the bar axis: bees alternate yellow/black, coins are smooth.
    strip = V[int(cy - T / 2):int(cy + T / 2) + 1, int(cx - L / 2):int(cx + L / 2) + 1]
    prof = strip.mean(axis=0) if strip.size else np.zeros(2)
    stripe = float(np.abs(np.diff(prof)).mean() / 255) if len(prof) > 1 else 0.0
    feats += list(hist) + [stripe, (prof.max() - prof.min()) / 255 if len(prof) else 0.0]
    return np.array(feats, np.float32)


def features_v2(bgr, hsv, det, h) -> np.ndarray:
    return np.concatenate([base_features(bgr, hsv, det, h), extra_features(bgr, hsv, det, h)])
