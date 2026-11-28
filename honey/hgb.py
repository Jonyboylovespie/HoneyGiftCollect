"""Gradient-boosted honey-token classifier (gold coin vs everything else), drop-in for TokenDetector."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from .features2 import features_v2

# Gold-only model: in a live A/B test (2 x 4 min each) it collected more Honey Gifts and more honey
# than the any-colour model (honey_hgb_any.pkl), because chasing fewer bees leaves time for real coins.
DEFAULT = Path(__file__).with_name("honey_hgb.pkl")


class HoneyHGB:
    def __init__(self, path: str | Path = DEFAULT, threshold: float | None = None):
        with open(path, "rb") as f:
            d = pickle.load(f)
        self.model = d["model"]
        self.threshold = float(d["threshold"] if threshold is None else threshold)
        self.any_colour = bool(d.get("any_colour", False))

    def filter(self, bgr, hsv, field_m, dets, h):
        if not self.any_colour:
            dets = [d for d in dets if d.color == "gold"]
        if not dets:
            return []
        X = np.stack([features_v2(bgr, hsv, d, h) for d in dets]).astype(np.float64)
        p = self.model.predict_proba(X)[:, 1]
        out = []
        for d, pi in zip(dets, p):
            d.prob = float(pi)
            if pi >= self.threshold:
                d.score = float(pi)
                out.append(d)
        return out
