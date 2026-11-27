"""Train the token classifier from recorded frames + hand labels.

Usage:
  python tools/train_classifier.py FRAMES_DIR LABELS_JSON [--out hgc/token_model.npz]

FRAMES_DIR holds frames recorded while the player stands still (tokens stay put, bees
move). LABELS_JSON holds per-detection labels by position, so they survive detector
changes: {"labels": [[frame_index, x, y, label, group], ...]} with label 1 = token,
0 = not a token, -1 = ambiguous (ignored); group = id of the physical object (used for
grouped cross-validation so one token never lands in both train and test).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hgc.classify import features  # noqa: E402
from hgc.detect import DetectorConfig, TokenDetector  # noqa: E402


def labelled_samples(frames_dir: str, labels: list, radius: float = 8.0):
    """Run permissive detection on every frame and attach the nearest hand label."""
    det = TokenDetector(DetectorConfig(min_solidity=0.0, max_clutter=1.0))
    fs = sorted(glob.glob(os.path.join(frames_dir, "*.png")))
    by_frame: dict[int, list] = {}
    for fi, x, y, lab, grp in labels:
        by_frame.setdefault(int(fi), []).append((x, y, lab, grp))
    X, y, g = [], [], []
    unlabelled = 0
    for fi, f in enumerate(fs):
        im = cv2.imread(f)
        h, w = im.shape[:2]
        dets = det.detect(im, (w / 2, h / 2))
        for d in dets:
            best, bd = None, radius**2
            for lx, ly, lab, grp in by_frame.get(fi, []):
                dd = (lx - d.x) ** 2 + (ly - d.y) ** 2
                if dd < bd:
                    best, bd = (lab, grp), dd
            if best is None:
                unlabelled += 1
                continue
            if best[0] < 0:
                continue
            X.append(features(im, det.last_hsv, d, h))
            y.append(best[0])
            g.append(best[1])
    print(f"{unlabelled} candidates had no label nearby (skipped)")
    return np.array(X, np.float64), np.array(y), np.array(g)


def fit_logreg(X, y, l2=1.0, iters=300):
    """Class-balanced L2 logistic regression via Newton-free gradient descent (Adam)."""
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    pos = y.mean()
    sw = np.where(y == 1, 0.5 / max(pos, 1e-6), 0.5 / max(1 - pos, 1e-6))
    m_w, v_w, m_b, v_b = np.zeros(d), np.zeros(d), 0.0, 0.0
    lr, b1, b2 = 0.05, 0.9, 0.999
    for t in range(1, iters + 1):
        z = X @ w + b
        p = 1 / (1 + np.exp(-z))
        g = sw * (p - y) / n
        gw = X.T @ g + l2 * w / n
        gb = g.sum()
        m_w = b1 * m_w + (1 - b1) * gw
        v_w = b2 * v_w + (1 - b2) * gw * gw
        m_b = b1 * m_b + (1 - b1) * gb
        v_b = b2 * v_b + (1 - b2) * gb * gb
        w -= lr * (m_w / (1 - b1**t)) / (np.sqrt(v_w / (1 - b2**t)) + 1e-8)
        b -= lr * (m_b / (1 - b1**t)) / (np.sqrt(v_b / (1 - b2**t)) + 1e-8)
    return w, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames")
    ap.add_argument("labels")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "hgc", "token_model.npz"))
    ap.add_argument("--l2", type=float, default=100.0)
    ap.add_argument("--threshold", type=float, default=0.6, help="decision threshold stored in the model")
    ap.add_argument("--from-dataset", action="store_true", help="FRAMES is a saved .npz dataset")
    ap.add_argument("--save-dataset", default=None, help="also save features/labels as .npz")
    a = ap.parse_args()

    if a.from_dataset:
        d = np.load(a.frames)
        train(d["X"], d["y"], d["groups"], a.l2, a.out, a.threshold)
        return
    labels = json.load(open(a.labels))["labels"]
    X, y, g = labelled_samples(a.frames, labels)
    print(f"{len(np.unique(g))} objects, {len(y)} samples, {y.sum()} positive")
    if a.save_dataset:
        np.savez_compressed(a.save_dataset, X=X, y=y, groups=g)
    train(X, y, g, a.l2, a.out, a.threshold)


def train(X, y, g, l2, out, threshold):
    mean = X.mean(0)
    std = X.std(0) + 1e-6
    Xs = (X - mean) / std

    # Grouped 5-fold CV (a track never appears in both train and test).
    rng = np.random.default_rng(0)
    ug = np.unique(g)
    rng.shuffle(ug)
    folds = np.array_split(ug, 5)
    probs = np.zeros(len(y))
    for f in folds:
        te = np.isin(g, f)
        w, b = fit_logreg(Xs[~te], y[~te], l2)
        probs[te] = 1 / (1 + np.exp(-(Xs[te] @ w + b)))
    print("threshold  precision  recall  (cross-validated, per detection)")
    for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        pred = probs >= t
        tp = int((pred & (y == 1)).sum())
        prec = tp / max(int(pred.sum()), 1)
        rec = tp / max(int(y.sum()), 1)
        print(f"  {t:.1f}       {prec:.3f}      {rec:.3f}")
    w, b = fit_logreg(Xs, y, l2)
    np.savez(out, mean=mean.astype(np.float32), std=std.astype(np.float32), w=w.astype(np.float32),
             b=np.float32(b), threshold=np.float32(threshold))
    print(f"saved {out} (threshold {threshold})")


if __name__ == "__main__":
    main()
