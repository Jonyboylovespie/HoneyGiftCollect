"""Train the gradient-boosted honey classifier from a saved dataset (.npz with X, y, g).

usage: python -m honey.train_hgb DATASET_NPZ [--fix-pos i,j] [--fix-neg i,j] [--threshold 0.8]
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


def make():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          l2_regularization=1.0, class_weight="balanced", random_state=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--fix-pos", default="", help="sample indices to relabel as honey")
    ap.add_argument("--fix-neg", default="", help="sample indices to relabel as not honey")
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--out", default=str(Path(__file__).with_name("honey_hgb.pkl")))
    a = ap.parse_args()
    d = np.load(a.dataset)
    X, y, g = d["X"], d["y"].copy(), d["g"]
    for s, v in ((a.fix_pos, 1), (a.fix_neg, 0)):
        for i in filter(None, s.split(",")):
            y[int(i)] = v
    print(f"{len(y)} samples, {int(y.sum())} honey, {len(np.unique(g))} objects")
    rng = np.random.default_rng(0)
    ug = np.unique(g); rng.shuffle(ug)
    p = np.zeros(len(y))
    for f in np.array_split(ug, 5):
        te = np.isin(g, f)
        p[te] = make().fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    print("grouped 5-fold CV: threshold  precision  recall  false-accepts")
    for t in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95):
        pred = p >= t
        tp = int((pred & (y == 1)).sum())
        print(f"   {t:.2f}   {tp / max(pred.sum(), 1):.3f}   {tp / max(y.sum(), 1):.3f}   {int(pred.sum()) - tp}")
    model = make().fit(X, y)
    with open(a.out, "wb") as f:
        pickle.dump({"model": model, "threshold": a.threshold}, f)
    print(f"saved {a.out} (threshold {a.threshold})")


if __name__ == "__main__":
    main()
