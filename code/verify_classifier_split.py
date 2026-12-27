#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent check of the classifier's scenario-grouped train/test split.

Reproduces the numbers reported in Section 6.1 of the manuscript:

  grouped split (reported) : accuracy 94.1%, overlap of scenarios between
                             train and test = 0
  random  row  split        : accuracy 99.2%, 60 scenarios on both sides

The second row is the point: on identical data, a row-level split leaks the
scenario signature into the test set and inflates accuracy by about five points.

Run:  python3 verify_classifier_split.py
Time: a few seconds. Deterministic.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bcmig_sim as B


def evaluate(X, y, g, mode: str):
    rng = np.random.default_rng(7 + 1)
    if mode == "grouped":
        scen = np.unique(g)
        order = rng.permutation(scen)
        n = int(0.7 * len(order))
        train = set(order[:n].tolist())
        m_tr = np.array([s in train for s in g])
    else:
        idx = rng.permutation(len(y))
        m_tr = np.zeros(len(y), dtype=bool)
        m_tr[idx[: int(0.7 * len(y))]] = True

    clf = B.LogReg().fit(X[m_tr], y[m_tr])
    p = clf.predict_proba(X[~m_tr])
    yt = y[~m_tr]
    acc = float(((p >= 0.5).astype(int) == yt).mean())
    overlap = len(set(g[m_tr].tolist()) & set(g[~m_tr].tolist()))
    return acc, int(m_tr.sum()), int((~m_tr).sum()), overlap


def main() -> int:
    X, y, g = B.make_calibration_set(7)
    print(f"cases={len(y)}  scenarios={len(np.unique(g))}  "
          f"cases per scenario={len(y)/len(np.unique(g)):.2f}\n")
    print(f"{'split':9s} {'accuracy':>9s} {'train':>6s} {'test':>5s} "
          f"{'scenarios on both sides':>24s}")
    grouped = random_ = None
    for mode in ("grouped", "random"):
        acc, ntr, nte, ov = evaluate(X, y, g, mode)
        print(f"{mode:9s} {acc*100:8.1f}% {ntr:6d} {nte:5d} {ov:24d}")
        if mode == "grouped":
            grouped = acc
        else:
            random_ = acc
    print(f"\nleakage inflation: {(random_ - grouped) * 100:+.1f} points")
    print("CONCLUSION: the grouped figure is the one reported in the manuscript.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
