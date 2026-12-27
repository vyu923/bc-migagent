#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent check of the MTTR timing correction (self-contained).

The package ships results/results.json computed with the CORRECTED rule. This
script re-runs the simulator, computes both rules from the same episodes, and
checks two things:

  (1) corrected - original == +10 s for every single incident record;
  (2) results.json already holds the corrected values (delta 0 against them).

The only difference between the rules is one line in
bcmig_sim.py::Episode._metrics (line ~712):

    original :  rec_t = post[j][0]     - inc.t0   # 1st qualifying window
    corrected:  rec_t = post[j + 1][0] - inc.t0   # 2nd (confirming) window

Run:  python3 verify_mttr_correction.py
Time: about 40 s. Deterministic.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bcmig_sim as B

RESULTS = os.path.join(HERE, "..", "results", "results.json")
TOL = 1e-6


def both_rules(ep):
    """Return (original, corrected) per-incident MTTR for one episode."""
    orig, corr = [], []
    for inc in ep.incidents:
        pre = [v for (tt, v) in ep.rec_cs if inc.t0 - 120 <= tt < inc.t0]
        base = float(np.median(pre)) if pre else 0.9
        o = c = inc.dur
        post = [(tt, v) for (tt, v) in ep.rec_cs if tt >= inc.t0]
        for j in range(len(post) - 1):
            if post[j][1] >= 0.92 * base and post[j + 1][1] >= 0.92 * base:
                o = post[j][0] - inc.t0
                c = post[j + 1][0] - inc.t0
                break
        orig.append(o)
        corr.append(c)
    return orig, corr


def main() -> int:
    if not os.path.exists(RESULTS):
        print(f"missing {RESULTS}")
        return 2
    shipped = json.load(open(RESULTS))["raw"]

    _X, _y, _ = B.make_calibration_set(7)
    B.Episode._clf = B.LogReg().fit(_X, _y)
    topo = B.build_topology()

    d_shift, d_stored = [], []
    print(f"{'method':12s} {'orig':>8s} {'corr':>8s} {'corr-orig':>10s} {'corr-stored':>12s}")
    for m in B.METHODS:
        o_all, c_all = [], []
        for seed in range(1, 25):
            ep = B.Episode(seed, m, topo)
            ep.run()
            o, c = both_rules(ep)
            o_all += o
            c_all += c
            for a, b in zip(shipped[m]["mttr_all"][seed - 1], c):
                d_stored.append(b - a)
        shift = np.array(c_all) - np.array(o_all)
        d_shift += list(shift)
        print(f"{m:12s} {np.mean(o_all):8.2f} {np.mean(c_all):8.2f} "
              f"{shift.mean():+10.3f} {np.mean(d_stored[-len(c_all):]):+12.3f}")

    ds, dt = np.array(d_shift), np.array(d_stored)
    print(f"\nincident records                              : {len(ds)}")
    print(f"corrected - original: min / max / std         : "
          f"{ds.min():+.3f} / {ds.max():+.3f} / {ds.std():.1e}")
    print(f"all shifted by exactly +10 s                  : "
          f"{bool(np.all(np.abs(ds - 10.0) < TOL))}")
    print(f"results.json == corrected (max |delta|)       : {np.abs(dt).max():.1e}")

    ok = bool(np.all(np.abs(ds - 10.0) < TOL)) and bool(np.abs(dt).max() < TOL)
    print("\nCONCLUSION:", "the correction is a constant +10 s shift on every "
          "observation and results.json already carries the corrected values; "
          "paired differences and their ranks are unchanged, so every paired "
          "p-value is unchanged." if ok else
          "MISMATCH -- investigate before merging.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
