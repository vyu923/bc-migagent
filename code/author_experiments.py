#!/usr/bin/env python3
"""Author-run experiments: sweep the three constants the paper never validated.

The paper fixes three numbers by hand and never tests them:

  W_CRIT         business weight given to a critical-path service in R(a)   (3.0)
  GATE_THRESHOLD p_org above which the procedure escalates instead of acting (0.6)
  UNAVAIL_S      seconds a replica is unavailable while it is re-placed      (25.0)

This script lets the author choose the values and measure what happens. It is a
tool, not a design: which values to sweep, which metric decides the verdict,
and what counts as "the conclusion survives" are decisions for the author.

Usage
  python3 author_experiments.py unavail --values 5 25 50     --seeds 12
  python3 author_experiments.py relief  --values 0.5 0.85 1.0 --seeds 12
  python3 author_experiments.py gate    --values 0.3 0.6 0.9 --seeds 12
  python3 author_experiments.py weight  --values 1 3 6       --seeds 12
  python3 author_experiments.py seeds   --values 8 12 24     --methods BCMigAgent AgentNoBC

Every run writes a JSON record next to the table, with the values, the seeds,
the wall-clock time and a hash of the simulator source, so the run can be
reconstructed afterwards.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bcmig_sim as B

DEFAULT_OUT = os.path.join(HERE, "..", "results", "author_round1")


def source_hash() -> str:
    with open(os.path.join(HERE, "bcmig_sim.py"), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def run_cell(methods, seeds, topo) -> dict:
    """Mean metrics for each method over the given seeds."""
    out = {}
    for m in methods:
        rows = [B.run_one(s, m, topo) for s in seeds]
        out[m] = {
            "mttr": float(np.mean([r["mttr"] for r in rows])),
            "mttr_sd": float(np.std([r["mttr"] for r in rows], ddof=1)),
            "collateral": float(np.mean([r["collateral_rate"] for r in rows])),
            "csr": float(np.mean([r["csr"] for r in rows])),
            "actions": float(np.mean([r["n_actions"] for r in rows])),
            "impact": float(np.mean([r["mean_impact"] for r in rows])),
            "per_seed_mttr": [float(r["mttr"]) for r in rows],
            "per_seed_collateral": [float(r["collateral_rate"]) for r in rows],
        }
    return out


def table(rows: dict, param: str) -> str:
    lines = [f"{param:>10s}  {'method':<12s} {'MTTR':>9s} {'collat%':>8s} "
             f"{'CSR%':>7s} {'actions':>8s} {'impact':>7s}"]
    lines.append("-" * len(lines[0]))
    for value, methods in rows.items():
        for m, d in methods.items():
            lines.append(f"{value:>10}  {m:<12s} {d['mttr']:9.2f} "
                         f"{100*d['collateral']:8.3f} {100*d['csr']:7.2f} "
                         f"{d['actions']:8.1f} {d['impact']:7.2f}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=["unavail", "relief", "gate", "weight", "seeds"])
    ap.add_argument("--values", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, default=12,
                    help="number of paired seeds, taken from 1..N (default 12)")
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    _X, _y, _ = B.make_calibration_set(7)
    B.Episode._clf = B.LogReg().fit(_X, _y)
    topo = B.build_topology()
    seeds = list(range(1, a.seeds + 1))

    defaults = {"unavail": list(B.METHODS),
                "relief": ["BCMigAgent", "AblNoMID"],
                "gate": ["BCMigAgent", "AblNoPM"],
                "weight": ["BCMigAgent", "AgentNoBC"],
                "seeds": ["HPA", "AgentNoBC", "BCMigAgent"]}
    methods = a.methods or defaults[a.experiment]

    t0 = time.time()
    rows = {}
    for raw in a.values:
        value = float(raw)
        if a.experiment == "weight":
            B.W_CRIT = value
        elif a.experiment == "gate":
            B.GATE_THRESHOLD = value
        elif a.experiment == "unavail":
            B.UNAVAIL_S = value
        elif a.experiment == "relief":
            B.RELIEF_BAND = value
        # "seeds" varies the seed count, not a constant
        n = int(value) if a.experiment == "seeds" else a.seeds
        rows[raw] = run_cell(methods, list(range(1, n + 1)), topo)
        print(f"  {a.experiment}={raw} done ({time.time()-t0:.0f}s)", flush=True)

    # restore defaults so a later import sees the paper's configuration
    B.W_CRIT, B.GATE_THRESHOLD, B.UNAVAIL_S = 3.0, 0.6, 25.0
    B.RELIEF_BAND = 0.85

    print()
    print(table(rows, a.experiment))
    # paired tests, same convention as the paper (two-sided Wilcoxon on per-seed values)
    try:
        from scipy import stats as _st
        print()
        print("paired Wilcoxon vs the first method (per seed)")
        print(f"{'value':>10s}  {'pair':<30s} {'p(MTTR)':>9s} {'p(collat)':>10s}")
        print("-" * 64)
        base = methods[0]
        for value, res in rows.items():
            for m in methods[1:]:
                a_m = res[base]["per_seed_mttr"]; b_m = res[m]["per_seed_mttr"]
                a_c = res[base]["per_seed_collateral"]; b_c = res[m]["per_seed_collateral"]
                try: pm = _st.wilcoxon(a_m, b_m).pvalue
                except Exception: pm = float("nan")
                try: pc = _st.wilcoxon(a_c, b_c).pvalue
                except Exception: pc = float("nan")
                print(f"{value:>10}  {m + ' vs ' + base:<30s} {pm:9.3f} {pc:10.3f}")
    except ImportError:
        print("(scipy 不可用，跳过配对检验)")

    print()
    print("paired deltas against the first method in the list")
    print(f"{'value':>10s}  {'delta':<28s} {'MTTR':>9s} {'collat(pp)':>11s}")
    print("-" * 62)
    base = methods[0]
    for value, res in rows.items():
        for m in methods[1:]:
            d_mttr = res[m]["mttr"] - res[base]["mttr"]
            d_coll = 100 * (res[m]["collateral"] - res[base]["collateral"])
            print(f"{value:>10}  {m + ' vs ' + base:<28s} {d_mttr:+9.2f} {d_coll:+11.3f}")

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    rec = {
        "experiment": a.experiment,
        "values": a.values,
        "methods": methods,
        "seeds": seeds if a.experiment != "seeds" else a.values,
        "elapsed_s": round(time.time() - t0, 1),
        "timestamp": stamp,
        "simulator_sha256_16": source_hash(),
        "results": rows,
    }
    path = os.path.join(a.out, f"{a.experiment}_{stamp}.json")
    with open(path, "w") as f:
        json.dump(rec, f, indent=1)
    print(f"\nrecorded -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
