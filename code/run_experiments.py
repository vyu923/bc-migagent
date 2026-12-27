#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Experiment driver for the BC-MigAgent simulation study.

Produces:
  results/main.json        per-episode metrics for all methods
  results/summary.json     aggregated mean / 95% CI / paired tests
  results/tables.md        markdown tables used in the manuscript
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bcmig_sim as B

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(OUT, exist_ok=True)

MAIN_SEEDS = list(range(1, 25))
SENS_SEEDS = list(range(101, 125))
METRICS = ["mttr", "csr", "collateral_rate", "invalid_ratio", "n_actions",
           "mean_impact", "util", "rollbacks"]


def ci95(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return 0.0
    return float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


def main():
    t0 = time.time()
    topo = B.build_topology()
    cls = B.evaluate_classifier()
    _X, _y, _ = B.make_calibration_set(7)
    B.Episode._clf = B.LogReg().fit(_X, _y)
    print(f"[clf] acc={cls['accuracy']:.3f} f1={cls['f1']:.3f} auc={cls['auc']:.3f}")

    # ---------------- main experiment ----------------
    main = {m: {k: [] for k in METRICS + ["mttr_all"]} for m in B.METHODS}
    for seed in MAIN_SEEDS:
        for m in B.METHODS:
            r = B.run_one(seed, m, topo)
            for k in METRICS + ["mttr_all"]:
                main[m][k].append(r[k])
        print(f"  seed {seed} done ({time.time()-t0:.0f}s)", end="\r")
    print()

    summary = {}
    for m in B.METHODS:
        summary[m] = {}
        for k in ["mttr", "csr", "collateral_rate", "invalid_ratio", "n_actions",
                  "mean_impact", "util"]:
            v = np.array(main[m][k], dtype=float)
            summary[m][k] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)),
                                 ci=ci95(v), median=float(np.median(v)))

    # paired tests against the full framework
    ref = "BCMigAgent"
    tests = {}
    for m in B.METHODS:
        if m == ref:
            continue
        tests[m] = {}
        for k in ["mttr", "csr", "collateral_rate", "invalid_ratio", "util"]:
            a = np.array(main[m][k]); b = np.array(main[ref][k])
            d = b - a
            try:
                w = stats.wilcoxon(a, b)
                p = float(w.pvalue)
            except Exception:
                p = float("nan")
            tests[m][k] = dict(mean_diff=float(d.mean()),
                               pct=float(100 * d.mean() / max(abs(a.mean()), 1e-9)),
                               p=p)

    # ---------------- ablation-specific: organisational incidents ----------------
    # proportion of resource actions issued while an organisational incident is active
    org = {}
    for m in ["BCMigAgent", "AblNoPM", "AgentNoBC"]:
        vals = []
        for seed in MAIN_SEEDS[:12]:
            ep = B.Episode(seed, m, topo)
            ep.run()
            n_org = 0
            for a in ep.actions:
                inc = [i for i in ep.incidents if i.kind == "org_gate" and
                       i.t0 - 20 <= a.t_start <= i.t_end]
                if inc and a.kind in ("migrate", "scale_out"):
                    n_org += 1
            vals.append(n_org)
        org[m] = dict(mean=float(np.mean(vals)), ci=ci95(vals))

    # ---------------- sensitivity ----------------
    eps_grid = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
    sens_eps = {}
    for eps in eps_grid:
        rows = [B.run_one(s, "BCMigAgent", topo, eps=eps) for s in SENS_SEEDS]
        sens_eps[str(eps)] = {k: dict(mean=float(np.mean([r[k] for r in rows])),
                                      ci=ci95([r[k] for r in rows]))
                              for k in ["mttr", "collateral_rate", "invalid_ratio", "n_actions"]}
        print(f"[sens eps={eps}] mttr={sens_eps[str(eps)]['mttr']['mean']:.1f} "
              f"coll={sens_eps[str(eps)]['collateral_rate']['mean']*100:.3f}%")

    load_grid = [0.85, 1.00, 1.15, 1.30]
    sens_load = {}
    for ls in load_grid:
        row = {}
        for m in ["HPA", "AgentNoBC", "BCMigAgent"]:
            rows = [B.run_one(s, m, topo, load_scale=ls) for s in SENS_SEEDS]
            row[m] = {k: dict(mean=float(np.mean([r[k] for r in rows])),
                              ci=ci95([r[k] for r in rows]))
                      for k in ["mttr", "csr", "collateral_rate"]}
        sens_load[str(ls)] = row
        print(f"[sens load={ls}] " + " ".join(
            f"{m}:{row[m]['mttr']['mean']:.1f}" for m in row))

    # ---------------- per incident class ----------------
    per_inc = {m: {k: [] for k in ["node_degradation", "node_net_spike",
                                   "replica_crash", "org_gate"]} for m in B.METHODS}
    for m in B.METHODS:
        for seed in MAIN_SEEDS:
            ep = B.Episode(seed, m, topo)
            r = ep.run()
            for i, inc in enumerate(ep.incidents):
                per_inc[m][inc.kind].append(r["mttr_all"][i])
    per_inc_sum = {m: {k: dict(mean=float(np.mean(v)), n=len(v),
                               ci=ci95(v)) for k, v in d.items()}
                   for m, d in per_inc.items()}

    out = dict(classifier=cls, summary=summary, tests=tests, org_actions=org,
               sens_eps=sens_eps, sens_load=sens_load, per_incident=per_inc_sum,
               n_seeds=len(MAIN_SEEDS), raw=main)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(out, f, indent=1)

    # ---------------- markdown tables ----------------
    label = {"HPA": "HPA (threshold autoscaling)",
             "Centralised": "Centralised greedy scheduler",
             "AgentNoBC": "Multi-agent, no continuity constraint",
             "BCMigAgent": "BC-MigAgent (full framework)",
             "AblNoPM": "Ablation A1: w/o process-mining gate",
             "AblNoMID": "Ablation A2: w/o min-impact-domain selection"}

    lines = []
    lines.append("| Method | MTTR (s) | Critical success (%) | Collateral (%) | Invalid actions (%) | Actions | Impact domain | Capacity ratio |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for m in B.METHODS:
        s = summary[m]
        lines.append("| {} | {:.1f} ± {:.1f} | {:.2f} | {:.3f} | {:.1f} | {:.0f} | {:.2f} | {:.2f} |".format(
            label[m], s["mttr"]["mean"], s["mttr"]["ci"],
            100 * s["csr"]["mean"], 100 * s["collateral_rate"]["mean"],
            100 * s["invalid_ratio"]["mean"], s["n_actions"]["mean"],
            s["mean_impact"]["mean"], s["util"]["mean"]))
    lines.append("")
    lines.append("| Method | ΔMTTR vs full (s) | p | ΔCollateral (pp) | p | ΔCapacity ratio | p |")
    lines.append("|---|---|---|---|---|---|---|")
    for m in B.METHODS:
        if m == ref:
            continue
        t = tests[m]
        lines.append("| {} | {:+.1f} ({:+.0f}%) | {:.3f} | {:+.3f} | {:.3f} | {:+.2f} | {:.3f} |".format(
            label[m], t["mttr"]["mean_diff"], t["mttr"]["pct"], t["mttr"]["p"],
            100 * t["collateral_rate"]["mean_diff"], t["collateral_rate"]["p"],
            t["util"]["mean_diff"], t["util"]["p"]))
    lines.append("")
    lines.append("| Method | node_degradation | node_net_spike | replica_crash | org_gate |")
    lines.append("|---|---|---|---|---|")
    for m in B.METHODS:
        row = per_inc_sum[m]
        lines.append("| {} | {:.0f} | {:.0f} | {:.0f} | {:.0f} |".format(
            label[m], row["node_degradation"]["mean"], row["node_net_spike"]["mean"],
            row["replica_crash"]["mean"], row["org_gate"]["mean"]))
    with open(os.path.join(OUT, "tables.md"), "w") as f:
        f.write("\n".join(lines))

    print("\n" + "\n".join(lines))
    print(f"\ntotal {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
