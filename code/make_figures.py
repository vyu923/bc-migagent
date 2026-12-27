#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate all figures for the manuscript."""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)
sys.path.insert(0, HERE)
import bcmig_sim as B

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

C = {"HPA": "#B0B7C3", "Centralised": "#7FA6C9", "AgentNoBC": "#5B8DB8",
     "BCMigAgent": "#C1432E", "AblNoPM": "#E0A458", "AblNoMID": "#8FAE6B"}
NAME = {"HPA": "HPA", "Centralised": "Centralised", "AgentNoBC": "Agent (no BC)",
        "BCMigAgent": "BC-MigAgent", "AblNoPM": "A1: no PM gate",
        "AblNoMID": "A2: no min-impact"}
ORDER = ["HPA", "Centralised", "AgentNoBC", "BCMigAgent", "AblNoPM", "AblNoMID"]

d = json.load(open(os.path.join(HERE, "..", "results", "results.json")))
raw = d["raw"]
summ = d["summary"]


# ------------------------------------------------------------------ Fig. 1
def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5.9); ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec="#333333", tfs=8.0, bfs=6.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.06,rounding_size=0.10",
                                    fc=fc, ec=ec, lw=0.8))
        ax.text(x + w / 2, y + h - 0.13, title, ha="center", va="top",
                fontsize=tfs, fontweight="bold", linespacing=1.15)
        ax.text(x + w / 2, y + h - 0.58, body, ha="center", va="top",
                fontsize=bfs, linespacing=1.45)

    box(0.12, 4.15, 3.12, 1.55, "1. Multi-source data",
        "ITSM tickets (XES)\ncall traces\ncontainer / node metrics\n"
        "$\\rightarrow$ aligned, normalised", "#EEF2F7", tfs=7.8)
    box(3.44, 4.15, 3.12, 1.55, "2. Process-aware perception",
        "IMf variant discovery\nwait-node attribution\n"
        "bottleneck class $\\hat{p}_{org}$\n"
        "$\\rightarrow$ resource vs. organisational", "#E7F0E7", tfs=7.8)
    box(6.76, 4.15, 3.12, 1.55, "3. Unified system state",
        "state vector $z_t$\nservice demand / capacity\n"
        "blast-radius index\n$\\rightarrow$ per-agent view", "#FFF6E5", tfs=7.8)

    box(0.12, 2.05, 4.72, 1.60, "4. Candidate generation (per tick)",
        "symptoms: node load, drop rate\n"
        "candidates: migrate / scale-out\n"
        "attributes: relief, cost, $R$, $|D|$\n"
        "$\\rightarrow$ one action per decision", "#F6E9E9")
    box(5.16, 2.05, 4.72, 1.60, "5. Continuity-constrained decision",
        "admissible if $R(a)\\leq\\epsilon$\n"
        "$a^{*}=\\arg\\min_a |D(a)|$ s.t. relief $\\geq0.85\\max$\n"
        "otherwise escalate to the change\nprocess (no resource action)", "#F7E9E4")

    box(2.0, 0.30, 5.9, 1.25, "6. Execute $\\rightarrow$ validate $\\rightarrow$ roll back / re-weight",
        "critical-transaction success, consistency probe, collateral counter\n"
        "failed validation $\\Rightarrow$ rollback, $w \\leftarrow w(1+\\eta)$, $\\epsilon \\leftarrow 0.95\\epsilon$",
        "#EDEDED")

    def arr(p1, p2, ls="-", color="#333333", rad=0.0):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", lw=0.85, ls=ls,
                                     color=color, mutation_scale=9,
                                     connectionstyle=f"arc3,rad={rad}"))

    arr((3.26, 4.92), (3.42, 4.92)); arr((6.58, 4.92), (6.74, 4.92))
    arr((8.32, 4.13), (7.4, 3.67), rad=-0.12)
    arr((3.0, 4.13), (2.9, 3.67), rad=0.10)
    arr((4.86, 2.85), (5.14, 2.85))
    arr((6.1, 2.03), (6.1, 1.57))
    arr((2.9, 1.55), (2.5, 2.03), ls="--", color="#C1432E", rad=-0.15)
    arr((8.6, 2.03), (8.9, 1.55), ls="--", color="#C1432E", rad=0.25)
    ax.text(1.85, 1.80, "feedback", fontsize=6.2, color="#C1432E", ha="center")
    ax.text(9.45, 1.80, "belief\nupdate", fontsize=6.0, color="#C1432E", ha="center")
    fig.savefig(os.path.join(FIG, "fig1_architecture.png"))
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 2
def fig_mttr():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    xs = np.arange(len(ORDER))
    m = [summ[k]["mttr"]["mean"] for k in ORDER]
    e = [summ[k]["mttr"]["ci"] for k in ORDER]
    ax.bar(xs, m, yerr=e, capsize=2.5, color=[C[k] for k in ORDER],
           edgecolor="#333333", linewidth=0.6, width=0.66, error_kw={"lw": 0.7})
    for x, v, ee in zip(xs, m, e):
        ax.text(x, v + ee + 1.2, f"{v:.1f}", ha="center", fontsize=7)
    ax.set_xticks(xs); ax.set_xticklabels([NAME[k] for k in ORDER], rotation=28,
                                          ha="right", fontsize=7.2)
    ax.set_ylabel("MTTR (s)")
    ax.set_title("(a) Mean time to recovery", fontsize=8.8)
    ax.set_ylim(0, 72)

    ax = axes[1]
    kinds = ["node_degradation", "node_net_spike", "replica_crash", "org_gate"]
    kl = ["node\ndegradation", "node network\nspike", "replica\ncrash",
          "organisational\ngate"]
    w = 0.2
    show = ["HPA", "Centralised", "AgentNoBC", "BCMigAgent"]
    for i, k in enumerate(show):
        vals = [d["per_incident"][k][kd]["mean"] for kd in kinds]
        ax.bar(np.arange(4) + (i - 1.5) * w, vals, width=w, color=C[k],
               edgecolor="#333", linewidth=0.5, label=NAME[k])
    ax.set_xticks(np.arange(4)); ax.set_xticklabels(kl, fontsize=7)
    ax.set_yscale("log")
    ax.set_ylabel("MTTR (s, log scale)")
    ax.set_title("(b) MTTR by fault class", fontsize=8.8)
    ax.legend(fontsize=6.4, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_mttr.png"))
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 3
def fig_tradeoff():
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    pts = {}
    for k in ORDER:
        x = summ[k]["mttr"]["mean"]
        y = 100 * summ[k]["collateral_rate"]["mean"]
        pts[k] = (x, y)
    ax.axhspan(-0.01, 0.012, color="#E8F0E4", zorder=0)
    for k in ORDER:
        x, y = pts[k]
        ax.scatter(x, y, s=18 + 1.0 * summ[k]["n_actions"]["mean"], color=C[k],
                   edgecolor="#333", linewidth=0.6, zorder=3)
    ann = [("HPA", (6, 8), "HPA"),
           ("Centralised", (8, 6), "Centralised /"),
           ("AgentNoBC", (8, -13), "Agent (no BC)"),
           ("BCMigAgent", (-52, 3), "BC-MigAgent"),
           ("AblNoPM", (8, 7), "A1: no PM gate"),
           ("AblNoMID", (8, -10), "A2: no min-impact")]
    for k, off, lab in ann:
        ax.annotate(lab, pts[k], textcoords="offset points", xytext=off,
                    fontsize=6.6, ha="left")
    ax.set_xlabel("MTTR (s)")
    ax.set_ylabel("collateral damage (% of requests)")
    ax.set_xlim(3, 70); ax.set_ylim(-0.009, 0.079)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_tradeoff.png"))
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 4
def fig_sensitivity():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    ax = axes[0]
    loads = sorted(d["sens_load"].keys(), key=float)
    for k in ["HPA", "AgentNoBC", "BCMigAgent"]:
        ax.plot([float(l) for l in loads],
                [d["sens_load"][l][k]["mttr"]["mean"] for l in loads],
                marker="o", ms=3.5, lw=1.1, color=C[k], label=NAME[k])
    ax.set_xlabel("offered-load scale factor")
    ax.set_ylabel("MTTR (s)")
    ax.set_title("(a) Robustness to offered load", fontsize=8.8)
    ax.legend(fontsize=6.8)

    ax = axes[1]
    eps = sorted(d["sens_eps"].keys(), key=float)
    ex = [float(e) for e in eps]
    my = [d["sens_eps"][e]["mttr"]["mean"] for e in eps]
    mc = [100 * d["sens_eps"][e]["collateral_rate"]["mean"] for e in eps]
    ey = [d["sens_eps"][e]["mttr"]["ci"] for e in eps]
    ec = [100 * d["sens_eps"][e]["collateral_rate"]["ci"] for e in eps]
    ax.errorbar(ex, my, yerr=ey, marker="s", ms=3.5, lw=1.1, capsize=2,
                color="#C1432E", label="MTTR")
    ax.set_ylabel("MTTR (s)", color="#C1432E")
    ax.set_xlabel("continuity threshold $\\epsilon$")
    ax.set_ylim(0, 18)
    ax2 = ax.twinx()
    ax2.errorbar(ex, mc, yerr=ec, marker="^", ms=3.5, lw=1.0, ls="--", capsize=2,
                 color="#4C6B3C", label="collateral")
    ax2.set_ylabel("collateral damage (%)", color="#4C6B3C")
    ax2.spines["right"].set_visible(True)
    ax2.set_ylim(0, 0.05)
    ax.set_title("(b) Sensitivity to $\\epsilon$", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_sensitivity.png"))
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 5
def fig_timeline():
    topo = B.build_topology()
    _X, _y, _ = B.make_calibration_set(7)
    B.Episode._clf = B.LogReg().fit(_X, _y)
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 3.4), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1]})
    seed = 5
    for ax, meth in zip(axes, ["HPA", "BCMigAgent"]):
        ep = B.Episode(seed, meth, topo)
        r = ep.run()
        ts = [t for t, v in ep.rec_cs]
        vs = [100 * v for t, v in ep.rec_cs]
        ax.plot(ts, vs, lw=1.1, color=C[meth])
        for a in ep.actions:
            mk = {"migrate": "v", "scale_out": "^", "degrade": "s", "scale_in": "1"}[a.kind]
            ax.plot([a.t_start], [56.8], marker=mk, ms=2.6, color="#333", clip_on=True)
        for inc in ep.incidents:
            ax.axvspan(inc.t0, inc.t_end, color="#000000", alpha=0.055, lw=0)
            ax.text(inc.t0 + 6, 62, inc.kind.replace("_", "\n"), fontsize=5.4,
                    color="#555", va="bottom")
        ax.set_ylim(54, 100.5)
        ax.set_ylabel("critical\ntransactions (%)", fontsize=7.2)
        ax.set_title(f"{NAME[meth]}  —  MTTR = {r['mttr']:.1f} s, "
                     f"collateral = {100*r['collateral_rate']:.3f}%, "
                     f"actions = {int(r['n_actions'])}", fontsize=8, loc="left")
    axes[1].set_xlabel("time (s)")
    h, l = axes[0].get_legend_handles_labels()
    hs = [plt.Line2D([], [], marker=m, ls="", ms=3.4, color="#333")
          for m in ("^", "v", "s")]
    fig.legend(hs, ["scale-out", "migrate", "escalate"], fontsize=6.6,
               ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.035),
               handletextpad=0.25, columnspacing=1.4)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5_timeline.png"))
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 6
def fig_classifier():
    clf = d["classifier"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9),
                             gridspec_kw={"width_ratios": [0.78, 1.22]})
    ax = axes[0]
    cm = np.array([[clf["tn"], clf["fp"]], [clf["fn"], clf["tp"]]])
    im = ax.imshow(cm, cmap="Blues", vmin=0)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=11,
                    color="white" if cm[i, j] > cm.max() * 0.6 else "#222")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["\nresource", "\norganisational"], fontsize=7)
    ax.set_yticklabels(["resource", "organisational"], fontsize=7)
    ax.set_xlabel("predicted", fontsize=7.5); ax.set_ylabel("actual", fontsize=7.5)
    ax.set_title(f"(a) Bottleneck classifier\nacc {clf['accuracy']*100:.1f}% · "
                 f"F1 {clf['f1']*100:.1f}% · AUC {clf['auc']:.3f}", fontsize=7.6)

    ax = axes[1]
    names = ["org. wait share", "tech. wait share", "handovers / case",
             "rework loops", "node CPU z", "service latency z", "ticket burst"]
    coef = np.array(clf["coef"])
    order = np.argsort(-np.abs(coef))
    ax.barh(range(len(coef)), coef[order],
            color=["#C1432E" if c > 0 else "#5B8DB8" for c in coef[order]],
            edgecolor="#333", linewidth=0.5)
    ax.set_yticks(range(len(coef)))
    ax.set_yticklabels([names[i] for i in order], fontsize=6.9)
    ax.axvline(0, color="#333", lw=0.6)
    ax.set_xlabel("standardised coefficient (log-odds of organisational)", fontsize=7.6)
    ax.set_title("(b) Feature attribution", fontsize=8.8)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig6_classifier.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig_architecture()
    fig_mttr()
    fig_tradeoff()
    fig_sensitivity()
    fig_timeline()
    fig_classifier()
    print("figures written to", os.path.abspath(FIG))
