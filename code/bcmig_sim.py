#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BC-MigAgent -- simulation core (v2).

Time-stepped queueing-network simulator of a cloud-native microservice system
with (i) a synthetic ITSM ticket process, (ii) process-mining based bottleneck
classification, (iii) four schedulers plus three ablations, and (iv) business
continuity metrics from request-level accounting.

Units: time in seconds, rates in req/s, node capacity in replica-equivalents
(NODE_CAP), so that node load == mean replica utilisation of that node.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

S = 24
NODES = 8
DT = 1.0
T_END = 1500.0
WARMUP = 120.0
DECISION_DT = 10.0
WINDOW = 10.0
RISK_HORIZON = 60.0   # business-continuity risk is normalised per minute of traffic

# --- the three hand-set constants the paper never validated -----------------
W_CRIT = 3.0          # business weight of a critical-path service in R(a)
GATE_THRESHOLD = 0.6  # p_org above which the procedure escalates
UNAVAIL_S = 25.0      # seconds a replica is unavailable while it is re-placed
RELIEF_BAND = 0.85    # admissible actions must reach this fraction of the best relief

T_NONCRIT = 0
T_CRIT = 1

METHODS = ["HPA", "Centralised", "AgentNoBC", "BCMigAgent",
           "AblNoPM", "AblNoMID"]


# ---------------------------------------------------------------- topology
@dataclass
class Service:
    sid: int
    tier: str
    mu: float
    replicas: int
    node: List[int]


@dataclass
class Topology:
    services: List[Service]
    nbr_down: List[List[int]]
    nbr_up: List[List[int]]
    paths: List[List[int]]
    path_kind: List[int]
    path_rate: np.ndarray
    inc_tx: np.ndarray
    node_cap: float


def build_topology(seed: int = 20260101, target_util: float = 0.72) -> Topology:
    rng = np.random.default_rng(seed)
    tiers = (["gw"] * 2) + (["biz"] * 6) + (["dom"] * 8) + (["data"] * 8)
    gw, biz, dom, data = (list(range(0, 2)), list(range(2, 8)),
                          list(range(8, 16)), list(range(16, 24)))
    nbr_down = [[] for _ in range(S)]
    for g in gw:
        for b in rng.choice(biz, size=rng.integers(2, 4), replace=False):
            nbr_down[g].append(int(b))
    for b in biz:
        for d in rng.choice(dom, size=rng.integers(1, 3), replace=False):
            nbr_down[b].append(int(d))
    for d in dom:
        for x in rng.choice(data, size=rng.integers(1, 3), replace=False):
            nbr_down[d].append(int(x))
    nbr_up = [[] for _ in range(S)]
    for u in range(S):
        for v in nbr_down[u]:
            nbr_up[v].append(u)

    mu = {"gw": 52.0, "biz": 34.0, "dom": 40.0, "data": 62.0}
    rep = {"gw": 3, "biz": 4, "dom": 3, "data": 3}
    hint = np.zeros(NODES)
    services: List[Service] = []
    for sid, tier in enumerate(tiers):
        r = rep[tier] + int(rng.integers(0, 2))
        nodes = []
        if rng.random() < 0.30:                       # affinity group: 1 node only
            n = int(np.argmin(hint))
            nodes = [n] * r
            hint[n] += r * 0.9
        else:
            for _ in range(r):
                cand = np.argsort(hint + rng.normal(0, 0.05, NODES))[:3]
                n = int(cand[rng.integers(0, len(cand))])
                nodes.append(n)
                hint[n] += 0.9
        services.append(Service(sid, tier, mu[tier] * rng.uniform(0.9, 1.1), r, nodes))

    paths, kinds, base = [], [], []
    for k in range(14):
        g = int(rng.choice(gw)); b = int(rng.choice(nbr_down[g]))
        d = int(rng.choice(nbr_down[b])); x = int(rng.choice(nbr_down[d]))
        p = [g, b, d, x]
        if rng.random() < 0.45:
            p = p[:3] + [int(rng.choice([d2 for d2 in nbr_down[d] if d2 != x] or [x]))] + [x]
        paths.append(p)
        kinds.append(T_CRIT if k < 5 else T_NONCRIT)
        base.append(float(rng.uniform(6.0, 16.0)))
    base = np.array(base)

    # guarantee that every service carries traffic, otherwise utilisation is undefined
    used = {x for p in paths for x in p}
    for sid in range(S):
        if sid not in used:
            i = int(rng.integers(0, len(paths)))
            paths[i].insert(2, sid)
            used.add(sid)

    inc_tx = np.zeros((len(paths), S))
    for i, p in enumerate(paths):
        for s in p:
            inc_tx[i, s] = 1.0

    # size each replica pool so that every service runs at target_util
    lam_s1 = base @ inc_tx
    for i, sv in enumerate(services):
        sv.mu = float(lam_s1[i] / (target_util * sv.replicas) * rng.uniform(0.95, 1.05))
    path_rate = base

    node_cap = float(np.sum([sv.replicas for sv in services]) / NODES)
    return Topology(services, nbr_down, nbr_up, paths, kinds, path_rate, inc_tx, node_cap)


def load_profile(t: float, base: np.ndarray, scale: float = 1.0) -> np.ndarray:
    return base * scale * (1.0 + 0.12 * math.sin(2 * math.pi * t / 900.0))


# ---------------------------------------------------------------- incidents
@dataclass
class Incident:
    kind: str
    t0: float
    dur: float
    node: int = -1
    sid: int = -1
    sev: float = 0.5
    t_end: float = 0.0

    def __post_init__(self):
        self.t_end = self.t0 + self.dur

    def active(self, t: float) -> bool:
        return self.t0 <= t < self.t_end


def plan_incidents(rng: np.random.Generator, topo: Topology) -> List[Incident]:
    """Four fault classes. Three are resource-fixable, one is organisational only."""
    kinds = ["node_degradation", "node_net_spike", "replica_crash", "org_gate"]
    crit = sorted({s for p, k in zip(topo.paths, topo.path_kind) if k == T_CRIT for s in p})

    # nodes ranked by how much critical-service capacity they concentrate
    conc = np.zeros(NODES)
    for sv in topo.services:
        if sv.sid in crit:
            for n in sv.node:
                conc[n] += 1.0 / len(sv.node)

    out: List[Incident] = []
    t = WARMUP + 120.0
    for k in rng.permutation(kinds):
        if k == "node_degradation":
            hot = int(np.argmax(conc)) if rng.random() < 0.6 else int(rng.integers(0, NODES))
            out.append(Incident(k, t, 240.0, node=hot, sev=float(rng.uniform(0.60, 0.80))))
        elif k == "node_net_spike":
            out.append(Incident(k, t, 220.0, node=int(np.argmax(conc)) if rng.random() < 0.6
                                else int(rng.integers(0, NODES)), sev=float(rng.uniform(0.50, 0.70))))
        elif k == "replica_crash":
            # a service whose replicas are concentrated on few nodes is the exposed one
            cand = [sv for sv in topo.services if sv.sid in crit]
            sv = cand[int(rng.integers(0, len(cand)))]
            nodes = sorted(set(sv.node))
            out.append(Incident(k, t, 200.0, node=int(rng.choice(nodes)), sid=sv.sid, sev=1.0))
        else:
            out.append(Incident(k, t, 300.0, sid=int(rng.choice([2, 3, 4, 5])),
                                sev=float(rng.uniform(0.6, 0.9))))
        t += 320.0 + float(rng.uniform(-20, 20))
    return out


# ------------------------------------------------------- ITSM ticket process
ORG_ACTS = ["Handover", "Change_Approval", "Triage"]
TECH_ACTS = ["Diagnose", "Remediate", "Rollback_check"]


@dataclass
class Ticket:
    case: int
    variant: Tuple[str, ...]
    waits: Dict[str, float]
    rework: int
    agents: int


def gen_tickets(rng: np.random.Generator, kind: str, n: int, case_base: int) -> List[Ticket]:
    ticks: List[Ticket] = []
    org = kind == "org_gate"
    for i in range(n):
        if org:
            seq = ["Submit", "Triage", "L1_Handle"]
            if rng.random() < 0.75:
                seq.append("Handover")
            seq.append("Change_Approval")
            if rng.random() < 0.5:
                seq += ["L2_Handle", "Change_Approval"]
            seq += ["Verify", "Close"]
            w = {"Triage": rng.uniform(20, 90), "Handover": rng.uniform(300, 900),
                 "Change_Approval": rng.uniform(400, 1500), "L2_Handle": rng.uniform(60, 200),
                 "Verify": rng.uniform(30, 120)}
            rework = int(rng.integers(0, 3))
        else:
            seq = ["Submit", "Triage", "L1_Handle", "Diagnose"]
            if rng.random() < 0.4:
                seq.append("L2_Handle")
            seq.append("Remediate")
            if rng.random() < 0.35:
                seq += ["Rollback_check", "Remediate"]
            seq += ["Verify", "Close"]
            w = {"Triage": rng.uniform(10, 40), "Diagnose": rng.uniform(200, 700),
                 "Remediate": rng.uniform(150, 500), "L2_Handle": rng.uniform(60, 180),
                 "Rollback_check": rng.uniform(60, 240), "Verify": rng.uniform(20, 80)}
            rework = int(rng.integers(0, 4))
        if rng.random() < 0.15:
            seq.insert(2, "Handover")
            w["Handover"] = rng.uniform(60, 260)
        ticks.append(Ticket(case_base + i, tuple(seq), w, rework, len(set(seq))))
    return ticks


def ticket_features(ticks: List[Ticket], mon_z: Tuple[float, float], burst: float) -> np.ndarray:
    tot_w = org_w = tech_w = hand = rew = 0.0
    for t in ticks:
        tot_w += sum(t.waits.values())
        for a, v in t.waits.items():
            if a in ORG_ACTS:
                org_w += v
            if a in TECH_ACTS:
                tech_w += v
        hand += t.variant.count("Handover") + t.variant.count("Change_Approval")
        rew += t.rework
    n = max(len(ticks), 1)
    tot_w = max(tot_w, 1e-9)
    return np.array([org_w / tot_w, tech_w / tot_w, hand / n, rew / n,
                     float(mon_z[0]), float(mon_z[1]), float(burst)])


def make_calibration_set(seed: int = 7, n_scenarios: int = 300):
    """Calibration cases generated per scenario, with the scenario id returned.

    Several cases may originate from the same scenario (same fault class, same
    underlying resource signature), so random train/test splitting would leak.
    Callers must split on the third return value, not on individual rows.
    """
    rng = np.random.default_rng(seed)
    X, y, g = [], [], []
    for sid in range(n_scenarios):
        org = bool(rng.random() < 0.5)
        kind = "org_gate" if org else str(rng.choice(
            ["replica_crash", "node_degradation", "network_spike"]))
        # scenario-level signature: shared by every case from this scenario
        if org:
            base_z = (rng.normal(0.95, 0.85), rng.normal(0.85, 0.80))
            base_burst = rng.uniform(0.35, 1.0)
        else:
            base_z = (rng.normal(1.35, 0.85), rng.normal(1.30, 0.85))
            base_burst = rng.uniform(0.2, 0.85)
        lab = 1 if org else 0
        if rng.random() < 0.05:            # genuinely mixed case
            lab = 1 - lab
        for _ in range(int(rng.integers(1, 3))):
            ticks = gen_tickets(rng, kind, int(rng.integers(5, 15)), 0)
            z = (base_z[0] + rng.normal(0, 0.18), base_z[1] + rng.normal(0, 0.18))
            X.append(ticket_features(ticks, z, float(np.clip(
                base_burst + rng.normal(0, 0.05), 0, 1))))
            y.append(lab)
            g.append(sid)
    return np.array(X), np.array(y), np.array(g)


class LogReg:
    def __init__(self, lr: float = 0.25, epochs: int = 4000, l2: float = 1e-3):
        self.lr, self.epochs, self.l2 = lr, epochs, l2
        self.w = None; self.b = 0.0; self.mu = None; self.sd = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.mu = X.mean(0); self.sd = X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        n, d = Z.shape
        self.w = np.zeros(d); self.b = 0.0
        for _ in range(self.epochs):
            p = 1.0 / (1.0 + np.exp(-(Z @ self.w + self.b)))
            g = p - y
            self.w -= self.lr * (Z.T @ g / n + self.l2 * self.w)
            self.b -= self.lr * g.mean()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mu) / self.sd
        return 1.0 / (1.0 + np.exp(-(Z @ self.w + self.b)))


def evaluate_classifier(seed: int = 7) -> Dict[str, float]:
    X, y, g = make_calibration_set(seed)
    scen = np.unique(g)
    order = np.random.default_rng(seed + 1).permutation(scen)
    n_tr = int(0.7 * len(order))
    tr, te = set(order[:n_tr].tolist()), set(order[n_tr:].tolist())
    m_tr = np.array([s in tr for s in g])
    m_te = ~m_tr
    clf = LogReg().fit(X[m_tr], y[m_tr])
    p = clf.predict_proba(X[m_te]); yt = y[m_te]
    yh = (p >= 0.5).astype(int)
    tp = int(((yh == 1) & (yt == 1)).sum()); fp = int(((yh == 1) & (yt == 0)).sum())
    fn = int(((yh == 0) & (yt == 1)).sum()); tn = int(((yh == 0) & (yt == 0)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    acc = (tp + tn) / len(yt)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    order2 = np.argsort(p); ranks = np.empty_like(order2, dtype=float)
    ranks[order2] = np.arange(1, len(p) + 1)
    npos, nneg = int(yt.sum()), int((1 - yt).sum())
    auc = (ranks[yt == 1].sum() - npos * (npos + 1) / 2) / max(npos * nneg, 1)
    return dict(accuracy=acc, precision=prec, recall=rec, f1=f1, auc=float(auc),
                tp=tp, fp=fp, fn=fn, tn=tn, n_test=len(yt),
                n_train=int(m_tr.sum()), n_train_scen=len(tr), n_test_scen=len(te),
                coef=[float(v) for v in clf.w])


# ---------------------------------------------------------- impact domain
def reverse_reach(topo: Topology, sid: int, hops: int = 3) -> List[int]:
    seen = {sid}; frontier = [sid]
    for _ in range(hops):
        nxt = []
        for u in frontier:
            for v in topo.nbr_up[u]:
                if v not in seen:
                    seen.add(v); nxt.append(v)
        frontier = nxt
    seen.discard(sid)
    return sorted(seen)


# --------------------------------------------------------------- actions
@dataclass
class Action:
    kind: str
    sid: int
    src: int = -1
    dst: int = -1
    t_start: float = 0.0
    t_done: float = 0.0
    impact: int = 0
    risk: float = 0.0
    relief: float = 0.0
    invalid: bool = False
    rolled_back: bool = False
    load_before: float = 0.0
    ref_drop: float = None
    checked: bool = False
    base_drop: np.ndarray = None
    healthy: Tuple[int, ...] = ()


class Episode:
    _clf = None

    def __init__(self, seed: int, method: str, topo: Topology,
                 eps_bc: float = 0.20, load_scale: float = 1.0):
        self.method = method
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(method.encode()) % 100000]))
        self.topo = topo
        self.eps = eps_bc
        self.bc_eps = eps_bc
        self.load_scale = load_scale

        self.node = [list(s.node) for s in topo.services]
        self.alive = [[True] * len(s.node) for s in topo.services]
        self.migrating = [[0.0] * len(s.node) for s in topo.services]
        self.nominal_cap = np.array([len(s.node) * s.mu for s in topo.services])

        self.incidents = plan_incidents(np.random.default_rng(seed * 7919 + 11), topo)
        self.actions: List[Action] = []
        self.Q = np.zeros(S)
        self.prev_load = np.full(NODES, 0.6)
        self.load = np.full(NODES, 0.6)
        self.drop_frac = np.zeros(S)
        self.lam_s = np.zeros(S)

        self.rec_cs: List[Tuple[float, float]] = []
        self.collateral = 0.0
        self.total_req = 0.0
        self.total_fail = 0.0
        self.n_actions = 0
        self.cpu_used = 0.0
        self.msgs = 0
        self.rollbacks = 0
        self.w_impact = 1.0
        self.w_cost = 1.0
        self.last_action_t = -1e9
        self.pm_log: List[Tuple[float, float, bool]] = []
        self.hist_load = np.full((NODES, 60), 0.6)
        self.hist_drop = np.zeros((S, 60))

    # -------------------------------------------------- physical state
    def node_capacity(self, t: float) -> np.ndarray:
        cap = np.ones(NODES)
        for inc in self.incidents:
            if inc.active(t) and inc.kind == "node_degradation":
                cap[inc.node] *= (1.0 - inc.sev)
        return cap

    def lam_mult(self, t: float) -> float:
        m = 1.0
        for inc in self.incidents:
            if inc.active(t) and inc.kind == "org_gate":
                m *= 1.15
        return m

    def replica_caps(self, t: float):
        """Per-replica effective capacity [req/s] and node load."""
        cap = self.node_capacity(t)
        cont = np.maximum(1.0, 1.0 + 1.4 * (self.prev_load - 1.0))
        C = np.zeros(S)
        share = [[0.0] * len(self.node[s]) for s in range(S)]
        demand = np.zeros(NODES)
        for s in range(S):
            sv = self.topo.services[s]
            caps = []
            for i in range(len(self.node[s])):
                c = 0.0
                if self.alive[s][i] and self.migrating[s][i] <= 0:
                    c = sv.mu / cont[self.node[s][i]]
                    for inc in self.incidents:
                        if (inc.active(t) and inc.kind == "node_net_spike"
                                and self.node[s][i] == inc.node):
                            c *= (1.0 - inc.sev)
                        if (inc.active(t) and inc.kind == "replica_crash" and inc.sid == s
                                and self.node[s][i] == inc.node):
                            c = 0.0
                        if inc.active(t) and inc.kind == "org_gate" and inc.sid == s:
                            c *= 0.85
                caps.append(c)
            tot = sum(caps)
            C[s] = tot
            if tot > 0:
                for i, c in enumerate(caps):
                    share[s][i] = c / tot
                    demand[self.node[s][i]] += (c / tot) * self.lam_s[s] / sv.mu
        load = demand / self.topo.node_cap
        return C, share, load

    # -------------------------------------------------- main loop
    def run(self) -> Dict[str, float]:
        steps = int(T_END / DT)
        cs_win = tot_win = win_t = 0.0
        fault_closure: List[int] = []
        cur_inc: List[Incident] = []

        for k in range(steps):
            t = k * DT
            for s in range(S):
                for i in range(len(self.node[s])):
                    if self.migrating[s][i] > 0:
                        self.migrating[s][i] = max(0.0, self.migrating[s][i] - DT)

            act = [inc for inc in self.incidents if inc.active(t)]
            if act and act != cur_inc:
                inc = act[0]
                if inc.kind == "node_degradation":
                    fault_closure = [s.sid for s in self.topo.services if inc.node in self.node[s.sid]]
                elif inc.sid >= 0:
                    fault_closure = [inc.sid] + reverse_reach(self.topo, inc.sid)
                else:
                    fault_closure = []
            cur_inc = act

            self.lam_s = load_profile(t, self.topo.path_rate, self.load_scale * self.lam_mult(t)) @ self.topo.inc_tx
            C, share, load = self.replica_caps(t)
            self.load = load

            A = self.rng.poisson(np.maximum(self.lam_s * DT, 0.0)).astype(float)
            self.Q = np.maximum(0.0, self.Q + A - C * DT)
            qmax = 1.2 * self.nominal_cap
            excess = np.maximum(0.0, self.Q - qmax)
            dropped = np.minimum(excess, A)
            self.Q = np.minimum(self.Q, qmax)
            self.drop_frac = dropped / np.maximum(A, 1e-9)

            succ = np.ones(len(self.topo.paths))
            for i, p in enumerate(self.topo.paths):
                for s in p:
                    succ[i] *= (1.0 - min(self.drop_frac[s], 1.0))
            lam_tx = load_profile(t, self.topo.path_rate, self.load_scale * self.lam_mult(t))
            crit = np.array([kk == T_CRIT for kk in self.topo.path_kind])
            wsum = float(lam_tx[crit].sum())
            cs = float((lam_tx * succ)[crit].sum() / max(wsum, 1e-9))

            self.total_req += float(A.sum())
            self.total_fail += float(dropped.sum())
            if fault_closure:
                for a in self.actions:
                    if a.base_drop is None or not (a.t_start <= t <= a.t_done + 30):
                        continue
                    for sv in a.healthy:
                        if sv in fault_closure:
                            continue
                        self.collateral += float(max(0.0, self.drop_frac[sv] - a.base_drop[sv]) * self.lam_s[sv])
            self.cpu_used += float(C.sum()) * DT
            self.prev_load = load
            self.hist_load = np.roll(self.hist_load, -1, axis=1)
            self.hist_load[:, -1] = load
            self.hist_drop = np.roll(self.hist_drop, -1, axis=1)
            self.hist_drop[:, -1] = self.drop_frac

            if abs(t % DECISION_DT) < 1e-9 and t >= 60:
                self._decide(t, load, fault_closure, act)
            self._check_actions(t)

            cs_win += cs * DT; tot_win += DT; win_t += DT
            if win_t >= WINDOW - 1e-9:
                self.rec_cs.append((t, cs_win / win_t))
                cs_win = tot_win = win_t = 0.0

        return self._metrics()

    # -------------------------------------------------- BC risk model
    def bc_risk(self, sid: int, dom: List[int], remove: bool = True) -> float:
        """Business-weighted fraction of traffic exposed to post-action overload.

        For every service in the blast radius we estimate the utilisation that
        would result from the action and convert the distance to saturation into
        a failure probability.  Critical-path services carry a x3 weight.
        """
        crit = {x for p, k in zip(self.topo.paths, self.topo.path_kind)
                if k == T_CRIT for x in p}
        num = den = 0.0
        for u in set(list(dom) + [sid]):
            sv = self.topo.services[u]
            n_av = sum(1 for i in range(len(self.node[u]))
                       if self.alive[u][i] and self.migrating[u][i] <= 0)
            if remove and u == sid:
                n_av -= 1
            n_av = max(n_av, 1)
            util_after = self.lam_s[u] / max(n_av * sv.mu, 1e-9)
            p_fail = float(np.clip((util_after - 0.85) / 0.35, 0.0, 1.0))
            w = W_CRIT if u in crit else 1.0
            num += w * p_fail * self.lam_s[u]
            den += w * self.lam_s[u]
        return float(np.clip(num / max(den, 1e-9), 0.0, 1.0))

    # -------------------------------------------------- scheduling
    def _cand_actions(self, t, load, fault_closure, act):
        cands = []
        hot = np.where(load > 0.85)[0]
        cold = np.where(load < 0.78)[0]
        for n in hot:
            for s in range(S):
                if len(self.node[s]) <= 1:
                    continue
                for i, nn in enumerate(self.node[s]):
                    if nn != n or not self.alive[s][i] or self.migrating[s][i] > 0:
                        continue
                    for m in cold:
                        if m == n:
                            continue
                        share = 1.0 / len(self.node[s])
                        relief = share * (self.lam_s[s] / self.topo.services[s].mu) * (1.0 - load[m] / 0.85)
                        if relief <= 0.01:
                            continue
                        dom = reverse_reach(self.topo, s)
                        risk = self.bc_risk(s, dom, remove=True)
                        cands.append(dict(kind="migrate", sid=s, src=int(n), dst=int(m),
                                          relief=float(relief), impact=len(dom),
                                          risk=float(min(risk, 1.0))))
        for s in range(S):
            if self.drop_frac[s] > 0.05 or (self.lam_s[s] / self.topo.services[s].mu) > 0.8 * len(self.node[s]):
                for m in cold[:2]:
                    dom = reverse_reach(self.topo, s)
                    risk = self.bc_risk(s, dom, remove=False)
                    cands.append(dict(kind="scale_out", sid=s, src=-1, dst=int(m),
                                      relief=0.25, impact=len(dom), risk=float(min(risk, 1.0))))
        return cands

    def _decide(self, t, load, fault_closure, act):
        m = self.method
        p_org = 0.0
        if m != "HPA" and act and self._clf is not None:
            inc = act[0]
            ticks = gen_tickets(self.rng, inc.kind, 9, int(t))
            node = inc.node if inc.node >= 0 else int(np.argmax(load))
            sid = inc.sid if inc.sid >= 0 else int(np.argmax(self.drop_frac))
            h = self.hist_load[node]
            cpu_z = float((h[-1] - h[:-1].mean()) / (h[:-1].std() + 1e-6)) if len(h) > 2 else 0.0
            d = self.hist_drop[sid]
            lat_z = float((d[-1] - d[:-1].mean()) / (d[:-1].std() + 1e-6)) if len(d) > 2 else 0.0
            cpu_z = float(np.clip(cpu_z, 0.0, 3.5))
            lat_z = float(np.clip(lat_z, 0.0, 3.5))
            burst = min(1.0, len(ticks) / 12.0)
            f = ticket_features(ticks, (cpu_z, lat_z), burst)
            p_org = float(self._clf.predict_proba(f[None, :])[0])
            self.pm_log.append((t, p_org, inc.kind == "org_gate"))
            if m == "AblNoPM":
                p_org = 0.0

        if m == "HPA":
            if t - self.last_action_t < 25:
                return
            for n in np.where(load > 0.85)[0]:
                cs_ = [s for s in range(S) if n in self.node[s]]
                if not cs_:
                    continue
                s = max(cs_, key=lambda x: self.lam_s[x])
                if self.rng.random() < 0.55:
                    cold = int(n)                      # scheduler keeps the pod where it was
                else:
                    cold = int(np.argmin(load))
                self.last_action_t = t
                self._commit(Action("scale_out", s, -1, cold, t, t + 5, impact=1,
                                    relief=0.2, ref_drop=float(self.drop_frac[s])), t)
                return
            return

        if m == "BCMigAgent" and p_org >= GATE_THRESHOLD and act:
            # organisational bottleneck: no resource action, escalate instead
            self._commit(Action("degrade", act[0].sid if act[0].sid >= 0 else 0,
                                t_start=t, t_done=t + 60, impact=1), t)
            return

        cands = self._cand_actions(t, load, fault_closure, act)
        if not cands:
            return
        if m in ("BCMigAgent", "AblNoPM", "AblNoMID"):
            feas = [c for c in cands if c["risk"] <= self.bc_eps]
            if not feas:
                return
            cands = feas

        def score(c):
            base = c["relief"] - self.w_cost * 1.0
            if m in ("Centralised", "AgentNoBC"):
                return base
            return base - 0.6 * self.w_impact * (c["impact"] / 10.0) - 0.4 * c["risk"]

        if m in ("BCMigAgent", "AblNoPM"):
            best = max(c["relief"] for c in cands)
            pool = [c for c in cands if c["relief"] >= RELIEF_BAND * best]
            pick = sorted(pool, key=lambda c: (c["impact"], -c["relief"]))[0]
        elif m == "AblNoMID":
            pick = sorted(cands, key=score, reverse=True)[0]
        else:
            pick = sorted(cands, key=score, reverse=True)[0]

        if pick["relief"] < 0.04:
            return
        a = Action(pick["kind"], pick["sid"], pick["src"], pick["dst"],
                   t_start=t, t_done=t + UNAVAIL_S, impact=pick["impact"],
                   risk=pick["risk"], relief=pick["relief"],
                   load_before=float(load[pick["src"]]) if pick["src"] >= 0 else 0.0,
                   ref_drop=float(self.drop_frac[pick["sid"]]))
        self._commit(a, t)

    def _commit(self, a: Action, t: float):
        self.n_actions += 1
        a.base_drop = self.drop_frac.copy()
        a.healthy = tuple(int(s) for s in range(S) if self.drop_frac[s] < 0.02)
        if self.method != "HPA":
            self.msgs += 3 if a.kind == "migrate" else 1
        if a.kind == "migrate":
            s = a.sid
            for i, n in enumerate(self.node[s]):
                if n == a.src and self.alive[s][i] and self.migrating[s][i] <= 0:
                    self.node[s][i] = a.dst
                    self.migrating[s][i] = a.t_done - t
                    break
        elif a.kind == "scale_out":
            self.node[a.sid].append(a.dst)
            self.alive[a.sid].append(True)
            self.migrating[a.sid].append(a.t_done - t)
        elif a.kind == "scale_in":
            for i, n in enumerate(self.node[a.sid]):
                if n == a.src and len(self.node[a.sid]) > 1:
                    for arr in (self.node, self.alive, self.migrating):
                        arr[a.sid].pop(i)
                    break
        self.actions.append(a)

    def _check_actions(self, t: float):
        for a in self.actions:
            if a.checked or t < a.t_done + 50:
                continue
            a.checked = True
            if a.kind in ("migrate", "scale_out"):
                node_ok = a.src < 0 or self.load[a.src] <= 0.97 * a.load_before
                drop_ok = a.ref_drop is None or self.drop_frac[a.sid] <= 0.90 * a.ref_drop
                if not node_ok and not drop_ok:
                    a.invalid = True
            if self.method == "BCMigAgent" and a.kind == "migrate" and a.impact >= 4:
                recent = self.rec_cs[-4:]
                if len(recent) >= 4 and recent[-1][1] < 0.92 * recent[0][1]:
                    a.rolled_back = True; a.invalid = True; self.rollbacks += 1
                    self.w_impact *= 1.25; self.bc_eps *= 0.95
                    s = a.sid
                    for i, n in enumerate(self.node[s]):
                        if n == a.dst:
                            self.node[s][i] = a.src
                            self.migrating[s][i] = 10.0
                            break

    # -------------------------------------------------- metrics
    def _metrics(self) -> Dict[str, float]:
        mttrs = []
        for inc in self.incidents:
            pre = [v for (tt, v) in self.rec_cs if inc.t0 - 120 <= tt < inc.t0]
            base = float(np.median(pre)) if pre else 0.9
            rec_t = inc.dur
            post = [(tt, v) for (tt, v) in self.rec_cs if tt >= inc.t0]
            for j in range(len(post) - 1):
                if post[j][1] >= 0.92 * base and post[j + 1][1] >= 0.92 * base:
                    rec_t = post[j + 1][0] - inc.t0
                    break
            mttrs.append(rec_t)

        inv = sum(1 for a in self.actions if a.invalid or a.rolled_back)
        inv += sum(1 for a in self.actions if a.kind in ("migrate", "scale_out") and a.relief < 0.06)
        self.invalid = inv
        return dict(
            mttr=float(np.mean(mttrs)),
            mttr_all=[float(x) for x in mttrs],
            csr=float(1.0 - self.total_fail / max(self.total_req, 1.0)),
            collateral_rate=float(self.collateral / max(self.total_req, 1.0)),
            invalid_ratio=float(inv / max(self.n_actions, 1)),
            n_actions=float(self.n_actions),
            mean_impact=float(np.mean([a.impact for a in self.actions])) if self.actions else 0.0,
            util=float(self.cpu_used / (T_END * float(self.nominal_cap.sum()))),
            rollbacks=float(self.rollbacks),
            p_org_mean=float(np.mean([p for (_, p, _) in self.pm_log])) if self.pm_log else 0.0,
        )


def run_one(seed: int, method: str, topo: Topology, eps: float = 0.20,
            load_scale: float = 1.0) -> Dict[str, float]:
    return Episode(seed, method, topo, eps_bc=eps, load_scale=load_scale).run()
