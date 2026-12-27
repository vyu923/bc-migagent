| Method | MTTR (s) | Critical success (%) | Collateral (%) | Invalid actions (%) | Actions | Impact domain | Capacity ratio |
|---|---|---|---|---|---|---|---|
| HPA (threshold autoscaling) | 67.1 ± 13.8 | 99.30 | 0.007 | 0.0 | 35 | 1.00 | 1.38 |
| Centralised greedy scheduler | 22.9 ± 4.7 | 99.81 | 0.065 | 0.6 | 46 | 1.51 | 1.21 |
| Multi-agent, no continuity constraint | 23.5 ± 4.9 | 99.81 | 0.066 | 0.5 | 47 | 1.53 | 1.22 |
| BC-MigAgent (full framework) | 19.9 ± 2.7 | 99.87 | 0.011 | 0.2 | 66 | 1.05 | 1.17 |
| Ablation A1: w/o process-mining gate | 21.7 ± 4.5 | 99.85 | 0.006 | 0.3 | 38 | 1.14 | 1.19 |
| Ablation A2: w/o min-impact-domain selection | 19.8 ± 3.7 | 99.93 | 0.000 | 0.3 | 43 | 0.69 | 1.14 |

| Method | ΔMTTR vs full (s) | p | ΔCollateral (pp) | p | ΔCapacity ratio | p |
|---|---|---|---|---|---|---|
| HPA (threshold autoscaling) | -47.2 (-70%) | 0.000 | +0.003 | 0.884 | -0.21 | 0.000 |
| Centralised greedy scheduler | -3.0 (-13%) | 0.151 | -0.055 | 0.000 | -0.04 | 0.000 |
| Multi-agent, no continuity constraint | -3.6 (-16%) | 0.081 | -0.056 | 0.000 | -0.04 | 0.000 |
| Ablation A1: w/o process-mining gate | -1.9 (-9%) | 0.112 | +0.004 | 0.135 | -0.02 | 0.001 |
| Ablation A2: w/o min-impact-domain selection | +0.1 (+1%) | 0.570 | +0.010 | 0.000 | +0.03 | 0.000 |

| Method | node_degradation | node_net_spike | replica_crash | org_gate |
|---|---|---|---|---|
| HPA (threshold autoscaling) | 16 | 168 | 67 | 17 |
| Centralised greedy scheduler | 16 | 22 | 37 | 17 |
| Multi-agent, no continuity constraint | 16 | 24 | 37 | 18 |
| BC-MigAgent (full framework) | 16 | 16 | 30 | 18 |
| Ablation A1: w/o process-mining gate | 16 | 17 | 37 | 17 |
| Ablation A2: w/o min-impact-domain selection | 16 | 15 | 32 | 17 |