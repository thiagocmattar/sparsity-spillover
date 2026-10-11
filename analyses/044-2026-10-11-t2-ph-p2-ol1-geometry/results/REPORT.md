# T2/Ph versus T2/P2 OL1 geometry

| kappa | Recipe | Removed/task median (%) | IQR (%) | Median r/b | Cap-active / 712 |
|---:|---|---:|---|---:|---:|
| 0 | P2 | 1.508596 | 1.225293-1.981190 | 0.752072 | 11 |
| 0 | Ph | 1.940040 | 1.638635-2.614217 | 0.357087 | 2 |
| 0.01 | P2 | 1.200227 | 0.808937-1.678854 | 0.572948 | 14 |
| 0.01 | Ph | 1.930712 | 1.540382-2.326716 | 0.354303 | 2 |
| 0.05 | P2 | 0.828591 | 0.526264-1.082892 | 0.359860 | 2 |
| 0.05 | Ph | 1.101623 | 0.803005-1.383245 | 0.236379 | 2 |
| 0.1 | P2 | 0.487080 | 0.350451-0.656838 | 0.255482 | 2 |
| 0.1 | Ph | 0.477070 | 0.384157-0.715510 | 0.170250 | 2 |
| 0.5 | P2 | 0.000000 | 0.000000-0.089151 | 0.114584 | 2 |
| 0.5 | Ph | 0.015976 | 0.006053-0.030781 | 0.030033 | 1 |

One seed; historical Ph training sessions. Ph averages 6 tensors, P2 12; eligible pools are 65/69 tensors. Global geometry does not isolate z or demonstrate quality/latency gains.

IQRs describe training-step variation. All aligned zeros and first zero-LR boundaries are included. The shaded left-axis region is linear below .001%; the right axis is logarithmic. The retained logs, executed geometry-code identities and full traces are in [geometry.json](../data/geometry.json).

The companion [pressure-budget figure by kappa](../figures/02-t2-ph-p2-pressure-budget-by-kappa.pdf)
shows the same unsmoothed traces in separate Ph/P2 panels with a common threshold
legend and identical logarithmic axes. Its [observation](../observations/002-pressure-budget-by-kappa.md)
includes per-threshold median and final ratios, source provenance and visual QA.
