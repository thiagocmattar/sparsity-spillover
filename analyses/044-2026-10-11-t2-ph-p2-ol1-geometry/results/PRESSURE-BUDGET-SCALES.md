# T2/Ph pressure budget: 31M and 70M

| Scale | kappa | Median r/b | Final r/b | Range | Cap-active / 712 |
|---|---:|---:|---:|---|---:|
| 31M | 0 | 0.164266 | 0.264715 | 0.128565-15.915963 | 2 |
| 31M | 0.01 | 0.146093 | 0.186695 | 0.119391-22.358097 | 3 |
| 31M | 0.05 | 0.126353 | 0.139944 | 0.103637-15.869813 | 2 |
| 31M | 0.1 | 0.119395 | 0.130926 | 0.094678-15.945129 | 2 |
| 31M | 0.5 | 0.022618 | 0.020898 | 0.017626-9.262099 | 1 |
| 70M | 0 | 0.142194 | 0.245519 | 0.099594-18.490067 | 2 |
| 70M | 0.01 | 0.135894 | 0.208236 | 0.096107-19.925751 | 2 |
| 70M | 0.05 | 0.108107 | 0.137474 | 0.084715-18.502326 | 2 |
| 70M | 0.1 | 0.084383 | 0.093061 | 0.069049-16.240899 | 3 |
| 70M | 0.5 | 0.015868 | 0.011796 | 0.011611-6.264533 | 1 |

One seed; separate training sessions and different architecture widths/parameter vectors. Global adaptive geometry is descriptive; no quality/latency benefit or scaling law established.

All 712 steps per condition, including the first zero-LR boundary; lambda=b=1. Full traces and source hashes: [pressure-budget-scales.json](../data/pressure-budget-scales.json).
