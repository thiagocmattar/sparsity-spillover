# Lambda versus quality and latency at kappa zero

Left: eight unique Ph/P2 checkpoints and a constant Base loss reference. Right: 15 qualified native-graph Blackwell timing observations, retaining all λ=1 controls and three Base references. Base has no OL1 λ; its plotted X identifies the matched timing group. Unqualified measurements are excluded.

| Recipe | κ | λ | Canonical FP16 loss |
| --- | ---: | ---: | ---: |
| Ph | 0 | 1 | 5.128602 |
| Ph | 0 | 1.5 | 5.133361 |
| Ph | 0 | 2 | 5.146347 |
| Ph | 0 | 5 | 5.192614 |
| P2 | 0 | 1 | 5.276822 |
| P2 | 0 | 1.5 | 5.284990 |
| P2 | 0 | 2 | 5.290441 |
| P2 | 0 | 5 | 5.372015 |
| Base | N/A | N/A | 5.208583 |

| Recipe | λ | Group | X | Mode | Qualified | Latency ms | Process median range ms |
| --- | ---: | --- | ---: | --- | --- | ---: | --- |
| Ph | 1.5 | lambda=1.5 | 1.5 | native | True | 0.673593 | 0.657438-0.676739 |
| P2 | 1.5 | lambda=1.5 | 1.5 | native | True | 0.672924 | 0.656998-0.676013 |
| Ph | 1 | lambda=1.5 | 1 | native | True | 0.673163 | 0.657314-0.676263 |
| P2 | 1 | lambda=1.5 | 1 | native | True | 0.673294 | 0.656973-0.676144 |
| Base | N/A | lambda=1.5 | 1.5 | native | True | 0.640849 | 0.625859-0.643328 |
| Ph | 2 | lambda=2.0 | 2 | native | True | 0.662758 | 0.658793-0.675178 |
| P2 | 2 | lambda=2.0 | 2 | native | True | 0.662123 | 0.658273-0.674399 |
| Ph | 1 | lambda=2.0 | 1 | native | True | 0.662634 | 0.658863-0.675143 |
| P2 | 1 | lambda=2.0 | 1 | native | True | 0.662108 | 0.658588-0.674688 |
| Base | N/A | lambda=2.0 | 2 | native | True | 0.630799 | 0.627163-0.642003 |
| Ph | 5 | lambda=5.0 | 5 | native | True | 0.662939 | 0.658543-0.674828 |
| P2 | 5 | lambda=5.0 | 5 | native | True | 0.662513 | 0.657673-0.674558 |
| Ph | 1 | lambda=5.0 | 1 | native | True | 0.663033 | 0.658534-0.674814 |
| P2 | 1 | lambda=5.0 | 1 | native | True | 0.662748 | 0.658049-0.674078 |
| Base | N/A | lambda=5.0 | 5 | native | True | 0.631659 | 0.626588-0.641933 |
