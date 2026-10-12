# Lambda versus quality and latency at kappa zero

Left: eight unique Ph/P2 checkpoints and a constant Base loss reference. Right: 12 qualified K050 recipe observations and three matched native-graph Base observations, all from one Run072 RTX5090. The three λ=1 retimings per recipe remain separate. Base has no OL1 λ; its plotted X identifies the matched timing group.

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
| Ph | 1.5 | lambda=1.5 | 1.5 | candidate | True | 0.583028 | 0.582508-0.583923 |
| P2 | 1.5 | lambda=1.5 | 1.5 | candidate | True | 0.582468 | 0.581773-0.583148 |
| Ph | 1 | lambda=1.5 | 1 | candidate | True | 0.589388 | 0.588873-0.589803 |
| P2 | 1 | lambda=1.5 | 1 | candidate | True | 0.597408 | 0.597118-0.597803 |
| Base | N/A | lambda=1.5 | 1.5 | native | True | 0.640628 | 0.639403-0.641092 |
| Ph | 2 | lambda=2.0 | 2 | candidate | True | 0.579698 | 0.579068-0.579853 |
| P2 | 2 | lambda=2.0 | 2 | candidate | True | 0.572938 | 0.572672-0.573538 |
| Ph | 1 | lambda=2.0 | 1 | candidate | True | 0.590923 | 0.590562-0.591668 |
| P2 | 1 | lambda=2.0 | 1 | candidate | True | 0.598588 | 0.597718-0.599178 |
| Base | N/A | lambda=2.0 | 2 | native | True | 0.641468 | 0.641048-0.641918 |
| Ph | 5 | lambda=5.0 | 5 | candidate | True | 0.560768 | 0.559873-0.561848 |
| P2 | 5 | lambda=5.0 | 5 | candidate | True | 0.555323 | 0.554658-0.556233 |
| Ph | 1 | lambda=5.0 | 1 | candidate | True | 0.590663 | 0.590158-0.591103 |
| P2 | 1 | lambda=5.0 | 1 | candidate | True | 0.598138 | 0.597433-0.599002 |
| Base | N/A | lambda=5.0 | 5 | native | True | 0.641378 | 0.641003-0.641863 |
