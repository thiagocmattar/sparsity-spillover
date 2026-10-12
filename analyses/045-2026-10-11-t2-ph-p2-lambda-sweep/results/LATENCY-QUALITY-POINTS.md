# Measured 14M T2 latency-quality coordinates

Quality is X (canonical FP16 loss); latency is Y (BF16 full-forward host median), in a single panel. Lambda timings use qualified K050 on Run072 RTX5090; kappa timings retain Run070 RTX5090. All 16 conditions, repeated λ=1 controls and matched Base references remain. Separate physical cards/sessions are identified below; native alternatives are retained but omitted from the figure.

| GPU | Run | Recipe | κ | λ | Group | Mode | Qualified | Plotted | Loss | Latency ms | Process median range ms |
| --- | ---: | --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: | --- |
| RTX5090 | 70 | Ph | 0 | 1 | kappa=0.0 | native | True | False | 5.128602 | 0.676101 | 0.674607-0.676631 |
| RTX5090 | 70 | Ph | 0 | 1 | kappa=0.0 | candidate | True | True | 5.128602 | 0.587367 | 0.586287-0.587897 |
| RTX5090 | 70 | P2 | 0 | 1 | kappa=0.0 | native | True | False | 5.276822 | 0.675360 | 0.673711-0.676046 |
| RTX5090 | 70 | P2 | 0 | 1 | kappa=0.0 | candidate | True | True | 5.276822 | 0.596748 | 0.595737-0.597381 |
| RTX5090 | 70 | Base | 0 | 0 | kappa=0.0 | native | True | True | 5.208583 | 0.638192 | 0.636847-0.639241 |
| RTX5090 | 70 | Ph | 0.01 | 1 | kappa=0.01 | native | True | False | 5.130649 | 0.676261 | 0.676196-0.676351 |
| RTX5090 | 70 | Ph | 0.01 | 1 | kappa=0.01 | candidate | True | True | 5.130649 | 0.582653 | 0.582317-0.582987 |
| RTX5090 | 70 | P2 | 0.01 | 1 | kappa=0.01 | native | True | False | 5.266845 | 0.675580 | 0.675226-0.675811 |
| RTX5090 | 70 | P2 | 0.01 | 1 | kappa=0.01 | candidate | True | True | 5.266845 | 0.582337 | 0.582162-0.582687 |
| RTX5090 | 70 | Ph | 0.05 | 1 | kappa=0.05 | native | True | False | 5.134379 | 0.676185 | 0.675556-0.677045 |
| RTX5090 | 70 | Ph | 0.05 | 1 | kappa=0.05 | candidate | True | True | 5.134379 | 0.565398 | 0.564687-0.566092 |
| RTX5090 | 70 | P2 | 0.05 | 1 | kappa=0.05 | native | True | False | 5.287717 | 0.675576 | 0.674846-0.676441 |
| RTX5090 | 70 | P2 | 0.05 | 1 | kappa=0.05 | candidate | True | True | 5.287717 | 0.556657 | 0.556357-0.557143 |
| RTX5090 | 70 | Ph | 0.1 | 1 | kappa=0.1 | native | True | False | 5.151098 | 0.676466 | 0.675336-0.678285 |
| RTX5090 | 70 | Ph | 0.1 | 1 | kappa=0.1 | candidate | True | True | 5.151098 | 0.550807 | 0.549402-0.552552 |
| RTX5090 | 70 | P2 | 0.1 | 1 | kappa=0.1 | native | True | False | 5.341188 | 0.675616 | 0.674771-0.677391 |
| RTX5090 | 70 | P2 | 0.1 | 1 | kappa=0.1 | candidate | True | True | 5.341188 | 0.541792 | 0.540837-0.543938 |
| RTX5090 | 70 | Ph | 0.5 | 1 | kappa=0.5 | native | True | False | 5.536255 | 0.675761 | 0.675681-0.675841 |
| RTX5090 | 70 | Ph | 0.5 | 1 | kappa=0.5 | candidate | True | True | 5.536255 | 0.480798 | 0.480659-0.480953 |
| RTX5090 | 70 | P2 | 0.5 | 1 | kappa=0.5 | native | True | False | 5.591691 | 0.675126 | 0.675006-0.675331 |
| RTX5090 | 70 | P2 | 0.5 | 1 | kappa=0.5 | candidate | True | True | 5.591691 | 0.486479 | 0.486348-0.486653 |
| RTX5090 | 72 | Ph | 0 | 1.5 | lambda=1.5 | native | True | False | 5.133361 | 0.679398 | 0.678458-0.679852 |
| RTX5090 | 72 | Ph | 0 | 1.5 | lambda=1.5 | candidate | True | True | 5.133361 | 0.583028 | 0.582508-0.583923 |
| RTX5090 | 72 | P2 | 0 | 1.5 | lambda=1.5 | native | True | False | 5.284990 | 0.679323 | 0.678403-0.679907 |
| RTX5090 | 72 | P2 | 0 | 1.5 | lambda=1.5 | candidate | True | True | 5.284990 | 0.582468 | 0.581773-0.583148 |
| RTX5090 | 72 | Ph | 0 | 1 | lambda=1.5 | native | True | False | 5.128602 | 0.679213 | 0.678262-0.679683 |
| RTX5090 | 72 | Ph | 0 | 1 | lambda=1.5 | candidate | True | True | 5.128602 | 0.589388 | 0.588873-0.589803 |
| RTX5090 | 72 | P2 | 0 | 1 | lambda=1.5 | native | True | False | 5.276822 | 0.678793 | 0.677633-0.679378 |
| RTX5090 | 72 | P2 | 0 | 1 | lambda=1.5 | candidate | True | True | 5.276822 | 0.597408 | 0.597118-0.597803 |
| RTX5090 | 72 | Base | 0 | 0 | lambda=1.5 | native | True | True | 5.208583 | 0.640628 | 0.639403-0.641092 |
| RTX5090 | 72 | Ph | 0 | 2 | lambda=2.0 | native | True | False | 5.146347 | 0.680673 | 0.680257-0.681252 |
| RTX5090 | 72 | Ph | 0 | 2 | lambda=2.0 | candidate | True | True | 5.146347 | 0.579698 | 0.579068-0.579853 |
| RTX5090 | 72 | P2 | 0 | 2 | lambda=2.0 | native | True | False | 5.290441 | 0.680408 | 0.679753-0.680822 |
| RTX5090 | 72 | P2 | 0 | 2 | lambda=2.0 | candidate | True | True | 5.290441 | 0.572938 | 0.572672-0.573538 |
| RTX5090 | 72 | Ph | 0 | 1 | lambda=2.0 | native | True | False | 5.128602 | 0.680258 | 0.680088-0.680438 |
| RTX5090 | 72 | Ph | 0 | 1 | lambda=2.0 | candidate | True | True | 5.128602 | 0.590923 | 0.590562-0.591668 |
| RTX5090 | 72 | P2 | 0 | 1 | lambda=2.0 | native | True | False | 5.276822 | 0.679653 | 0.679173-0.680313 |
| RTX5090 | 72 | P2 | 0 | 1 | lambda=2.0 | candidate | True | True | 5.276822 | 0.598588 | 0.597718-0.599178 |
| RTX5090 | 72 | Base | 0 | 0 | lambda=2.0 | native | True | True | 5.208583 | 0.641468 | 0.641048-0.641918 |
| RTX5090 | 72 | Ph | 0 | 5 | lambda=5.0 | native | True | False | 5.192614 | 0.680122 | 0.679798-0.680672 |
| RTX5090 | 72 | Ph | 0 | 5 | lambda=5.0 | candidate | True | True | 5.192614 | 0.560768 | 0.559873-0.561848 |
| RTX5090 | 72 | P2 | 0 | 5 | lambda=5.0 | native | True | False | 5.372015 | 0.680113 | 0.679623-0.680762 |
| RTX5090 | 72 | P2 | 0 | 5 | lambda=5.0 | candidate | True | True | 5.372015 | 0.555323 | 0.554658-0.556233 |
| RTX5090 | 72 | Ph | 0 | 1 | lambda=5.0 | native | True | False | 5.128602 | 0.679923 | 0.679542-0.680448 |
| RTX5090 | 72 | Ph | 0 | 1 | lambda=5.0 | candidate | True | True | 5.128602 | 0.590663 | 0.590158-0.591103 |
| RTX5090 | 72 | P2 | 0 | 1 | lambda=5.0 | native | True | False | 5.276822 | 0.679542 | 0.679198-0.679873 |
| RTX5090 | 72 | P2 | 0 | 1 | lambda=5.0 | candidate | True | True | 5.276822 | 0.598138 | 0.597433-0.599002 |
| RTX5090 | 72 | Base | 0 | 0 | lambda=5.0 | native | True | True | 5.208583 | 0.641378 | 0.641003-0.641863 |
