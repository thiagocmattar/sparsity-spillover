# Measured 14M T2 latency-quality coordinates

Quality is X (canonical FP16 loss); latency is Y (BF16 full-forward host median), in a single panel. Only the fastest qualified native graph/K050 is displayed per checkpoint, GPU and group. All 16 measured grid conditions, repeated λ=1 controls and Base references remain. The full evidence inventory is retained below; omitted timings are not plotted.

| GPU | Recipe | κ | λ | Group | Mode | Qualified | Plotted | Loss | Latency ms | Process median range ms |
| --- | --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: | --- |
| RTX5090 | Ph | 0 | 1 | kappa=0.0 | native | True | False | 5.128602 | 0.676101 | 0.674607-0.676631 |
| RTX5090 | Ph | 0 | 1 | kappa=0.0 | candidate | True | True | 5.128602 | 0.587367 | 0.586287-0.587897 |
| RTX5090 | P2 | 0 | 1 | kappa=0.0 | native | True | False | 5.276822 | 0.675360 | 0.673711-0.676046 |
| RTX5090 | P2 | 0 | 1 | kappa=0.0 | candidate | True | True | 5.276822 | 0.596748 | 0.595737-0.597381 |
| RTX5090 | Base | 0 | 0 | kappa=0.0 | native | True | True | 5.208583 | 0.638192 | 0.636847-0.639241 |
| RTX5090 | Ph | 0.01 | 1 | kappa=0.01 | native | True | False | 5.130649 | 0.676261 | 0.676196-0.676351 |
| RTX5090 | Ph | 0.01 | 1 | kappa=0.01 | candidate | True | True | 5.130649 | 0.582653 | 0.582317-0.582987 |
| RTX5090 | P2 | 0.01 | 1 | kappa=0.01 | native | True | False | 5.266845 | 0.675580 | 0.675226-0.675811 |
| RTX5090 | P2 | 0.01 | 1 | kappa=0.01 | candidate | True | True | 5.266845 | 0.582337 | 0.582162-0.582687 |
| RTX5090 | Ph | 0.05 | 1 | kappa=0.05 | native | True | False | 5.134379 | 0.676185 | 0.675556-0.677045 |
| RTX5090 | Ph | 0.05 | 1 | kappa=0.05 | candidate | True | True | 5.134379 | 0.565398 | 0.564687-0.566092 |
| RTX5090 | P2 | 0.05 | 1 | kappa=0.05 | native | True | False | 5.287717 | 0.675576 | 0.674846-0.676441 |
| RTX5090 | P2 | 0.05 | 1 | kappa=0.05 | candidate | True | True | 5.287717 | 0.556657 | 0.556357-0.557143 |
| RTX5090 | Ph | 0.1 | 1 | kappa=0.1 | native | True | False | 5.151098 | 0.676466 | 0.675336-0.678285 |
| RTX5090 | Ph | 0.1 | 1 | kappa=0.1 | candidate | True | True | 5.151098 | 0.550807 | 0.549402-0.552552 |
| RTX5090 | P2 | 0.1 | 1 | kappa=0.1 | native | True | False | 5.341188 | 0.675616 | 0.674771-0.677391 |
| RTX5090 | P2 | 0.1 | 1 | kappa=0.1 | candidate | True | True | 5.341188 | 0.541792 | 0.540837-0.543938 |
| RTX5090 | Ph | 0.5 | 1 | kappa=0.5 | native | True | False | 5.536255 | 0.675761 | 0.675681-0.675841 |
| RTX5090 | Ph | 0.5 | 1 | kappa=0.5 | candidate | True | True | 5.536255 | 0.480798 | 0.480659-0.480953 |
| RTX5090 | P2 | 0.5 | 1 | kappa=0.5 | native | True | False | 5.591691 | 0.675126 | 0.675006-0.675331 |
| RTX5090 | P2 | 0.5 | 1 | kappa=0.5 | candidate | True | True | 5.591691 | 0.486479 | 0.486348-0.486653 |
| Blackwell | Ph | 0 | 1.5 | lambda=1.5 | native | True | True | 5.133361 | 0.673593 | 0.657438-0.676739 |
| Blackwell | Ph | 0 | 1.5 | lambda=1.5 | candidate | False | False | 5.133361 | 0.624558 | 0.609664-0.628304 |
| Blackwell | P2 | 0 | 1.5 | lambda=1.5 | native | True | True | 5.284990 | 0.672924 | 0.656998-0.676013 |
| Blackwell | P2 | 0 | 1.5 | lambda=1.5 | candidate | False | False | 5.284990 | 0.616863 | 0.601253-0.620398 |
| Blackwell | Ph | 0 | 1 | lambda=1.5 | native | True | True | 5.128602 | 0.673163 | 0.657314-0.676263 |
| Blackwell | Ph | 0 | 1 | lambda=1.5 | candidate | False | False | 5.128602 | 0.631718 | 0.616283-0.635853 |
| Blackwell | P2 | 0 | 1 | lambda=1.5 | native | True | True | 5.276822 | 0.673294 | 0.656973-0.676144 |
| Blackwell | P2 | 0 | 1 | lambda=1.5 | candidate | False | False | 5.276822 | 0.627964 | 0.611434-0.632114 |
| Blackwell | Base | 0 | 0 | lambda=1.5 | native | True | True | 5.208583 | 0.640849 | 0.625859-0.643328 |
| Blackwell | Ph | 0 | 2 | lambda=2.0 | native | True | True | 5.146347 | 0.662758 | 0.658793-0.675178 |
| Blackwell | Ph | 0 | 2 | lambda=2.0 | candidate | False | False | 5.146347 | 0.610693 | 0.607389-0.622053 |
| Blackwell | P2 | 0 | 2 | lambda=2.0 | native | True | True | 5.290441 | 0.662123 | 0.658273-0.674399 |
| Blackwell | P2 | 0 | 2 | lambda=2.0 | candidate | False | False | 5.290441 | 0.597889 | 0.593988-0.609588 |
| Blackwell | Ph | 0 | 1 | lambda=2.0 | native | True | True | 5.128602 | 0.662634 | 0.658863-0.675143 |
| Blackwell | Ph | 0 | 1 | lambda=2.0 | candidate | False | False | 5.128602 | 0.622123 | 0.618628-0.633464 |
| Blackwell | P2 | 0 | 1 | lambda=2.0 | native | True | True | 5.276822 | 0.662108 | 0.658588-0.674688 |
| Blackwell | P2 | 0 | 1 | lambda=2.0 | candidate | False | False | 5.276822 | 0.616649 | 0.613663-0.629654 |
| Blackwell | Base | 0 | 0 | lambda=2.0 | native | True | True | 5.208583 | 0.630799 | 0.627163-0.642003 |
| Blackwell | Ph | 0 | 5 | lambda=5.0 | native | True | True | 5.192614 | 0.662939 | 0.658543-0.674828 |
| Blackwell | Ph | 0 | 5 | lambda=5.0 | candidate | False | False | 5.192614 | 0.591858 | 0.587689-0.604004 |
| Blackwell | P2 | 0 | 5 | lambda=5.0 | native | True | True | 5.372015 | 0.662513 | 0.657673-0.674558 |
| Blackwell | P2 | 0 | 5 | lambda=5.0 | candidate | False | False | 5.372015 | 0.581378 | 0.576859-0.593064 |
| Blackwell | Ph | 0 | 1 | lambda=5.0 | native | True | True | 5.128602 | 0.663033 | 0.658534-0.674814 |
| Blackwell | Ph | 0 | 1 | lambda=5.0 | candidate | False | False | 5.128602 | 0.622768 | 0.617978-0.633204 |
| Blackwell | P2 | 0 | 1 | lambda=5.0 | native | True | True | 5.276822 | 0.662748 | 0.658049-0.674078 |
| Blackwell | P2 | 0 | 1 | lambda=5.0 | candidate | False | False | 5.276822 | 0.617574 | 0.613174-0.629093 |
| Blackwell | Base | 0 | 0 | lambda=5.0 | native | True | True | 5.208583 | 0.631659 | 0.626588-0.641933 |
