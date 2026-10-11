# Full-validation quality

Cross entropy, lower is better. All 500 documents: 338 complete 2,048-token blocks, 691,886 predicted tokens; 1,444-token tail excluded. FP16 canonical evaluation uses the original training model; BF16 losses use the benchmark path. These are separate precision contracts. BF16 losses were identical in every retained process of each checkpoint. λ=1 and Base are historical training controls; all were retimed in the current GPU session. The failed K050 logit gate persists despite small aggregate loss differences.

| Recipe | λ | Canonical FP16 loss | Δ FP16 vs λ=1 | Native BF16 loss | K050 BF16 loss (unqualified) | K050 minus native | K050 qualification |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T2/Ph | 1 | 5.128602 | 0.000000 | 5.129928 | 5.129925 | -0.000003290 | failed |
| T2/Ph | 1.5 | 5.133361 | 0.004759 | 5.134427 | 5.134391 | -0.000036036 | failed |
| T2/Ph | 2 | 5.146347 | 0.017745 | 5.148052 | 5.148042 | -0.000010293 | failed |
| T2/Ph | 5 | 5.192614 | 0.064012 | 5.198590 | 5.198598 | 0.000008096 | failed |
| T2/P2 | 1 | 5.276822 | 0.000000 | 5.281476 | 5.281417 | -0.000059800 | failed |
| T2/P2 | 1.5 | 5.284990 | 0.008168 | 5.300799 | 5.300822 | 0.000022928 | failed |
| T2/P2 | 2 | 5.290441 | 0.013619 | 5.297795 | 5.297674 | -0.000120337 | failed |
| T2/P2 | 5 | 5.372015 | 0.095193 | 5.382861 | 5.382827 | -0.000033569 | failed |
| Base | 0 | 5.208583 | — | 5.209971 | 5.209999 | 0.000028455 | failed |
