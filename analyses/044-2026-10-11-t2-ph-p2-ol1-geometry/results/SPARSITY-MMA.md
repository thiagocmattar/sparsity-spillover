# T2 sparsity and MMA bypass by size and kappa

All values are percentages, pooled over six layers and all 338 complete validation blocks (500 documents; 692,224 inputs; 1,444 tail tokens excluded). Sparsity is exact-zero fraction of the BF16 runtime operands used in the same untimed counter pass.

| Model | Recipe | kappa | h sparsity (%) | z sparsity (%) | h MMA bypass (%) | z MMA bypass (%) |
|---|---|---:|---:|---:|---:|---:|
| 14M | T2/Ph | 0 | 93.14 | 60.48 | 3.02 | 0.03 |
| 14M | T2/Ph | 0.01 | 93.95 | 65.27 | 4.75 | 0.19 |
| 14M | T2/Ph | 0.05 | 96.26 | 82.83 | 23.03 | 1.71 |
| 14M | T2/Ph | 0.1 | 97.78 | 92.73 | 49.16 | 22.10 |
| 14M | T2/Ph | 0.5 | 99.84 | 99.84 | 90.63 | 98.89 |
| 31M | T2/Ph | 0 | 94.59 | 74.72 | 7.37 | 1.68 |
| 31M | T2/Ph | 0.01 | 95.22 | 79.78 | 11.13 | 3.27 |
| 31M | T2/Ph | 0.05 | 96.94 | 90.01 | 34.33 | 19.67 |
| 31M | T2/Ph | 0.1 | 98.22 | 95.57 | 63.04 | 50.95 |
| 31M | T2/Ph | 0.5 | 99.87 | 99.86 | 96.64 | 99.97 |
| 70M | T2/Ph | 0 | 97.00 | 85.66 | 20.75 | 8.33 |
| 70M | T2/Ph | 0.01 | 97.28 | 86.80 | 24.12 | 8.13 |
| 70M | T2/Ph | 0.05 | 98.32 | 93.32 | 41.74 | 26.88 |
| 70M | T2/Ph | 0.1 | 98.92 | 96.85 | 51.94 | 45.42 |
| 70M | T2/Ph | 0.5 | 99.91 | 99.85 | 92.90 | 96.50 |
| 14M | T2/P2 | 0 | 88.44 | 93.62 | 0.19 | 35.78 |
| 14M | T2/P2 | 0.01 | 90.36 | 95.26 | 0.63 | 43.91 |
| 14M | T2/P2 | 0.05 | 94.37 | 97.92 | 11.15 | 68.49 |
| 14M | T2/P2 | 0.1 | 96.71 | 98.95 | 37.28 | 84.66 |
| 14M | T2/P2 | 0.5 | 99.74 | 99.86 | 85.96 | 99.05 |

OL1 lambda=b=1; seed 1234; final step-712 checkpoints. MMA bypass includes short-row SIMT substitution; it is not zero-product opportunity, FLOPs saved or latency gain. 31M uses opt073-31m-v1; 14M/70M use K050 and k050-70m-v2, in separate sessions.

MMA bypass uses bypassed/(issued+bypassed) instructions in each kernel, including twofold row padding. Integer counts, per-layer reductions, checkpoint identities and source hashes are in [sparsity-mma.json](../data/sparsity-mma.json). Canonical FP16 training diagnostics are separate measurements.
