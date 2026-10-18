# 14M lambda sweep: loss, exact zeros and MMA bypass

Each cell: **[FP16 validation loss, BF16 h/z sparsity (%), BF16 h/z MMA bypass (%)]**.

All gated recipes use kappa_h=kappa_z=0, 712 updates and seed1234. Full validation covers all500 MiniPile documents, 338 complete2048-token blocks; 1444 tail tokens are excluded. Rates pool integer counts across six layers before division.

| Recipe | lambda=1 | lambda=1.5 | lambda=2 | lambda=5 | lambda=10 | lambda=20 | lambda=50 |
|---|---|---|---|---|---|---|---|
| T2/Ph / OL1 | [5.128602, 93.14/60.48, 3.02/0.03] | [5.133361, 94.94/60.90, 5.92/0.00] | [5.146347, 96.01/61.44, 8.97/1.11] | [5.192614, 98.09/65.63, 24.32/0.45] | [5.222345, 98.71/65.02, 37.57/0.93] | [5.235405, 99.11/66.70, 50.71/0.01] | [5.241145, 99.59/68.14, 76.48/0.23] |
| T2/Ph / L1N | [5.117598, 93.26/66.12, 5.64/0.09] | [5.115077, 94.89/65.32, 10.18/0.10] | [5.134059, 95.99/65.21, 16.42/0.22] | [5.211214, 98.10/62.05, 32.26/0.02] | [5.392093, 99.27/58.45, 59.11/0.00] | [5.639795, 99.77/54.07, 86.77/0.00] | [5.862928, 99.96/53.85, 98.37/0.00] |
| T2/P2 / OL1 | [5.276822, 88.44/93.62, 0.19/35.78] | [5.284990, 90.95/94.90, 0.69/41.22] | [5.290441, 92.50/96.27, 1.41/58.69] | [5.372015, 95.76/98.06, 7.37/78.16] | [5.491660, 97.36/98.89, 16.94/87.67] | [5.569263, 98.22/99.27, 29.53/91.21] | [5.638694, 98.64/99.38, 38.73/93.57] |
| T2/P2 / L1N | [5.295485, 89.00/93.76, 0.41/35.99] | [5.283594, 90.70/95.04, 0.90/45.39] | [5.288381, 91.80/95.80, 1.44/52.79] | [5.333953, 95.35/97.98, 7.75/74.37] | [5.493936, 97.09/98.69, 22.43/86.44] | [5.670575, 98.49/99.27, 43.98/93.16] | [5.895886, 99.53/99.76, 75.74/99.32]* |

**Native Base:** [5.208583, 0.00/0.00, 0.00/0.00]. Base has no lambda or gate threshold.

Base's nonzero exact-zero fractions round to0.00%. Other displayed0.00% rates may also be positive below rounding precision. Loss is lower-is-better. MMA bypass is bypassed/(issued+bypassed) K050 atoms, including padding and SIMT substitution; it is arithmetic accounting, not measured speedup.

* T2/P2 L1N lambda50 failed K050 elementwise-logit qualification at validation input324 in all three processes. Its retained MMA counters are diagnostic only. The native FP16 validation loss is valid independently of this kernel failure.

[Unrounded values and integer counts](metrics.csv), [source hashes](../data/provenance.json), [figure and interpretation](../observations/001-lambda-closeout.md).
