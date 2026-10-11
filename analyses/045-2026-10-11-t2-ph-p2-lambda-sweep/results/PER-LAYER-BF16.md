# Pooled BF16 sparsity and MMA bypass

BF16 candidate path, full 338-block validation; **numerically unqualified**. Layers use zero-based indices 0–5. h is post-nonlinearity/gate before MLP W2; z is concatenated PV context/gate before attention Wo. Exact sparsity is zeros/elements. MMA bypass is bypassed/(issued+bypassed); it includes SIMT substitution and padded MMA work. Integer numerators/denominators and SIMT products are retained in ../data/tables.json. These arithmetic counters do not establish runtime gains. λ=1 controls have identical counter values in all three lambda benchmark groups and are shown once.

| Recipe | λ | h zero % | z zero % | h MMA bypass % | z MMA bypass % | h SIMT products | z SIMT products |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T2/Ph | 1 | 93.14 | 60.48 | 3.02 | 0.03 | 2512512 | 0 |
| T2/Ph | 1.5 | 94.94 | 60.90 | 5.92 | 0.00 | 6248576 | 0 |
| T2/Ph | 2 | 96.01 | 61.44 | 8.97 | 1.11 | 12328960 | 0 |
| T2/Ph | 5 | 98.09 | 65.63 | 24.32 | 0.45 | 85632896 | 0 |
| T2/P2 | 1 | 88.44 | 93.62 | 0.19 | 35.78 | 0 | 91166720 |
| T2/P2 | 1.5 | 90.95 | 94.90 | 0.69 | 41.22 | 0 | 143343360 |
| T2/P2 | 2 | 92.50 | 96.27 | 1.41 | 58.69 | 22144 | 241963776 |
| T2/P2 | 5 | 95.76 | 98.06 | 7.37 | 78.16 | 3974144 | 282862592 |
| Base | 0 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0 |

# T2/Ph per-layer BF16 sparsity and MMA bypass

BF16 candidate path, full 338-block validation; **numerically unqualified**. Layers use zero-based indices 0–5. h is post-nonlinearity/gate before MLP W2; z is concatenated PV context/gate before attention Wo. Exact sparsity is zeros/elements. MMA bypass is bypassed/(issued+bypassed); it includes SIMT substitution and padded MMA work. Integer numerators/denominators and SIMT products are retained in ../data/tables.json. These arithmetic counters do not establish runtime gains. λ=1 controls have identical counter values in all three lambda benchmark groups and are shown once.

| λ | Layer | h zero % | z zero % | h MMA bypass % | z MMA bypass % |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 80.42 | 51.80 | 0.00 | 0.00 |
| 1 | 1 | 97.15 | 57.92 | 6.71 | 0.00 |
| 1 | 2 | 96.50 | 61.03 | 4.13 | 0.00 |
| 1 | 3 | 96.29 | 62.68 | 4.07 | 0.00 |
| 1 | 4 | 95.13 | 65.99 | 2.56 | 0.00 |
| 1 | 5 | 93.33 | 63.45 | 0.66 | 0.17 |
| 1.5 | 0 | 86.54 | 43.63 | 0.01 | 0.00 |
| 1.5 | 1 | 97.92 | 60.85 | 14.10 | 0.00 |
| 1.5 | 2 | 96.99 | 67.88 | 6.37 | 0.00 |
| 1.5 | 3 | 96.95 | 62.98 | 7.20 | 0.00 |
| 1.5 | 4 | 96.37 | 66.97 | 5.95 | 0.00 |
| 1.5 | 5 | 94.90 | 63.11 | 1.91 | 0.02 |
| 2 | 0 | 90.11 | 39.51 | 0.02 | 0.00 |
| 2 | 1 | 97.97 | 65.26 | 14.04 | 0.00 |
| 2 | 2 | 98.06 | 68.10 | 17.23 | 6.64 |
| 2 | 3 | 97.54 | 65.72 | 11.60 | 0.02 |
| 2 | 4 | 96.81 | 64.46 | 7.69 | 0.00 |
| 2 | 5 | 95.55 | 65.57 | 3.26 | 0.02 |
| 5 | 0 | 96.02 | 34.82 | 1.77 | 0.00 |
| 5 | 1 | 99.02 | 73.56 | 42.34 | 0.48 |
| 5 | 2 | 98.77 | 72.02 | 32.58 | 0.00 |
| 5 | 3 | 98.55 | 72.03 | 26.46 | 0.02 |
| 5 | 4 | 98.40 | 72.45 | 26.76 | 0.00 |
| 5 | 5 | 97.81 | 68.88 | 15.99 | 2.20 |

# T2/P2 per-layer BF16 sparsity and MMA bypass

BF16 candidate path, full 338-block validation; **numerically unqualified**. Layers use zero-based indices 0–5. h is post-nonlinearity/gate before MLP W2; z is concatenated PV context/gate before attention Wo. Exact sparsity is zeros/elements. MMA bypass is bypassed/(issued+bypassed); it includes SIMT substitution and padded MMA work. Integer numerators/denominators and SIMT products are retained in ../data/tables.json. These arithmetic counters do not establish runtime gains. λ=1 controls have identical counter values in all three lambda benchmark groups and are shown once.

| λ | Layer | h zero % | z zero % | h MMA bypass % | z MMA bypass % |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 70.57 | 87.34 | 0.00 | 3.92 |
| 1 | 1 | 93.24 | 96.59 | 0.31 | 47.34 |
| 1 | 2 | 93.75 | 93.39 | 0.30 | 13.56 |
| 1 | 3 | 92.01 | 94.08 | 0.20 | 38.30 |
| 1 | 4 | 91.85 | 92.48 | 0.27 | 43.67 |
| 1 | 5 | 89.24 | 97.83 | 0.07 | 67.89 |
| 1.5 | 0 | 76.11 | 88.48 | 0.00 | 7.94 |
| 1.5 | 1 | 94.90 | 95.26 | 0.99 | 43.23 |
| 1.5 | 2 | 95.24 | 97.20 | 0.94 | 53.83 |
| 1.5 | 3 | 94.36 | 96.53 | 0.97 | 40.96 |
| 1.5 | 4 | 94.07 | 94.02 | 0.92 | 35.05 |
| 1.5 | 5 | 91.05 | 97.93 | 0.33 | 66.33 |
| 2 | 0 | 80.08 | 89.63 | 0.00 | 9.83 |
| 2 | 1 | 95.81 | 95.97 | 2.10 | 53.81 |
| 2 | 2 | 96.09 | 98.51 | 2.42 | 83.37 |
| 2 | 3 | 95.55 | 97.53 | 2.40 | 46.37 |
| 2 | 4 | 94.83 | 96.79 | 1.02 | 65.46 |
| 2 | 5 | 92.62 | 99.19 | 0.54 | 93.30 |
| 5 | 0 | 89.24 | 94.28 | 0.02 | 32.40 |
| 5 | 1 | 97.40 | 99.13 | 8.64 | 96.78 |
| 5 | 2 | 97.87 | 96.94 | 12.94 | 54.65 |
| 5 | 3 | 97.26 | 99.29 | 9.67 | 95.56 |
| 5 | 4 | 97.01 | 99.51 | 8.77 | 97.98 |
| 5 | 5 | 95.75 | 99.20 | 4.18 | 91.62 |

# Base per-layer BF16 sparsity and MMA bypass

BF16 candidate path, full 338-block validation; **numerically unqualified**. Layers use zero-based indices 0–5. h is post-nonlinearity/gate before MLP W2; z is concatenated PV context/gate before attention Wo. Exact sparsity is zeros/elements. MMA bypass is bypassed/(issued+bypassed); it includes SIMT substitution and padded MMA work. Integer numerators/denominators and SIMT products are retained in ../data/tables.json. These arithmetic counters do not establish runtime gains. λ=1 controls have identical counter values in all three lambda benchmark groups and are shown once.

| λ | Layer | h zero % | z zero % | h MMA bypass % | z MMA bypass % |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0 | 1 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0 | 2 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0 | 3 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0 | 4 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0 | 5 | 0.00 | 0.00 | 0.00 | 0.00 |
