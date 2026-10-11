# Canonical FP16 logical-product opportunity

R_block pools actual zero products in all six block operations; R_model uses the same numerator and includes dense LM-head products in its denominator. R_model,max is the analytic all-zero ceiling for the declared active topology and full T=2048 sequence, independent of the checkpoint. Observed counts include natural zeros outside selected sites, so they need not be bounded by this ceiling. All integer counts, operation breakdowns, coverage and ceiling units remain in data/tables.json. These percentages are logical opportunities, not MMA bypass or speedups.

| Recipe | λ | R_block % | R_model % | R_model,max % |
| --- | ---: | ---: | ---: | ---: |
| T2/Ph | 1 | 15.4620 | 4.6312 | 5.3471 |
| T2/Ph | 1.5 | 15.7343 | 4.7128 | 5.3471 |
| T2/Ph | 2 | 15.9050 | 4.7639 | 5.3471 |
| T2/Ph | 5 | 16.3529 | 4.8981 | 5.3471 |
| T2/P2 | 1 | 16.1268 | 4.8304 | 5.3471 |
| T2/P2 | 1.5 | 17.4354 | 5.2223 | 5.3471 |
| T2/P2 | 2 | 17.7780 | 5.3249 | 5.3471 |
| T2/P2 | 5 | 20.2860 | 6.0761 | 5.3471 |
| Base | 0 | 0.0000 | 0.0000 | 0.0000 |

# Per-operation logical zero-product opportunity

Percentage of actual scalar multiplication products with a zero operand. QK/PV denominators exclude future causal positions. At P2 λ=5, PV has 10.8749% zero-product opportunity outside the h/z reach ceiling, explaining why measured R_model exceeds R_model,max. These counts do not identify an executed sparse-kernel gain.

| Recipe | λ | QKV % | Causal QK % | Causal PV % | Wo % | W1 % | W2 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T2/Ph | 1 | 0.0000 | 0.0000 | 0.0000 | 60.4849 | 0.0000 | 93.1427 |
| T2/Ph | 1.5 | 0.0000 | 0.0000 | 0.0000 | 60.9080 | 0.0000 | 94.9437 |
| T2/Ph | 2 | 0.0000 | 0.0000 | 0.0000 | 61.4200 | 0.0000 | 96.0114 |
| T2/Ph | 5 | 0.0000 | 0.0000 | 0.0000 | 65.6356 | 0.0000 | 98.0933 |
| T2/P2 | 1 | 0.0000 | 0.0000 | 0.5370 | 93.6134 | 0.0000 | 88.4412 |
| T2/P2 | 1.5 | 0.0000 | 0.0000 | 3.7030 | 94.9507 | 0.0000 | 90.9343 |
| T2/P2 | 2 | 0.0000 | 0.0000 | 3.9576 | 96.2759 | 0.0000 | 92.4925 |
| T2/P2 | 5 | 0.0000 | 0.0000 | 10.8749 | 98.0883 | 0.0000 | 95.7591 |
| Base | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
