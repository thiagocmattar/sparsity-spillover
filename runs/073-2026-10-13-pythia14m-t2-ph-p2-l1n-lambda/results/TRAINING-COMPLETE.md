# Complete Run073 training results

Eight L1N conditions completed712 successful updates with no overflow/skipped updates. Loss and activation statistics use all500 validation documents/338 complete T2048 blocks; 1444 tail tokens are excluded. Fractions pool integer counts before division.

| Recipe | Lambda | FP16 loss | h exact zeros | z exact zeros |
|---|---:|---:|---:|---:|
| T2/Ph | 1 | 5.117598 | 93.26% | 66.12% |
| T2/Ph | 1.5 | 5.115077 | 94.89% | 65.31% |
| T2/Ph | 2 | 5.134059 | 95.99% | 65.20% |
| T2/P2 | 1 | 5.295485 | 89.01% | 93.76% |
| T2/P2 | 1.5 | 5.283594 | 90.70% | 95.04% |
| T2/P2 | 2 | 5.288381 | 91.80% | 95.81% |
| T2/Ph | 5 | 5.211214 | 98.10% | 62.03% |
| T2/P2 | 5 | 5.333953 | 95.35% | 97.98% |

[Checkpoint/gradient table](training-checkpoints-complete.csv), [layer/near-zero/RMS table](training-layers-complete.csv), [all stored-weight norms](training-weights-complete.csv), [source identities](training-tables-provenance.json).

FP16 training activations are separate from the BF16 RTX5090 benchmark diagnostics. Latency and executed MMA/SIMT accounting are reported in the final matched benchmark report. Logical opportunities and exact zeros establish no runtime gain.

Ph was restored at712 for final diagnostics; P2 was restored at512 and completed the unchanged schedule. Original interrupted trajectories/checkpoints remain retained. GPU continuation is not claimed bitwise: over183 replayed P2 suffix steps, maximum task-loss difference from the discarded original suffix was0.00105405. This is one selected complete trajectory per condition, not an additional scientific replicate.

Source: [28_training_tables.py](../28_training_tables.py).
