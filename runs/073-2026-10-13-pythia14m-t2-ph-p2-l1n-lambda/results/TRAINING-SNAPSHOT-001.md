# Run073 partial training snapshot

Six completed conditions were copied and hash-verified locally. This is a closed interim
snapshot, not the complete eight-condition result. The final lambda5 pair was interrupted
by a Pod stop at 2026-10-13 19:06:07 UTC. Last observed progress was Ph708/P2691;
their final saved state cannot be inferred from those counters and remains uninspected.

RunPod refused restart because the account balance is too low. The stopped Pod
`u2rf7ly40mkbt5` and its 80GB /workspace volume remain retained for rescue.

Canonical task loss uses all500 validation documents /338 complete T2048 blocks,
with1,444 tail tokens excluded. Activations use FP16 training validation; pooled
zero fractions divide summed integer counts. These are activation sparsity measurements.
**RTX5090 latency, qualification and executed MMA/SIMT counters are not measured yet.**
Empty CSV cells denote missing measurements, not zero.

| Recipe | lambda | Validation loss | h exact zeros | z exact zeros |
|---|---:|---:|---:|---:|
| T2/Ph | 1 | 5.117598 | 93.26% | 66.12% |
| T2/Ph | 1.5 | 5.115077 | 94.89% | 65.31% |
| T2/Ph | 2 | 5.134059 | 95.99% | 65.20% |
| T2/P2 | 1 | 5.295485 | 89.01% | 93.76% |
| T2/P2 | 1.5 | 5.283594 | 90.70% | 95.04% |
| T2/P2 | 2 | 5.288381 | 91.80% | 95.81% |

[Checkpoint table](training-checkpoints-001.csv), [per-layer table](training-layers-001.csv),
[source and coverage identities](training-snapshot-001.json).

Source: [23_training_snapshot.py](../23_training_snapshot.py). Same-lambda OL1/Base
references remain sealed for the later matched RTX5090 benchmark. No speedup or
whole-cohort conclusion is supported by this partial snapshot.
