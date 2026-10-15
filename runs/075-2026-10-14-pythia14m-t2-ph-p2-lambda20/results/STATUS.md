# Run075 complete

Four 14M conditions at lambda=20 and kappa=0 completed 712 updates without
skips: OL1/L1N with T2/Ph/T2/P2. The complete scientific verifier passed.
All 48 model snapshots and 12 complete resume states remain local.

Frozen K050 was tested with retimed lambda=10 and Base references on one physical
RTX5090. All six full processes and two excluded smokes completed; every graph
implementation passed 30 checkpoint/process checks over all 338 blocks each.
All benchmark, control and training transfer hashes passed before teardown.

Every lambda=20 model has higher canonical FP16 validation loss and lower
observed BF16 K050 latency than its lambda=10 match. All four also trade worse
quality for lower latency against the strongest qualified Base reference.
This is one-seed evidence with cross-lambda timing in separate process groups.

- [Measured report](REPORT.md), [checkpoint metrics](checkpoint-metrics.csv).
- [Per-layer sparsity, RMS and MMA/SIMT](per-layer-metrics.csv).
- [Benchmark weight statistics](weight-statistics.csv).
- [Canonical training diagnostics](training-checkpoints-complete.csv), [layers](training-layers-complete.csv).
- [Observation and interpretation](../observations/001-lambda20-results.md).
- [Qualification](qualification-summary.json), [source provenance](table-provenance.json).

Both owned Pods are deleted and scheduled guards retired. No owned cloud storage
remains; existing foreign resources were unchanged. Provisional duration/rate
compute cost is USD10.7793, or USD11.2793 with the conservative approved storage
allowance, within the USD22 cap. Latest posted USD8.456191 remains incomplete and
excludes RTX5090 charges. [Cost record](../prelaunch/cost-closeout-001.json).
