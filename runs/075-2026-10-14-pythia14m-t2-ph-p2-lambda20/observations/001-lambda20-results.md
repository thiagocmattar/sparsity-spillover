# Lambda20 worsens quality while modestly reducing measured latency

## Question and method

Does lambda=20 improve the quality/latency trade-off over lambda=10 for T2/Ph and
T2/P2 with ordinary L1 (L1N) or OL1? Four fresh random-pretraining conditions use
the same initial parameters, MiniPile cache/order, seeds1234, 712 successful
updates, FP16 recipe and scalar one-sided h/z gates at kappa0 as Run074.
Ph averages six post-gate h tensor means; P2 averages twelve h/z tensor means.
L1N clips the joint task+lambdaL1 gradient before AdamW; OL1 uses task-only
moments, conflict projection and relative correction budget b=1. Equal lambda
does not equate effective pressure or isolate projection alone.

All four lambda=10 references and Base were retimed alongside lambda=20 on one
physical RTX5090, UUID`c7da1ffd-ea91-bdf5-5a95-3d8dd8523449`. The five frozen K050
implementation files remain byte-identical to Run072; no kernel/tolerance change.
Two five-checkpoint groups each use three fresh full processes and one excluded
smoke. Canonical quality is FP16; inference diagnostics/timing are BF16.

## Coverage and table legend

Quality and numerical qualification cover all 500 MiniPile validation documents,
338 complete2048-token blocks,692224 input tokens/691886 predictions;1444 tail
tokens excluded. Counts pool integer numerators/denominators before division.
Timing uses B1/T2048 uncached full causal forward, all 50304 logits and resident
inputs. Synchronized host time includes recurring gates/detection/packing and
logits; staging/setup/capture are excluded. Each within-group method/Base
comparison retains1344 paired observations:64 inputs, seven passes, three
processes. Base's fastest qualified same-session implementation is native graph;
native eager remains the PyTorch application baseline. No-skip is diagnostic.

The table reports lambda=20/kappa0. Sparsity is exact-zero mass. MMA bypass is
bypassed/(issued+bypassed), including padding/SIMT substitution; it is arithmetic
accounting, not a runtime saving. Latency uses qualified K050. h/z columns pool
all six layers. Full per-layer near-zero counts, RMS/L2, weights and MMA/SIMT
are in the linked CSVs. Peak reserved memory7.34765625GiB is the process peak
across five checkpoints, not model-specific memory.

| Recipe | Method | FP16 loss | h zeros % | z zeros % | h MMA bypass % | z MMA bypass % | Host ms |
|---|---|---:|---:|---:|---:|---:|---:|
| T2/Ph | OL1 | 5.235405 | 99.11 | 66.70 | 50.71 | 0.005 | 0.577506 |
| T2/Ph | L1N | 5.639795 | 99.77 | 54.07 | 86.77 | <0.001 | 0.564896 |
| T2/P2 | OL1 | 5.569263 | 98.22 | 99.27 | 29.53 | 91.21 | 0.562917 |
| T2/P2 | L1N | 5.670575 | 98.49 | 99.27 | 43.98 | 93.16 | 0.556136 |

Base has FP16 loss5.208583 and qualified native-graph host latency.683408ms in
the lambda=20 group (.682367ms in the lambda=10 group). Its native eager
application latency is3.497448ms in the lambda=20 group. Practical comparisons
use the stronger native-graph reference, not the slower application boundary.

## Measured result

All six full processes qualify K050, native graph and no-skip against each
checkpoint's own native eager. Each implementation has30 checkpoint/process
checks covering338 blocks each, with zero failed blocks. K050 maximum absolute
logit deviation.25 and relativeL2.00005405234 are within the unchanged bounds;
native graph and no-skip were numerically identical to native eager.

Every lambda=20 condition has higher canonical loss than its lambda=10 match:
Ph+.013060 OL1/+.247703 L1N; P2+.077604 OL1/+.176639 L1N. Observed absolute
K050 latency is lower by approximately.86%/1.85% for Ph OL1/L1N and1.55%/3.75%
for P2 OL1/L1N. These percentages compare aggregate host medians between process
groups, not within-process paired lambda effects.

All lambda=20 points trade worse quality for lower measured latency against Base
and against their own lambda=10 matches. None establishes a combined quality and
latency improvement. Large h bypass for Ph L1N does not by itself establish a
practical benefit. Atlambda=20, OL1 has lower loss and higher latency than L1N for
each pressure recipe in this cohort.

## Caveats and retention

One initialization and a fixed horizon limit robustness/generalization. Training
inputs are matched; this compares whole interventions. Cross-lambda measurements
use separate process groups on one physical GPU. Cross-run absolute latency
also changes physical host/environment, so use these retimed lambda=10 references
and Base rather than subtracting a previous GPU's raw timings.

All 48 model snapshots,12 complete resume states and approved training-time
gradient/clipping/OL1 geometry, activation, weight and logical traces remain local.
All248 condition files/18 terminal controls and78 benchmark files/three additional
closed controls were copied/hash-verified before Pod deletion. Both owned Pods
are deleted and guards retired; foreign resources unchanged. No manuscript edit,
new clipping sweep or finding promotion is included.

## Sources

- [Confirmed config](../config.yaml), [training scientific verification](../artifacts/verification.json).
- [Complete benchmark report](../results/REPORT.md), [checkpoint metrics](../results/checkpoint-metrics.csv).
- [Per-layer metrics](../results/per-layer-metrics.csv), [weight statistics](../results/weight-statistics.csv).
- [Canonical training tables](../results/training-checkpoints-complete.csv), [training layers](../results/training-layers-complete.csv).
- [Qualification summary](../results/qualification-summary.json), [table provenance](../results/table-provenance.json).
- Generating scripts: [21_report.py](../inference/21_report.py), [22_tables.py](../22_tables.py), [23_training_tables.py](../23_training_tables.py).
