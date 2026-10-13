# L1N quality and full-model latency with matched OL1/Base references

Question: do the approved14M regular-L1 Ph/P2 checkpoints produce qualified
practical inference gains, and how do they compare with same-lambda OL1?

Method/coverage: four lambda={1,1.5,2,5} groups, kappa0. Each contains new L1N
Ph/P2, retained same-lambda OL1 Ph/P2 and retained Base. Three fresh full
processes/group plus one excluded smoke/group execute sequentially on one
physical RTX5090, UUID417e8e35-7f5f-8af7-6e46-681f7a7cb871. Frozen K050 is
unchanged. BF16 B1/T2048 full causal forward, no KV cache, full50304 logits,
resident inputs. Primary synchronized-host latency includes recurring gates,
detection, packing and logits; one-time staging/setup/capture are excluded.
All500 documents/338 blocks/691886 prediction tokens qualify against each
checkpoint's native eager, with1444 tail tokens excluded. Original bounds
(atol.25,rtol.02,relativeL2<=.02,lossdifference<=.001) remain unchanged.

Results: all twelve full processes qualify; each tested graph implementation
passes60 checkpoint/process checks and20280 blocks. Native/no-skip graph
errors are zero. K050 maximum absolute error.25 and relative L2.00012343 pass
the declared bounds; candidate equality is not claimed bitwise. Each paired
comparison covers1344 observations over64 fixed inputs/seven randomized
paired passes/three fresh processes. Full diagnostics cover all338 blocks.

[Final table/report](../results/REPORT.md) includes all20 timing-group/checkpoint
rows. Eight new L1N checkpoints select qualified K050, with median host latency
.615973-.650153ms. Fastest qualified same-session Base modes are native graph
or K050, .714853-.717358ms; native eager is separately retained as the PyTorch
application baseline. Paired strongest-Base/model time ratios range1.10223-1.16273
(about9.3-14.0% lower latency). This claim is limited to the declared workload
and the qualified implementations tested in this same session.

Ph lambda1.5 has the lowest observed canonical FP16 loss5.115077 and median
host latency.635748ms, compared with Base loss5.208583 and.714853ms in that
group. Ph lambda1/1.5/2 improve both measured quality and latency over Base.
Ph lambda5 is faster but its loss5.211214 is slightly above Base. All P2 losses
are above Base while latency is lower: a quality/latency trade-off, not a
quality improvement. Relative to same-lambda OL1, L1N Ph loss is lower at
1/1.5/2 and higher at5; P2 is worse at1 and lower at1.5/2/5. Small latency
differences between training methods should not be treated as robust rankings
from three processes or as effects of orthogonalization alone.

[Checkpoint metrics](../results/checkpoint-metrics.csv),
[per-layer exact/near-zero/RMS/L2/MMA/SIMT](../results/per-layer-metrics.csv),
[benchmark weight norms](../results/weight-statistics.csv),
[qualification summary](../results/qualification-summary.json) and
[full audited evidence](../inference/results/latency-evidence.json) preserve
measurements and provenance. Canonical FP16 training statistics remain in
[separate tables](../results/TRAINING-COMPLETE.md); benchmark activation
statistics are BF16. Integer counters are pooled before division. MMA/SIMT
counters describe K050, independently of practical best-mode selection; bypass
is arithmetic accounting, not a speedup. Peak reserved7.34765625GiB is the
process peak across all five checkpoints, not checkpoint-specific memory.

Caveats: one training seed; no retraining uncertainty; equal lambda does not
equate L1N and OL1 effective pressure/preconditioning/clipping. Ph versus P2
changes pressure sites and normalization together. Training recovery preserves
the unchanged schedule and full state but is not bitwise across A100 hosts.
A different RTX5090 host/driver/compiler from prior runs prevents attributing
cross-session changes to hardware alone. No autoregressive/decode speed claim.

Closeout:146 benchmark archive members and three control files are locally
SHA/byte verified, in addition to652 training/control members. All119 model
and29 optimizer/scaler/RNG snapshots retained. All three owned Pods deleted;
foreign stopped Pods/network volumes untouched. Duration/rate estimateUSD25.78
including conservative storage allowance is withinUSD30. Posted billing is
still incomplete; final posted spend remains unknown.

Sources: [21_report.py](../inference/21_report.py), [22_tables.py](../22_tables.py),
[table provenance](../results/table-provenance.json),
[verified retrieval](../prelaunch/retrieved-latency-001.json),
[teardown](../prelaunch/teardown-latency-001.json) and
[cost estimate](../prelaunch/cost-closeout-001.json). No manuscript change or
new promoted finding.
