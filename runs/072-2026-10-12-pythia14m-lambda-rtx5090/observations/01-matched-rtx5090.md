# Retained lambda models: frozen K050 on RTX5090

## Question

Does the earlier K050 qualification failure persist when the retained14M
T2/Ph-P2 lambda family is measured on the RTX5090 model used by Run070?
Retest lambda1 controls and Base alongside each new lambda pair.

## Method and coverage

Unchanged checkpoints/kernel implementation, kappa0, lambda1/1.5/2/5, b1;
no training/retuning/tolerance change. One physical RTX5090
`d88ce4fd-739b-2c64-25cc-7157aabc257b`, driver580.126.16,
nvcc12.8.93, Python3.12.3/Torch2.11.0+cu128/Transformers5.12.1/NumPy2.5.0.
Three timing groups, each with new Ph/P2, Ph/P2 lambda1 and Base; three fresh
processes/group. Three preliminary smokes are excluded.

Every full process covers500 documents/338 complete2048-token blocks,
692224 input tokens/691886 predictions, with1444 tail tokens excluded.
BF16 B1/T2048 uncached causal full forward, full50304 logits, resident inputs;
FP32 accumulation and unchanged TF32/reduction flags. Same-input randomized
paired host/CUDA timing64 inputs x7 passes x3 processes =1344 observations.
Setup/capture/staging excluded; recurring gates/detection/packing included.
Bounds: logit atol.25/rtol.02, relativeL2<=.02, pooled loss delta<=.001.
Fastest qualified native eager/graph or K050 is practical; no-skip is diagnostic.

First full process/group collects all338 blocks of native per-layer/site exact
and near-zero counts, RMS/L2, native weight norms, K050 MMA/SIMT counters.
Pool integer counts before dividing; counters include padding/SIMT substitution.
Peak memory is a five-checkpoint process measurement. Old training/OL1 traces,
checkpoint/cache/source identities remain retained. No new gradient interaction
or clipping sweep was reconstructed.

## Table legend

[Report](../results/REPORT.md) lists each timing group/checkpoint. Canonical
FP16 training-validation loss stays separate from BF16 benchmark loss.
Host milliseconds report medians of1344 observations; Base/model uses
paired geometric ratios against the same group's fastest qualified Base.
Ratios above1 mean lower latency on this workload. Repeated lambda1/Base
rows are matched controls, not additional trained models.

[Checkpoint metrics](../results/checkpoint-metrics.csv),
[per-layer metrics](../results/per-layer-metrics.csv), and
[weight statistics](../results/weight-statistics.csv) retain the complete
measurement tables. Fractions are0--1; near-zero counts include exact zeros.
MMA bypass is bypassed/(issued+bypassed), not measured latency saved.

## Result

All nine full processes pass. K050 has45/45 checkpoint/process checks passing
with zero failed blocks across15210 block comparisons; native-graph and
no-skip also pass45/45. K050 max absolute error.25, max relativeL2
0.0000196582. Native-graph/no-skip max errors are zero on this device.
See [qualification summary](../results/qualification-summary.json).

| Lambda | Ph FP16 loss | Ph K050 host ms | P2 FP16 loss | P2 K050 host ms |
|---:|---:|---:|---:|---:|
|1 (group1.5 control)|5.128602|0.589388|5.276822|0.597408|
|1.5|5.133361|0.583028|5.284990|0.582468|
|2|5.146347|0.579698|5.290441|0.572938|
|5|5.192614|0.560768|5.372015|0.555323|

Matched Base native-graph host latency is.640628/.641468/.641378ms in
groups1.5/2/5, with canonical FP16 loss5.208583. Higher-lambda models have
paired Base/model ratios1.098978--1.157848. All Ph points have lower
canonical loss and latency than Base here; P2 points have worse canonical
loss and lower latency. Relative to matched lambda1 K050, higher lambda
trades worse quality for lower latency. These are full-model comparisons
against the qualified native PyTorch graph Base, not arithmetic opportunity claims.

The fixed queue took936.52s; peak reserved7.34765625GiB. The113-file evidence
archive and all members passed SHA256 checks before local scientific audit.
Pod deletion/absence was verified, then its owned guard disarmed. Total
session upper duration23.8563min; estimatedGPU+storageUSD.47805. Immediate
filtered billing had no posted records; final charged cost remains pending.

## Caveats and interpretation

The retained Run071 result on RTX PRO6000 Blackwell failed the logit gate
for all45 K050 checkpoint/process checks, including identical lambda1/Base
controls. The current positive result supports device/environment dependence,
and does not support a claim that larger lambda alone caused the failure.
Run071 driver595.91.07 differs from current580.126.16; nvcc12.8.93/software
pins remain matched. GPU model, physical host and driver changed together.
Hardware alone and the first faulty operation remain unresolved. This is one
card, one training seed, one workload and the existing operational tolerance.

Canonical FP16 and BF16 quality are distinct evaluations; speed/quality tradeoff
claims above use the declared canonical FP16 loss. No cross-session timing is
used as a speedup denominator. No-skip is excluded from practical selection.
No manuscript edit or promotion to approved research findings.

## Sources and verification

[21_report.py](../inference/21_report.py) audits frozen input/source/checkpoint,
runtime/UUID, complete validation, pairing, memory and diagnostic identities.
[22_tables.py](../22_tables.py) exports measured tables and checks integer
pooling, complete per-layer counts and RMS identities; sources/output hashes
are in [table provenance](../results/table-provenance.json).
[Transfer inventory](../inference/transfer/inventory-001.json) retains raw
quality/timings/diagnostics/log identities. Logs/environment captures remain
locally retained outside Git. [Teardown](../prelaunch/teardown-latency-001.json)
and [cost estimate](../results/cost-estimate.json) record resource closeout.
Prior context: [Run071 observation](../../071-2026-10-11-pythia14m-t2-ph-p2-lambda/observations/01-lambda-sweep.md).
