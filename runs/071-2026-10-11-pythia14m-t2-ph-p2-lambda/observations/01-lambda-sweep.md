# Higher OL1 lambda at kappa=0, b=1

Question: does lambda1.5/2/5 improve the h/z sparsity, arithmetic bypass and
quality/latency trade-off over retained lambda1 checkpoints for T2/Ph or T2/P2?

Method: six fresh14M pretraining conditions match random initialization,
seed1234, canonical MiniPile order and712-update budget. Lambda varies within
each recipe; relative OL1 norm budget stays b=1. Ph pressures h; P2 pressures
h,z. Both gate h,z at scalar kappa0. Tensor averaging and eligible parameter
pools differ between recipes, so their contrast does not isolate z pressure.

Coverage: canonical FP16 validation covers all500 documents and338 complete
2048-token blocks, excluding the1444-token tail. All six conditions have zero
overflows/skipped updates and complete boundary/gradient diagnostics. Retained
artifacts include72 model checkpoints and18 optimizer/scaler/RNG states.
Nine fresh BF16 benchmark processes on one physical RTX PRO6000 Blackwell
measure B1/T2048 full logits with resident inputs:64 fixed inputs x7 paired
passes x3 processes per lambda. Every checkpoint/mode is compared with its
native eager anchor on all338 blocks. Three smokes are excluded. Every archive
and member SHA256 was verified locally before termination.

Legend/caption: the [result table](../results/REPORT.md) gives canonical FP16
loss, native graph synchronized-host latency and explicitly unqualified sparse
latency. The h/z zeros and MMA columns come from complete BF16 candidate-path
diagnostics; integer counts are pooled over six layers before division. MMA
bypass is bypassed/(issued+bypassed), including padding and SIMT substitution.
Setup, compilation/capture and equal input staging are excluded from latency;
recurring gates, detection, packing and full logits are included.

Result: FP16 Ph loss rises5.133361/5.146347/5.192614 and P2 rises
5.284990/5.290441/5.372015 as lambda rises. Each is worse than its retained
recipe-matched lambda1 control (Ph5.128602; P2 5.276822). Descriptive h zeros
rise94.94 to98.09% for Ph and90.95 to95.76% for P2; h MMA bypass rises5.92 to
24.32% and.69 to7.37%, respectively. P2 z MMA bypass rises41.22 to78.16%.
These candidate-path counts do not establish usable runtime gains.

Native eager/graph qualify in all nine processes. K050 and no-skip fail the
unchanged elementwise logit criterion for every checkpoint/process, including
the retimed lambda1 and Base controls. Their sparse timings cannot support a
qualified speedup. Qualified native recipe-matched ratios remain near unity;
the raw per-process ratios and all gate failures are retained in the
[latency evidence](../inference/results/latency-evidence.json).
Candidate failures affect48--336 of338 blocks per checkpoint/process.
Maximum relativeL2=.008740 and pooled loss delta=.000120337 satisfy their
aggregate bounds but do not override the failed elementwise logit bound.

Caveats: one seed, GPU and full-sequence workload. FP16 canonical quality and
BF16 benchmark quality differ and are reported separately. Skipping-disabled
failures show that the failure persists on the diagnostic path but do not
resolve its numerical cause. No kernels were retuned or tolerances relaxed.
These observations establish no practical sparse frontier improvement.
Lambda1 controls come from historical training sessions; the six new conditions
ran concurrently on separate A100s. Matching initialization/data/order/budget
does not isolate training-session nondeterminism. All latency controls were
retimed on the same physical benchmark GPU.

Source script: [23_report_latency_evidence.py](../23_report_latency_evidence.py),
using the unchanged benchmark leaf and retained source/checkpoint identities.
Evidence: [results.json](../results/results.json),
[training verification](../artifacts/verification.json), and
[benchmark inventory](../inference/transfer/inventory-001.json).
Infrastructure retries are recorded in the [README](../README.md).
