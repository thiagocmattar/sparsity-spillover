# Complete 14M regular-L1 lambda sweep

Question: at kappa0, how do lambda={1,1.5,2,5} affect T2/Ph and T2/P2 quality
and h/z activation sparsity when OL1 orthogonalization is removed?

Method/coverage: pinned random initialization and data order;712 updates with
matched microbatch32/accumulation32, FP16 and joint task+lambdaL1 clipping before
AdamW. Ph pressures h;P2 pressures h and z with its declared12-tensor mean. All
500 validation documents/338 complete2048-token blocks are covered;1444 tail
tokens excluded. Exact fractions pool integer counts across all six layers.

Results: [complete loss/sparsity table](../results/TRAINING-COMPLETE.md). Lambda1.5
has the lowest observed validation loss in each recipe:5.115077 for Ph,5.283594
for P2. Lambda5 increases h exact zeros to98.10% for Ph and95.35% for P2, while
loss worsens to5.211214/5.333953. P2 z zeros reach97.98%;Ph z zeros fall to62.03%.
More h sparsity alone therefore does not establish better quality or runtime.

[Checkpoint/gradient table](../results/training-checkpoints-complete.csv),
[per-layer exact/near-zero/RMS/L2](../results/training-layers-complete.csv),
[stored-weight norms](../results/training-weights-complete.csv) and
[source/output identities](../results/training-tables-provenance.json) retain
the complete measured cohort. Source: [28_training_tables.py](../28_training_tables.py);
[26_verify_recovery.py](../26_verify_recovery.py) verifies selected attempts and
retained interrupted origins.

Caveats: one seed, no uncertainty over retraining. Ph and P2 change pressure
sites and normalization together; equal numerical lambda does not equate their
effective regularization or equate L1N with OL1. Canonical activation zeros
alone do not support a speedup claim. The matched BF16 RTX5090 latency/quality
and executed MMA/SIMT measurements subsequently completed; see the separate
[benchmark observation](02-matched-rtx5090.md) and [final tables](../results/REPORT.md).

Infrastructure: original training stopped unexpectedly. Ph712 required final
diagnostics;P2512 was restored with model/AdamW/scaler/RNG and replayed unchanged
updates513..712. Interrupted suffixes/checkpoints remain retained. The selected
P2 trajectory is not claimed bitwise: its183 overlapping replayed suffix steps
differ by at most0.00105405 in task loss. See [comparison](../results/recovery-suffix-comparison.json)
and [provenance](../results/recovery-suffix-provenance.json). This is not another
scientific replicate or a hardware causal experiment. Both training Pods were
deleted only after652 archive members and all selected/original evidence were
verified locally. No manuscript change or promoted finding.
