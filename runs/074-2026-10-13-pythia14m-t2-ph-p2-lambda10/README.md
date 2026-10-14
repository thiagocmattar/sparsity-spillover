# Run074: 14M T2/Ph and T2/P2 at lambda10 with OL1 and L1N

Status: complete. All four conditions completed712 updates without skips.
The complete training cohort, all48 model snapshots/12 resume states, and
agreed diagnostics are locally hash/scientific-verified. Both lambda timing
groups completed three full processes plus an excluded smoke on one RTX5090;
all30 checkpoint/process checks per implementation passed over338 blocks each.
The78 benchmark files and closed control logs are copied and hash-verified.
Both owned Pods were deleted/read-back absent; all stop tasks retired.

At lambda10/kappa0, canonical FP16 losses are Ph5.222345 OL1/5.392093 L1N,
P25.491660 OL1/5.493936 L1N. Qualified K050 full-model BF16 host latencies are
Ph.559857/.553365ms and P2.548658/.554084ms respectively, versus strongest
qualified same-session Base native graph.620029ms (Base FP16 loss5.208583).
All lambda10 models trade worse quality for lower latency than Base.
Retimed lambda5 references and per-layer/MMA/SIMT tables are in
[results/REPORT.md](results/REPORT.md); the observation states comparison limits.

Four-A100 stock vanished, so the approved two-A100 fallback was used atUSD3.58/hour.
Its local provider stop guard disappeared; the originalUSD25 cap was exceeded.
The owned training Pod was stopped at11:18:54 UTC, preserving its volume.
The user approvedUSD4 additional; CPU-only recovery and an independent scheduled
stop succeeded. Direct raw-stream retrieval avoided slow remote gzip writes.
The recovered training Pod was deleted at13:27 UTC; theUSD.69/hour RTX5090 Pod
was deleted at13:52:56 UTC. Posted training chargesUSD41.043182 remain incomplete;
RTX charges have not posted. Provisional full cost ceiling estimate isUSD41.90;
additional recovery/benchmark compute estimateUSD.8101 is withinUSD4.
The original guard failure and exact teardown evidence remain preserved.
See [complete results](results/REPORT.md), [measured status](results/STATUS.md) and
[incident/recovery preparation](prelaunch/recovery-002/README.md).
See [monitoring record](prelaunch/monitoring-001.md).

Question: does increasing lambda from5 to10 expose a useful sparsity/quality/latency
trade-off, and does OL1's relative budget limit its response? The comparison extends
the ordinary-L1/OL1 pressure definitions in manuscript/draft/08-appendix-interventions.tex.
More exact zeros or arithmetic bypass alone does not support a practical gain.
Worse loss without compensating qualified latency savings is a negative result.
One seed and a fixed training horizon limit robustness and generalization.

## Confirmed scientific design

Four fresh random-pretraining conditions: T2/Ph and T2/P2, each with
orthogonal_l1 and l1_naive, lambda10, scalar one-sided h/z gates at kappa0.
The h gate replaces GELU; z is concatenated PV immediately before W_o.
Equality survives with identity input gradient. Ph averages six post-gate h
tensor means; P2 averages twelve post-gate h/z tensor means. The existing
mean-within-tensor normalization is retained; coefficients are not channel sums.
Ph/P2 change both pressure sites and normalization. Equal lambda does not equate
effective OL1/L1N pressure, and the comparison does not isolate projection alone.

Model/data/order and optimizer match Runs071/073: random Pythia14M,
14,067,712 parameters, six layers, D128, FFN512, four heads, vocabulary50304;
pinned architecture/tokenizer7386d9a4ae45aef494a6e704910394def3037fc5,
MiniPile18ad1b0c701eaa0de03d3cecfdd769cbc70ffbd0, EOS per document.
Initialization/model seed1234; data-order seed1234.
Initial parameter identityece58512e94ee2f97d17278fe8af4c1abef9c5f7f9dbdd4087e36d7f67d7af57;
schedulef1755812b4f70806bd137ee900c9338f64c4c2074b6dd8b7661e6bde9b141faa.
712 successful updates, T2048, microbatch32/accumulation32, global batch1024,
1,493,172,224 input tokens. Dynamic FP16, FP32 parameters/moments, flash SDPA,
fused AdamW(.9,.95), epsilon1e-8, weight decay.1 excluding bias/norm,
LR.001 to.0001, warmup.01 with the same GPT-NeoX pre-step schedule.
No dropout or activation checkpointing. Any skipped update invalidates the
matched scientific condition; overflow handling skips the entire boundary atomically.

The small [optimizer dispatch](optimizer_boundary.py) reuses the unchanged executed
Run071 OL1 and Run073 L1N boundaries, both included in the new source identity.
L1N clips the accumulated task+lambdaL1 gradient to norm1 before AdamW, whose
moments consume that combined gradient. OL1 clips the task gradient to norm1,
uses task-only moments, preconditions the pressure with the task second moment,
projects only conflict, and applies a post-AdamW correction capped at budget b=1.
L1N has no OL1 correction/cap. The final event retains the applicable geometry;
training events retain it at every update, including the OL1 opposing component.

Validation at updates1/712 and final checkpoint diagnostics cover all500
documents/338 complete blocks,692224 inputs/691886 predictions;1444 tail tokens
excluded. Integer exact/near-zero counts are pooled before division.

## Retention and benchmark

Keep model states0/1/2/4/8/16/32/64/128/256/512/712 and full model/AdamW/scaler/RNG
resume states256/512/712:48 model snapshots and12 resume states across four runs.
Retain exact/near-zero counts at0/.001/.01, per-layer RMS/L2, all native weight
norms, gate rejection/occupancy, logical-product counts/analytic ceiling,
training gradient conflict/clipping and OL1 geometry. No extra post-hoc clipping sweep.
[23_training_tables.py](23_training_tables.py) exports verified canonical FP16
loss/activation/gradient and stored-FP32 weight tables after completion.

One physical RTX5090 retimes two five-checkpoint groups: lambda5 retained OL1/L1N
Ph/P2 plus Base, then the four fresh lambda10 counterparts plus Base. Three
fresh full processes/group and one excluded smoke/group: six full processes.
K050's five implementation files are byte-identical to Run072; no retuning.
BF16 B1/T2048 uncached causal forward, all50304 logits, resident inputs.
Primary synchronized-host latency includes recurring gates/detection/packing
and logits; one-time setup/staging/capture excluded and separately retained.
Same64 inputs/seven paired passes/three processes give1344 observations per
method/Base comparison within a lambda group. Cross-lambda timing compares
separate process groups on the same physical GPU; it is not a within-process
paired lambda effect. All338 blocks qualify against each checkpoint's own native
eager with atol.25,rtol.02,relativeL2<=.02,lossdifference<=.001. Frozen TF32 and
reduced-BF16 reductions remain disabled. Native graph/K050 must qualify to enter
practical selection; Base's fastest qualified same-session mode is the comparator.
No-skip is a diagnostic. Complete BF16 activation/weight/MMA/SIMT diagnostics and
process peak memory are retained. Bypass is arithmetic accounting, not speedup.

[22_tables.py](22_tables.py) exports ten timing-group/checkpoint rows,60 layer
rows and760 native-weight rows, keeping canonical FP16 loss separate from BF16
benchmark loss. Full numerical failure is retained as evidence.

## Execution preparation

See [launch definition](LAUNCH.md), [verification](TESTS.md),
[design confirmation](prelaunch/design-001.json) and [catalog](prelaunch/catalog-001.json).
The preferred four-A100 shape runs all conditions in one parallel wave; a
two-A100 infrastructure fallback uses two waves with identical scientific inputs.
Fresh exact CUDA preflights are required before scientific updates begin.
Long processes detach and write to persistent /workspace. Monitoring uses
600-second PowerShell sleeps, shortened at projected completion or a declared warning.
Cloud Pods are deleted only after all agreed artifacts/checkpoints are locally
copied and hash-verified. Foreign Pods/volumes are outside this run's ownership.

The initial reference bundle001 was closed before Community stock discovery;
it is retained as superseded. Bundle002 contains the final cloud selection.
No manuscript change or finding promotion is included.
