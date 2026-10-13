# Run073: 14M T2/Ph–P2 regular-L1 lambda sweep

Status: design, diagnostics and **USD30 launch explicitly approved**.
Training Pod `u2rf7ly40mkbt5` was created at 2026-10-13 13:22:12 UTC,
with two A100s at USD3.58/hour. All eight exact CUDA preflights passed.
Lambda1/1.5/2 Ph/P2 completed; all 372 files from those six conditions were
copied and hash-verified locally. At 19:06:07 UTC the training Pod stopped,
interrupting the final lambda5 pair. Last observed progress was Ph708/P2691;
post-migration inspection found the complete Ph step712 state and P2 step512
state. The user explicitly approved a recovery extension within USD30 through
21:11:48.050 UTC for replacement `pyf3hlqp2x59wa` (same two A100s at USD3.58/hour).
Migration completed; the prior 20:27 guard was replaced only after the new
provider guard was armed. Both training Pods were deleted at about20:48 UTC, after all agreed evidence
was copied/hash-verified and the complete selected cohort/origins passed verification.

Ph lambda5 completed its diagnostic-only continuation in separate attempt
`104-20261013-201252-e2fe5ece`. Its archive and all120 members, including the
original interrupted attempt and every checkpoint, are SHA/byte verified locally.
P2 lambda5 restored the complete model/AdamW/scaler/RNG step512 state in
separate attempt108-20261013-202248-cc4611b3 and completed updates513..712.
Its archive and all115 members are locally SHA/byte verified. Its original discarded suffix
is retained as infrastructure evidence. The scientific trainer and inputs are
unchanged. [Recovery helper](24_recover_training.py) records restoration and
source identities. See the [approved recovery extension](prelaunch/RECOVERY-LAUNCH-002.md)
and [lease003](prelaunch/lease-training-migration-003.json).

Frozen K050 benchmarking completed on RTX5090 Pod `tq17sqgmmc6vc1` in EUR-NO-1
at USD1.19/hour. All twelve fresh full processes and all60 checkpoint/process
checks per implementation passed unchanged qualification bounds on one physical
GPU. The benchmark archive/all146 members and three additional control logs
were copied and hash-verified locally; the full evidence/table audits passed.
The RTX5090 Pod was then deleted and its absence confirmed. All three owned
Pods are gone; pre-existing stopped Pods and network volumes remain unchanged.

[Final matched report](results/REPORT.md), [checkpoint metrics](results/checkpoint-metrics.csv),
[per-layer sparsity/MMA/SIMT](results/per-layer-metrics.csv) and
[benchmark weight norms](results/weight-statistics.csv) include same-lambda
OL1/Base references, canonical FP16 and benchmark BF16 quality, qualified
native/K050 timings, paired comparisons and complete diagnostic provenance.
[Canonical training tables](results/TRAINING-COMPLETE.md) separately retain FP16
activation and stored FP32 weight statistics for all eight new checkpoints.
All119 model snapshots and29 optimizer/scaler/RNG states remain local.
The [earlier partial snapshot](results/TRAINING-SNAPSHOT-001.md) is historical.

Ph lambda1.5 has the lowest observed new-model loss5.115077 and0.635748ms
median full-model host latency versus0.714853ms for its fastest qualified
same-session Base. Ph lambda1/1.5/2 improve quality and latency over Base in
this one-seed B1/T2048 full-logit test. Lambda5 worsens quality; all P2 losses
are above Base despite lower latency. See [benchmark observation](observations/02-matched-rtx5090.md)
for precision, baseline and interpretation limits.

[Duration/rate cost estimate](prelaunch/cost-closeout-001.json): USD25.78 including
a conservative storage allowance, within the approved USD30 cap. Posted billing
is incomplete and excludes the RTX5090 so far; the final posted total is unknown.
[Final teardown](prelaunch/teardown-latency-001.json) records resource read-back.
See [launch definition](LAUNCH.md), [approval](prelaunch/approval-001.json) and
[verification](TESTS.md).
The user requested longer monitoring sleeps after launch: normal status checks
now use 600-second PowerShell sleeps, shortened near projected completion or
for declared warnings. [Monitoring record](prelaunch/monitoring-001.md) documents
the shared-filesystem startup delay and successful proxy-SSH fallback.

## Approved question

At kappa0, how do regular activation L1 (L1N) weights 1, 1.5, 2 and 5 change
quality, h/z sparsity and actual full-model latency for T2/Ph and T2/P2?
Compare each new checkpoint with retained same-lambda OL1 Ph/P2 and Base,
retimed on one physical RTX5090 with frozen K050.

Lower task validation loss and lower qualified full-model latency support a
practical improvement. A point dominated in both by a matched reference, or
unqualified K050, refutes that practical gain. Arithmetic bypass by itself does
not establish a speedup. This is an eight-condition, single-seed comparison of
whole training methods; it does not isolate projection alone.

## Scientific definition

[config.yaml](config.yaml) contains the executable protocol.

- Randomly initialized Pythia14M: 14,067,712 parameters, six layers, hidden128,
  FFN512, four attention heads, vocabulary50,304; architecture/tokenizer revision
  `7386d9a4ae45aef494a6e704910394def3037fc5`.
- T2/HZ: scalar one-sided gates at h and z with kappa0. h replaces GELU;
  z is concatenated PV immediately before the attention output projection.
  Nonnegative values survive with identity derivative.
- Ph pressure is the equal mean of the six post-gate h tensor means;
  P2 is the equal mean of the twelve post-gate h/z tensor means.
  Adding z therefore changes both sites and normalization.
- L1N objective is task loss + lambda times that activation L1.
  [optimizer_boundary.py](optimizer_boundary.py) accumulates unweighted task and
  pressure components, combines them with lambda, clips the joint gradient to
  norm1, and supplies it to AdamW. This also updates AdamW's moments from the
  combined gradient. There is no OL1 orthogonalization, adaptive correction or
  trust budget. Component interaction is measured before joint clipping.
- All eight conditions start from identical random step0 bytes:
  parameter SHA-256
  `ece58512e94ee2f97d17278fe8af4c1abef9c5f7f9dbdd4087e36d7f67d7af57`.
  Seeds: model1234, data-order1234. Released Pythia weights are not used.
- 712 updates, T2048, microbatch32, accumulation32, global batch1024:
  1,493,172,224 input tokens. The final short data remainder is covered by the
  retained wrapping schedule, whose SHA-256 is
  `f1755812b4f70806bd137ee900c9338f64c4c2074b6dd8b7661e6bde9b141faa`.
- Dynamic FP16, FP32 parameters/moments, flash SDPA, fused AdamW,
  betas(.9,.95), epsilon1e-8, weight decay.1 excluding bias/norm,
  peak learning rate.001, minimum.0001, warmup fraction.01.
  Retained GPT-NeoX-v1 pre-step schedule semantics, no dropout or activation
  checkpointing. Atomic FP16 overflow is implemented, but any skipped update
  invalidates the matched 712-update condition.
- Pinned MiniPile revision
  `18ad1b0c701eaa0de03d3cecfdd769cbc70ffbd0`, EOS appended.
  All 500 validation documents: 338 complete 2048-token blocks,
  692,224 input tokens and 691,886 prediction tokens; 1,444 tail tokens excluded.
  Validate at updates1 and712; reload each final checkpoint for full diagnostics.

This executes the operational `l1_naive` definition in
[research/METHODS.md](../../research/METHODS.md). It addresses the manuscript's
ordinary-L1 versus OL1 distinction in
[appendix08](../../manuscript/draft/08-appendix-interventions.tex).
Equal numerical lambda does not imply equal effective pressure: OL1 has its
own projection, preconditioning and cap. No manuscript text or new claim is
being changed.

## Retained measurements

The user confirmed the prior diagnostics and all checkpoints, with no new
post-hoc clipping sweep.

Training events retain task/unweighted/weighted L1 losses, component norms,
dot product, cosine and conflict, joint clipping, scaler/skipped-update
health, throughput, time and peak memory. OL1 budget/opposing-correction
geometry is inapplicable to L1N.

Final full-validation diagnostics retain pooled integer exact/near-zero counts
at 0/.001/.01 and RMS/L2 at a, m, h, q_post, k_post, v, z and attention output;
pre-gate/rejection energy; h/z row/tile occupancy; layernorm affine and all
weight/bias norms; actual logical-product counters and the HZ all-zero analytic
reach ceiling with its declared unit. Logical bypass and measured latency remain
separate estimands.

For each condition, retain model checkpoints at
0,1,2,4,8,16,32,64,128,256,512,712 and optimizer/scaler recovery states at
256,512,712: 96 model snapshots and 24 recovery states across the cohort.
All final weights and cache identities remain locally available for later work.

## RTX5090 benchmark

Each lambda group contains five checkpoints:
new L1N Ph, new L1N P2, retained same-lambda OL1 Ph, retained same-lambda OL1 P2,
and Base. Lambda1 OL1 comes from Runs041/070, larger lambdas from Run071;
Base is the Run004 control. Four groups, three fresh full processes each, plus
one excluded smoke per group. All execute sequentially on **one physical
RTX5090**, checked by GPU UUID.

Frozen K050 and no-skip replay/source are byte-identical to Run072's five
implementation files. Reference weights, frozen source, validation bytes and
runtime package/wheel manifests are hash-verified. No kernel retuning or
qualification tolerance change.

BF16 B1/T2048, uncached full causal forward, full50,304 logits, resident inputs.
Native eager, native CUDA graph, K050 graph and HZ no-skip graph are retained.
Primary latency is synchronized-host full-model latency, including recurring
gating/detection/packing and logits. One-time setup, input staging, static weight
preparation and graph capture are excluded and recorded separately.
CUDA-event latency remains a secondary measurement.

Each full process uses the same 64 validation inputs, seven randomized paired
passes: 1,344 observations per comparison over three processes. Qualification
uses all338 blocks against each checkpoint's own native eager logits/loss:
absolute tolerance.25, relative tolerance.02, relative L2<=.02 and validation
loss difference<=.001. TF32/reduced BF16 reductions remain disabled in the frozen
leaf. The first full process in every group collects complete BF16 activation,
weight, MMA/SIMT and memory diagnostics.

A complete custom-kernel qualification failure is retained as a negative result;
a native failure or incomplete evidence is a pipeline error. Practical
comparisons use qualified native/K050 modes and the fastest qualified same-session
Base. HZ no-skip is a diagnostic control. Canonical FP16 training validation and
benchmark BF16 validation remain explicitly identified.

[21_report.py](inference/21_report.py) consolidates qualified paired comparisons;
[22_tables.py](22_tables.py) exports loss, per-layer sparsity/MMA, qualification
and provenance tables after verified retrieval. Complete canonical training tables are available from
[28_training_tables.py](28_training_tables.py); matched latency/MMA tables are complete.

## Files and execution

- `00_setup_remote.sh`, `06_build_cache_from_hf.py`, `07_prepare.py`:
  pinned environment, byte-identical cache rebuild and committed source bundle.
- `05_remote_preflight.py`, `01_validate_preflights.py`, `08_pipeline.sh`:
  exact CUDA workload checks, deadline/fit barrier, four two-GPU waves.
- `02_train.py`, `training.py`, `diagnostics.py`, `03_verify.py`:
  approved training, full final diagnostics and artifact verification.
- `04_monitor.py`, `10_remote.py`, `12_deadline_guard.py`,
  `13_local_stop_guard.ps1`, `15_transfer.py`: detached execution,
  read-only monitoring, scoped deadline stops and verified artifact transfer.
- `inference/01_prepare.py`, `03_execute.py`, `04_setup.sh`,
  `06_seal.py`, `17_latency_transport.py`, `18_retrieve_latency.py`:
  immutable references/jobs, fixed benchmark queue and verified retrieval.

[LAUNCH.md](LAUNCH.md) defines proposed resources, live rates, maximum cost,
ETC limits, transfer inventory and cleanup. Historical runs remain unchanged.
