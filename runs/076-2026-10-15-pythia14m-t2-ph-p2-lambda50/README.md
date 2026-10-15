# Run076: 14M T2/Ph and T2/P2, OL1 and L1N, lambda50

Status: design and USD22 launch confirmed by the user on 15 October 2026;
implementation/local verification complete. Owned Pod`mv7uiiz7hm3g7v` used two
approved A100s in US-KS-2 atUSD3.58/hour; source and random replay verified,
all four production CUDA preflights passed and were copied/hash-verified locally.
Ph OL1/L1N finished712 updates without skips; both62-file inventories copied and
hash-verified locally, including all checkpoints/resume states. Individual
scientific/source/coverage/retention verifiers passed. Full FP16 validation losses:
PhOL1 5.2411453371, PhL1N 5.8629284808. P2 completed712 updates without skips:
OL1 loss5.6386935640, L1N loss5.8958858992. All248 condition files,48 models/
12 resume states and18 terminal controls locally SHA-verified; full scientific
cohort verifier passed. Training Pod deleted/read-back absent12:50:52UTC; guard
retired. RTX5090 Pod`js9xcqovb4gwwe` completed six full processes/two excluded
smokes, then was deleted/read-back absent13:32:51UTC; its task is retired. All81
benchmark files and3 terminal controls locally verified. Three lambda50 models
qualify K050; P2 L1N fails input324 in every replicate (maxabs.75). Its qualified
native-graph latency is reported. All lambda20 references qualify. No owned
billable resources remain. Provisional compute+storage allowanceUSD12.33 within
USD22; posted billing incomplete. [Report](results/REPORT.md),
[observation](observations/001-lambda50-results.md), [status](results/STATUS.md).
Read-only status labels were corrected to20/50 before first use; no scientific
training/benchmark input or frozen implementation changed.

Fresh lambda50 preflights: medians PhOL1 5.7491s, PhL1N 5.7365s,
P2OL1 5.9063s, P2L1N 5.8806s. Six complete FP16 boundaries per condition,
first excluded, full validation/diagnostics/checkpoint round-trip, no skips;
the local production-preflight validator passed against the unchanged deadline.
Captures and remote SHA256 receipt are under prelaunch/; no input changed.

## Question and comparison

Extend Run075's lambda20 cohort to lambda50: does higher pressure increase
sitewise sparsity and qualified full-model latency savings, and at what loss
cost? Four independent fresh random-pretraining conditions:

| Recipe | Method | lambda | h/z gate kappa | Pressure sites | OL1 budget |
| --- | --- | ---: | ---: | --- | ---: |
| T2/Ph | OL1 | 50 | 0 / 0 | h | 1 |
| T2/Ph | L1N | 50 | 0 / 0 | h | none |
| T2/P2 | OL1 | 50 | 0 / 0 | h,z | 1 |
| T2/P2 | L1N | 50 | 0 / 0 | h,z | none |

Only the training pressure weight changes from Run075. All start from the same
retained random step-zero parameters, not trained lambda20 weights. The
[config](config.yaml) records pinned revisions and every training field;
[source audit](prelaunch/source-audit-001.json) compares scientific inputs.

Pythia14M has 14,067,712 parameters, six layers, hidden128/FFN512, four heads,
vocabulary50304. Architecture/tokenizer revision
`7386d9a4ae45aef494a6e704910394def3037fc5`; MiniPile revision
`18ad1b0c701eaa0de03d3cecfdd769cbc70ffbd0`, EOS per document. Model and data-order
seeds1234, identical realized training order. Initial parameter SHA256
`ece58512e94ee2f97d17278fe8af4c1abef9c5f7f9dbdd4087e36d7f67d7af57`;
schedule SHA256
`f1755812b4f70806bd137ee900c9338f64c4c2074b6dd8b7661e6bde9b141faa`.

712 successful updates, T2048, microbatch32/accumulation32/global1024:
1,493,172,224 input tokens per condition. Dynamic FP16, FP32 parameters/moments,
flash SDPA, fused AdamW beta(.9,.95), epsilon1e-8, weight decay.1 excluding
biases/norms; LR.001 to.0001 with1% warmup and the matched GPT-NeoX pre-step
schedule; norm clipping1; no dropout/activation checkpointing. Python3.12,
Torch2.11.0+cu128, Transformers5.12.1. Any skipped scientific update invalidates
the matched comparison; do not silently change loss scaling or the design.

T2 gates both h and z with the scalar one-sided gate at kappa0. h replaces
GELU; z is concatenated post-PV context immediately before W_o. Equality survives
with identity input derivative. Pressure takes the mean absolute value within
each post-gate tensor, then the unweighted mean over six h tensors (Ph) or
twelve h/z tensors (P2). L1N jointly clips task+lambdaL1 before AdamW, including
both moments. OL1 reuses task-only clipped moments, task-second-moment
preconditioning, conflict-only projection and a post-AdamW correction capped
at relative norm budget1. The executed Run071/Run073 optimizer paths are reused.

The manuscript connection is Appendix intervention definitions, activation
pressure and OL1. Equal lambda does not equate effective pressure or isolate
orthogonalization alone. OL1 can saturate at fixed state; complete training
trajectories need not coincide. More zeros alone do not establish runtime gains.
A point worse in both quality and qualified latency is a negative practical
result. This single seed/horizon cannot establish robustness or a scaling law.
No manuscript edit or promoted finding is authorized here.

## Coverage and retained measurements

Validate at updates1/712 over all500 MiniPile validation documents: all338
complete2048-token blocks,692224 input/691886 predicted tokens; report1444 tail
tokens excluded. Pool integer counters before division.

Retain each model at0/1/2/4/8/16/32/64/128/256/512/712 and complete
model/AdamW/scaler/RNG resume states at256/512/712:48 model snapshots and12
resume states. Keep all final checkpoints, logs, cache/checkpoint/code identities.

The user confirmed the prior diagnostics: per-layer exact/near-zero counts at
0/.001/.01, RMS/L2, native parameter norms including bias/norm, gate rejection/
sign/energy/tile occupancy and LayerNorm affine statistics; task-pressure
norm/dot/cosine/conflict and clipping; OL1 direction/projection/raw/final budgets,
trust scale and effective weight; logical-product counts and analytic ceiling;
actual K050 MMA/SIMT counters, qualification captures, host/CUDA latency and
process memory. No extra post-hoc clipping sweep or qualitative predictions.

## Matched RTX5090 benchmark

One physical RTX5090 retimes retained Run075 lambda20 quartet/Base and new
lambda50 quartet/Base in two five-checkpoint groups. Three fresh full processes
plus one excluded smoke per group. Freeze all five Run072 K050 implementation
files byte-for-byte. No retuning or changed tolerances. BF16 B1/T2048 uncached
causal forward returns all50304 logits, inputs resident. Synchronized host time
includes recurring gates/detection/packing/logits; setup/staging/graph capture
are excluded.64 inputs x7 passes x3 processes gives1344 paired observations per
method/Base per group. Cross-lambda groups share GPU, but are separate processes.

Qualify all338 blocks against each checkpoint's own native eager implementation:
atol.25,rtol.02,relativeL2<=.02,loss difference<=.001. Disable TF32/reduced BF16
reductions. Compare to the fastest qualified same-session Base, also retaining
native eager application latency. No-skip is diagnostic. Arithmetic bypass is
not measured time saved; five-checkpoint process memory is not per-model memory.
Keep failed qualification evidence and exclude failed modes from practical gains.

## Execution and provenance

[Launch proposal](LAUNCH.md), [tests](TESTS.md), [latest catalog](prelaunch/catalog-002.json),
[historical calibration](prelaunch/calibration-history-001.json).
Training entrypoints00-15 reuse full-pass primitives;08 runs four fresh CUDA
preflights before two training waves.24 streams closed artifacts with hashes;
17 transfers benchmark bundles and verified jobs with tokens20/50 directly.
The historical27 wrapper and unused28 transport are not needed here.26/29 use
600-second read-only monitoring intervals.13/14 provide an independent scheduled
provider stop, tested locally by25.22/23 and inference21 export result tables.

Deployment uses source tag002 and benchmark reference tag`references-002`.
Earlier001 bundles are retained preparation records, superseded when the final
catalog changed the benchmark preference to available Community stock. Scientific
training inputs and frozen benchmark code are unchanged; both cloud tiers are
allowed at the declared rate ceiling. The lambda20 job bundle remains001.

Source, config and artifacts become append-only after execution. Infrastructure
retries require recorded attempts and must stay inside the approved billable
envelope. Do not modify scientific inputs after launch.
