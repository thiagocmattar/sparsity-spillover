# Run075: 14M T2/Ph and T2/P2 at lambda=20 with OL1 and L1N

Status: **complete**. All four 14M lambda=20/kappa0 conditions completed 712 updates
without skips. All 48 model snapshots/12 complete resume states and agreed
diagnostics are locally hash/scientific-verified. Six fresh full RTX5090 processes
plus two excluded smokes completed; all 30 checkpoint/process checks per
implementation passed over 338 blocks each. Both owned Pods are deleted/read-back
absent and all scheduled guards retired; foreign resources unchanged.

Canonical FP16 losses are 5.235405/5.639795 for Ph OL1/L1N and
5.569263/5.670575 for P2 OL1/L1N. Qualified K050 BF16 full-model host latencies
are Ph 0.577506/0.564896ms and P2 0.562917/0.556136ms respectively, versus the
strongest qualified same-session Base native graph at 0.683408ms/loss 5.208583.
Every lambda=20 condition has higher loss and
lower observed latency than its retimed lambda=10 match: a trade-off, not a combined
quality/latency improvement. [Observation](observations/001-lambda20-results.md)
states method, coverage and comparison limits.

[Complete report](results/REPORT.md), [checkpoint metrics](results/checkpoint-metrics.csv),
[per-layer sparsity/MMA/SIMT](results/per-layer-metrics.csv),
[benchmark weights](results/weight-statistics.csv) and
[canonical training tables](results/training-checkpoints-complete.csv) retain
separate FP16 quality/diagnostics and BF16 inference/qualification. The earlier
[partial Ph snapshot](results/training-ph-snapshot-001.json) remains historical.

[Duration/rate cost closeout](prelaunch/cost-closeout-001.json): provisional
compute USD 10.7793, or USD 11.2793 including the approved conservative storage
allowance, within the USD22 cap. Latest posted USD 8.456191 excludes the RTX5090 and
remains incomplete. Training Pod `niztzucl7pbavv` was deleted at 02:14:41UTC;
RTX5090 `eofv3lbqxvbiqj` at 02:48:55UTC on 15 October. See
[launch definition](LAUNCH.md), [verification](TESTS.md),
[approval](prelaunch/approval-001.json), [monitoring](prelaunch/monitoring-001.md)
and [final teardown](prelaunch/teardown-latency-001.json).

Question: does raising lambda=10 to 20 provide a useful quality/latency trade-off,
or further degrade quality, for each pressure method and recipe? This extends
the activation-pressure/OL1 comparison in
`manuscript/draft/08-appendix-interventions.tex` using the same operational
definitions as Run074. More zeros or arithmetic bypass alone establishes no
practical improvement. Lower qualified latency with acceptable measured quality
supports a trade-off; worse quality and latency than a matched reference refutes
a practical gain. One seed and a fixed horizon limit generalization.

## Confirmed scientific design

Four fresh conditions: T2/Ph OL1, T2/Ph L1N, T2/P2 OL1 and T2/P2 L1N, all
lambda=20 and kappa0. The only scientific config change from
[Run074](../074-2026-10-13-pythia14m-t2-ph-p2-lambda10/README.md) is the pressure
weight 10 to 20; [source audit](prelaunch/source-audit-001.json) checks the matched
inputs. These are fresh random-pretraining runs from identical retained
step-zero parameters, with initialization/data-order seeds1234.

- Pythia14M, 14,067,712 parameters, six layers, D128, FFN512, four heads,
  vocabulary50304; pinned architecture/tokenizer revision
  `7386d9a4ae45aef494a6e704910394def3037fc5`.
- MiniPile revision `18ad1b0c701eaa0de03d3cecfdd769cbc70ffbd0`, EOS per document;
  canonical token cache hashes and data schedule must match Run074.
- Initial parameter hash
  `ece58512e94ee2f97d17278fe8af4c1abef9c5f7f9dbdd4087e36d7f67d7af57`;
  schedule hash `f1755812b4f70806bd137ee900c9338f64c4c2074b6dd8b7661e6bde9b141faa`.
- 712 successful updates, T2048, microbatch32/accumulation32, global batch1024;
  1,493,172,224 input tokens per condition. Dynamic FP16, FP32 parameters/moments,
  flash SDPA, no dropout or activation checkpointing.
- Fused AdamW(.9,.95), epsilon1e-8, weight decay.1 excluding bias/norm;
  LR.001 to.0001, warmup.01, unchanged GPT-NeoX pre-step schedule.
- Scalar one-sided h/z gates at kappa0. h replaces GELU; z is concatenated PV
  immediately before W_o. Equality survives with identity input gradient.
- Ph averages six post-gate h tensor means; P2 averages twelve post-gate h/z
  tensor means. Mean-within-tensor normalization remains unchanged.
- L1N clips task+lambdaL1 to norm1 before AdamW; both moments consume that
  combined gradient. OL1 clips task gradients to norm1 and uses task-only moments,
  preconditions pressure with the task second moment, removes only conflict and
  applies the post-AdamW correction capped at relative budget **b=1**.

Equal lambda does not equate effective pressure across OL1/L1N. This compares
whole training methods and does not isolate projection alone. Both executed
optimizer boundary implementations are reused unchanged from Runs071/073.

Validation at updates1/712 and final diagnostics use all 500 documents/338 complete
blocks:692224 input tokens/691886 predictions;1444 tail tokens excluded. Integer
counts are pooled before division. A skipped update invalidates the match.

## Retention and diagnostics

Retain model states0/1/2/4/8/16/32/64/128/256/512/712 and complete model/AdamW/
scaler/RNG states256/512/712:48 model snapshots and12 resume states. Keep exact/
near-zero counts at0/.001/.01, per-layer RMS/L2, all native weight norms,
gate rejection/tile occupancy, logical products/analytic reach ceiling,
training-time task/pressure gradient conflict/clipping and OL1 geometry.
The confirmed scope has no additional post-hoc clipping sweep.

`23_training_tables.py` exports canonical FP16 diagnostics separately from
BF16 benchmark diagnostics. Final checkpoints and validation identities remain
available for subsequent approved diagnostics.

## Frozen K050 RTX5090 benchmark

One physical RTX5090 retimes two groups: the four retained lambda=10 OL1/L1N
Ph/P2 checkpoints plus Base, then the four fresh lambda=20 counterparts plus
Base. Three fresh full processes/group and one excluded smoke/group: six full
processes. Five benchmark implementation files remain byte-identical to Run072.

BF16 B1/T2048 uncached causal forward, all 50304 logits, resident inputs. Primary
synchronized-host latency includes gates/detection/packing and logits; one-time
setup/staging/capture is excluded. Same 64 inputs/seven passes/three processes
give 1344 paired observations per method/Base comparison within a group.
Cross-lambda timing compares separate process groups on the same GPU; it is
not a within-process paired lambda effect.

Every checkpoint qualifies over all 338 blocks against its own native eager:
atol.25,rtol.02,relativeL2<=.02,lossdifference<=.001. TF32 and reduced-BF16
reductions stay disabled. Base's fastest qualified same-session mode is the
practical comparator; native eager is the application baseline. No-skip is a
diagnostic. Failed candidate timings remain evidence and cannot establish a
speedup. Keep BF16 per-layer activation/weight/MMA/SIMT, peak process memory and
complete qualification captures. MMA bypass is arithmetic accounting.

`22_tables.py` exports10 checkpoint,60 layer and760 native-weight rows;
`inference/21_report.py` retains complete qualification and paired timings.

## Execution and closeout

The proposal uses two Secure A100-SXM4-80GB GPUs in two independent waves, then
one available Secure/Community RTX5090 within the quoted envelope. Processes
detach and persist under /workspace. Exact lambda=20 CUDA preflights must pass
before scientific updates. Normal monitoring uses 600-second PowerShell sleeps,
shortened at completion or a declared warning.

The provider deadline uses independent Windows Task Scheduler, with exact owned
Pod identity and stop-state read-back. The credential-free remote guard stops
workloads only. [Local probe](prelaunch/guard-probe-001.json) demonstrates the
scheduled production stop script against a mock CLI, not an actual cloud stop.
The scheduled provider guard requires the workstation logged on/available.

Retrieve completed conditions using `24_retrieve_raw.py`: closed trainer
inventories verify every member without writing a temporary remote archive.
Retrieve/hash-verify all agreed checkpoints, diagnostics and control logs before
Pod deletion. Training closes independently of benchmark stock. An incomplete
run at the envelope boundary needs a separately approved recovery extension;
storage stays retained. Foreign Pods/volumes remain outside run ownership.
No manuscript edit or finding promotion is included.
