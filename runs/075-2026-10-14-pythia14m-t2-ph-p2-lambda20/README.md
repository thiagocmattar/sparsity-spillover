# Run075: 14M T2/Ph and T2/P2 at lambda20 with OL1 and L1N

Status: design, diagnostic inventory and **USD22 launch explicitly approved**.
Training Pod `niztzucl7pbavv` was created at2026-10-14 23:25:02.008 UTC in US-MD-1,
with two A100s atUSD3.58/hour. Independent scheduled stop is armed through
2026-10-15 04:25:02.008 UTC, preserving the80GB volume. All four exactlambda20 CUDA
preflights passed; captures are locally hash-verified and the local source/ETC
validator agrees. All four methods/recipes completed712 updates without skips;
all248 condition files and18 terminal control files, including48 models/12 resume
states, are locally hash/scientific-verified. Training Pod was deleted/read-back
absent at02:14:41UTC and its scheduled task retired.
Canonical FP16 losses:Ph5.235405 OL1/5.639795 L1N, P25.569263 OL1/5.670575 L1N.
[Training tables](results/training-checkpoints-complete.csv) retain diagnostics.
RTX5090 Pod `eofv3lbqxvbiqj` in EUR-NO-1 atUSD1.19/hour is setting up frozen
benchmarking; its90-minute scheduled stop is armed until03:45:48.029UTC.
The [partial Ph snapshot](results/training-ph-snapshot-001.json) is historical;
BF16 latency/MMA results remain pending. See [launch definition](LAUNCH.md),
[verification](TESTS.md), [design confirmation](prelaunch/design-001.json),
[launch approval](prelaunch/approval-001.json) and [training lease](prelaunch/lease-training-a-001.json).

Question: does raising lambda10 to20 provide a useful quality/latency trade-off,
or further degrade quality, for each pressure method and recipe? This extends
the activation-pressure/OL1 comparison in
`manuscript/draft/08-appendix-interventions.tex` using the same operational
definitions as Run074. More zeros or arithmetic bypass alone establishes no
practical improvement. Lower qualified latency with acceptable measured quality
supports a trade-off; worse quality and latency than a matched reference refutes
a practical gain. One seed and a fixed horizon limit generalization.

## Confirmed scientific design

Four fresh conditions: T2/Ph OL1, T2/Ph L1N, T2/P2 OL1 and T2/P2 L1N, all
lambda20 and kappa0. The only scientific config change from
[Run074](../074-2026-10-13-pythia14m-t2-ph-p2-lambda10/README.md) is the pressure
weight10 to20; [source audit](prelaunch/source-audit-001.json) checks the matched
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

Validation at updates1/712 and final diagnostics use all500 documents/338 complete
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

One physical RTX5090 retimes two groups: the four retained lambda10 OL1/L1N
Ph/P2 checkpoints plus Base, then the four fresh lambda20 counterparts plus
Base. Three fresh full processes/group and one excluded smoke/group: six full
processes. Five benchmark implementation files remain byte-identical to Run072.

BF16 B1/T2048 uncached causal forward, all50304 logits, resident inputs. Primary
synchronized-host latency includes gates/detection/packing and logits; one-time
setup/staging/capture is excluded. Same64 inputs/seven passes/three processes
give1344 paired observations per method/Base comparison within a group.
Cross-lambda timing compares separate process groups on the same GPU; it is
not a within-process paired lambda effect.

Every checkpoint qualifies over all338 blocks against its own native eager:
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
detach and persist under /workspace. Exact lambda20 CUDA preflights must pass
before scientific updates. Normal monitoring uses600-second PowerShell sleeps,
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
