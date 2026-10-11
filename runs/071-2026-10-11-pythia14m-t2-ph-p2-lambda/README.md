# Run071: 14M T2/Ph and T2/P2 lambda sweep at kappa=0

Status: launch approved on 11 October 2026; training Pod created and setup in progress.
The user confirmed the design and separately approved [LAUNCH.md](LAUNCH.md)
with the combined USD30 ceiling. Execution receipts below record actual state.

## Question and scientific comparison

Does stronger OL1 pressure at kappa=0 improve h/z exact zeros, instrumented
MMA bypass and the quality--latency trade-off relative to retained lambda=1
checkpoints? Two sweep families, three fresh conditions each:

| Recipe | Pressure sites | Kappa | Lambda | Relative budget b |
| --- | --- | ---: | --- | ---: |
| T2/Ph | h | 0 | 1.5, 2, 5 | 1 |
| T2/P2 | h,z | 0 | 1.5, 2, 5 | 1 |

Vary only lambda within a family. Both families gate h,z in all six layers
with one-sided elementwise gates: retain x>=0, otherwise zero. The detached
comparison gives survivors identity input gradient. h replaces GELU; z is
concatenated PV immediately before Wo. No other activation gate or clipping
frontier is introduced. Ph averages six captured h tensor means equally;
P2 averages twelve h/z means equally. Their eligible global parameter pools
also differ, so their comparison does not isolate adding z pressure alone.

OL1 accumulates task and unweighted pressure gradients separately, clips the
task gradient to norm1, and lets fused AdamW consume only the task gradient.
Pressure uses the task second moment, one global conflict projection, and
raw_ratio=lambda*norm(d_safe)/(norm(d_task)+eps). Its relative norm cap is b=1,
with eps1e-12. The correction is applied after AdamW using each group's LR.
Increasing lambda does not increase the applied norm after the cap becomes
active at a fixed state. Log raw/final ratios, trust scale, cap activity and
effective lambda=lambda*trust_scale at every boundary.

This tests the manuscript OL1 budget geometry and targeted-pressure
quality--execution argument, including the cap in
`manuscript/draft/08-appendix-interventions.tex`. The operational scalar T2 and
`orthogonal_l1` definitions execute. No manuscript edit or finding promotion
is authorized. Better matched quality/qualified latency supports a useful
trade-off; higher sparsity with degraded quality and latency does not. Cap
saturation or a dominated frontier is an informative negative result.

## Matched pretraining protocol

Replay the canonical random step-zero Pythia14M bytes, never released or
trained initialization weights. Architecture/tokenizer revision:
7386d9a4ae45aef494a6e704910394def3037fc5. MiniPile revision:
18ad1b0c701eaa0de03d3cecfdd769cbc70ffbd0. Both seeds1234.
Six layers, D128, FFN512, four heads, vocabulary50304; 14,067,712 parameters.
Initial parameter SHA256:
ece58512e94ee2f97d17278fe8af4c1abef9c5f7f9dbdd4087e36d7f67d7af57.
Realized training schedule SHA256:
f1755812b4f70806bd137ee900c9338f64c4c2074b6dd8b7661e6bde9b141faa.

712 updates; MB32/GAS32/global1024/T2048; 1,493,172,224 input tokens, wrapping
714 complete training blocks. Dynamic FP16; FP32 parameters and Adam moments;
flash SDPA; no dropout or activation checkpointing. Fused AdamW betas(.9,.95),
eps1e-8, decay.1 excluding bias/norm; task-only clipping1. Peak LR.001,
minimum.0001, warmup fraction.01, GPT-NeoX v1 pre-step schedule semantics.
Require zero skipped scientific updates.

All1,000,000 training documents are represented by the pinned cache:
1,491,711,416 tokens, 5,966,845,664 bytes, SHA256
da82a2ea2e0080c7fd681c7a93b07d3d9ff3d5357a8640895a82d536a1eaf97c.
Validation: all500 documents,693668 tokens,2774672 bytes, SHA256
51cd758fda72f14383da30c358a895d0223c0d1d80b31455d2d842c3656d0451.
Every canonical validation/diagnostic uses338 complete blocks,692224 input
tokens; excluded tail1444. Validate at update1 and final. Pool integer counts
before dividing. Canonical validation is FP16; benchmark validation is BF16.

Retain exact/near-zero counts at0/.001/.01, activation moments/RMS/L2 at
a,m,h,q_post,k_post,v,z,attention_output; weight norms including bias/norm;
all six actual-operand logical product families, R_block/R_model and the HZ
analytic ceiling with integer counts/unit; h/z rejection energy, row/tile
occupancy and learned LayerNorm affines. Log gradient interaction, OL1
directions/projection/budget geometry, scaler/clipping health, memory and
end-to-end throughput. Gradient geometry cannot be reconstructed afterward.

Model checkpoints:0,1,2,4,8,16,32,64,128,256,512,712.
Optimizer/scaler/RNG recovery states:256,512,712. Keep all72 model snapshots,
18 recovery states, all final checkpoints and exact cache/source identities.

## Final-checkpoint latency and MMA counters

Seal one immutable input job for each lambda after locally scientific/hash
verified retrieval of its Ph/P2 pair. Each job measures both new checkpoints,
retained lambda=1 Ph (Run041), lambda=1 P2 (Run070), and Base (Run004).
Each reference's final model bytes are checked against its original transfer
inventory. Initial bytes, schedule and712-update budget match; historical
training sessions remain explicit.

One physical RTX PRO 6000 Blackwell Server Edition, sequential benchmark
queue, BF16 weights/activations with FP32 accumulation, TF32 and reduced BF16
reductions disabled. B1/T2048 uncached causal full forward, all50304 logits,
resident inputs. Native eager, native CUDA graph, frozen K050 and its h/z-only
no-skip diagnostic control. Primary timer is synchronized host full forward;
retain CUDA events too. Recurring gates/detection/packing/logits count;
compilation, graph capture, static weight preparation and equal input staging
are separately reported setup costs. No kernel search or retuning.

64 fixed validation inputs x7 randomized paired passes x3 fresh processes per
lambda:1344 pairs per comparison; nine full processes total. Three preliminary
four-input/eight-block smokes are excluded. Every full process qualifies every
implementation against that checkpoint's native eager anchor on all338
blocks/691886 predictions: logit atol.25/rtol.02, relativeL2<=.02, pooled loss
delta<=.001. Require peak reserved memory<=90% of physical VRAM. The first
process per lambda collects complete BF16 sitewise activation and instrumented
MMA/SIMT counters. MMA bypass is bypassed/(issued+bypassed), with the kernel's
padding and SIMT substitution disclosed; it is not a runtime gain.

Retime all controls on this GPU; old RTX5090 absolute times are not runtime
controls. Record paired comparisons with lambda1 and between recipes, and the fastest
qualified Base mode measured in each process. Judge practical gains alongside
quality, naming checkpoint/baseline/workload/measurement boundary. One seed,
one benchmark device and one full-sequence workload limit generalization.

## Implementation and local verification

Training/diagnostics retain the tested Run070 implementation and frozen Run004
recipe primitives. Run-local changes add the lambda dimension, allow exact Ph
captures, audit applied lambda/cap activity, and preserve atomic FP16 overflow
handling. See `test_run071.py`. `03_verify.py` audits condition config, code,
initialization/order, every update/capture/weight/cap, coverage, snapshots and
transfer hashes. Inference reuses byte-identical archived kernels and the
existing paired timing reducer, extending job keys to retain both lambda=1
references without collision. `21_report.py` consolidates verified artifacts.

- Sixteen focused tests passed, including actual six-layer downstream hook
  placement, per-tensor pressure averaging, two-microbatch accumulation, weighted
  pressure, uncapped scaling/cap saturation at all three lambdas, task-only
  moments, atomic overflow, coverage/order and gate/checkpoint round trips.
- Three latency tests passed: pairing, invalid timing rejection and complete
  lambda job/reference/site/budget identity checks.
- Full bootstrap suite:242 tests passed.
- `prelaunch/local-smoke.json`: all six real14M CPU FP32/T16/MB1/GAS1
  boundaries passed with exact canonical initialization and six/twelve captures.
- `inference/prelaunch/cpu-install.json`: three trained reference and six
  untrained development-model native CPU forwards passed, with BF16 K050 and
  h/z-only no-skip adapter installation checks.
- 1399 frozen input/source identities verified. All run-local Python files
  compile; all three shell scripts parse. The report's pooled-count reader was
  checked against existing Run070 diagnostics; this is a mechanics check only.

These are CPU/source/mechanics checks, not CUDA memory/ETC or numerical/latency
qualification. The exact CUDA production preflight on every worker and complete
benchmark GPU qualification remain pending launch approval.

## Execution and closeout

Proposed: one six-A100 training Pod and one single-GPU benchmark Pod, detached
processes and persistent `/workspace` logs/checkpoints. Build the canonical
pinned cache once on the training Pod and require exact hashes before preflight;
avoid a workstation upload of6GB. Prefetch only fifteen byte-identical pinned
CUDA wheels from official vendor mirrors; keep the differing Triton mirror
excluded. Send references/kernels/validation once, then only each new pair and
its sealed job. Correct repository-depth layout and pinned venv/Ninja PATH are
implemented before execution. All API credentials stay on the workstation.

Use the live catalog and billable envelope in [LAUNCH.md](LAUNCH.md). Inspect
every60s with bounded idle waits; report progress/loss/throughput/refreshed ETC.
Scope lease/SSH/provider stop guards to recorded created ids and names. Stop
at creation-time deadlines, preserving workspace; terminate only after local
hash/scientific verification. Final account audit preserves the three unrelated
EXITED Pods and two unrelated volumes. No push, manuscript edit or new network
volume is planned.

## Execution record: attempt001

- Training Pod `38t1uczrl6uyna`, six A100 SXM80GB, Secure US-MD-1, read-back
  rate USD10.74/hour, created UTC2026-10-11 14:20:28.673. Exact approved image,
  GPU count and workspace verified; creation-time deadline UTC16:20:28.673.
  [Lease receipt](prelaunch/lease-training-a-001.json) and
  [fresh catalog/approval read](prelaunch/launch-read-001.json).
- Deployment uses the unchanged training source bundle from commit28531a91.
  Both source and random step-zero model were SHA256 verified on the Pod.
  A hidden workstation provider-stop guard and credential-free Pod process
  guard are armed. The detached setup/cache/preflight/training pipeline started.
- Before benchmark deployment, corrected the inherited latency sealer's old
  fifteen-process count. It now requires the exact nine unique processes of
  this approved sweep. This transport correction changes no scientific input
  or training runtime identity. Four latency tests passed, including sealing
  all nine qualified results and verifying every archived byte/hash, while
  rejecting missing or duplicate processes.
- Benchmark reference bundle `references-002.tar` supersedes the undeployed
  `references-001.tar`:205,332,480 bytes, SHA256
  395ddb32ef2a77ae977b04b6bad5861303ecb729bfaf71c595f95d1e85993033.
  All1399 frozen reference/source identities were reverified before packaging.
  Benchmark Pod creation is deferred until training progresses, reducing idle
  billing while leaving setup time before checkpoint arrival.
