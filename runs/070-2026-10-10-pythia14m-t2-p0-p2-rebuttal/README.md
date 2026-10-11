# Run070: 14M T2/P0 and T2/P2 rebuttal sweep

Status: complete. All ten conditions completed 712 real optimizer updates; all
training artifacts passed local scientific and hash verification. All fifteen
RTX5090 latency processes qualified on all 338 blocks with exact logits and loss
relative to their own native anchors. All three owned Pods were deleted after
verified retrieval; no new volume remains. The PDF passed rendered visual QA.

See [results and interpretation](results/REPORT.md), [observation](observations/001-quality-sparsity-latency.md),
[PDF](figures/01-quality-sparsity-latency.pdf), [compute closeout](results/compute-closeout.json),
and [deployment/retry evidence](prelaunch/DEPLOYMENT-001.md). Estimated GPU cost:
USD31.75 including setup/idle/transfers; provider billing is still partial.
No manuscript revision or finding promotion was performed.

Authorization: design and diagnostic inventory confirmed by the user on 10 October
2026. The user approved launch with A100 on 10 October 2026 after reviewing the
implemented run and selecting the cheaper GPU alternative. Ten Secure A100 SXM
80GB workers replace the initial H100 proposal within the same USD100 envelope
and creation-time 2h training / 3h latency limits. The final definition and
qualification requirements are in [LAUNCH.md](LAUNCH.md).

## Question and matched design

Does h/z OL1 pressure improve the quality, logical opportunity and measured
inference latency of T2 over task-only P0? Train ten fresh conditions: P0 and
P2 at kappa 0, .01, .05, .1, .5. Vary only the threshold across a family and
the pressure recipe within a threshold. P0 has method none, no sites, weight0
and no OL1 correction. P2 averages the twelve post-gate h/z tensor means
equally and uses orthogonal_l1 with weight1, relative trust budget1, eps1e-12.

T2 is the operational HZ topology: one-sided elementwise gates at h,z in all
six layers; keep x>=kappa, otherwise zero, with a detached comparison and
identity gradient for survivors. h replaces GELU; z is concatenated PV before
Wo. There are no a/m or Q/K/V gates. Equality uses the activation's native dtype.
The manuscript's threshold/pressure placement and full-forward execution
comparisons are affected. This executes its scalar T2 definition. No manuscript
revision or finding promotion is authorized.

Replay the retained random step-zero Pythia14M bytes, never released or trained
weights. Architecture/tokenizer revision7386d9a4ae45aef494a6e704910394def3037fc5;
MiniPile revision18ad1b0c701eaa0de03d3cecfdd769cbc70ffbd0. Model/data seeds1234;
initial parameter SHA256ece58512e94ee2f97d17278fe8af4c1abef9c5f7f9dbdd4087e36d7f67d7af57;
realized schedule SHA256f1755812b4f70806bd137ee900c9338f64c4c2074b6dd8b7661e6bde9b141faa.
Six layers, D128, FFN512, four heads, vocabulary50304, 14,067,712 parameters.

712 updates, MB32/GAS32, global1024, T2048:1,493,172,224 input tokens,
wrapping714 blocks. Dynamic FP16, FP32 parameters/moments, flash SDPA,
zero dropout; fused AdamW(.9,.95), eps1e-8, weight decay.1 excluding bias/norm,
task clipping1; LR.001 to .0001, warmup fraction.01, existing GPT-NeoX
pre-step schedule mapping. Require zero skipped scientific updates.
Canonical validation remains FP16, matching the manuscript recipe rather
than the bootstrap's generic BF16 reference recipe.

All1,000,000 training documents are represented in the pinned cache. Verify
the canonical 5,966,845,664-byte training cache and 2,774,672-byte validation
cache before use. Full validation at step1 and final covers all500 documents:
338 complete blocks,692224 input tokens, excluded1444-token tail.
Final diagnostics cover the same complete validation. Pool integer counts first.

Lower loss supports a quality benefit; lower qualified latency supports a
runtime benefit in the declared workload. Higher sparsity with quality and
latency regressions does not establish success. One training seed cannot
establish a population effect, convergence or scaling law. Logical-product
opportunity is distinct from physically skipped work and measured latency.

## Retained measurements

The confirmed package includes exact/near-zero counts at0/.001/.01 and
moments/RMS/L2 for every requested site/layer, named weight norms including
bias/norm, all six actual-operand logical operation counts, R_block/R_model,
analytic HZ ceiling integer counts and unit, h/z gate rejection energy,
a/m/h/z row occupancy and empty8x16/16x16 tiles, and learned LayerNorm affines.
Every boundary logs task loss, clipping/scaler health, throughput and memory.
P2 also logs task/pressure gradient interaction and OL1 directions/projection/
trust geometry. P0 pressure metrics are absent/null, not fabricated zeros.
No post-hoc clipping frontier was requested.

Model checkpoints:0,1,2,4,8,16,32,64,128,256,512,712. Recovery states including
optimizer/scaler/RNG:256,512,712. Final checkpoints, all requested diagnostics,
raw events, source/environment/data identities and transfer inventories are
retained locally after cloud verification. Training-only gradient geometry
cannot be recovered later from a checkpoint.

## Final-checkpoint latency

As each P0/P2 threshold pair is retrieved and scientifically/hash verified,
seal one immutable inference job and send it to a single physical RTX5090.
Benchmark both alongside the retained matched Ph checkpoint at that threshold;
include retained matched Base at0. All references have the same initial bytes,
data-order hash and712-update budget. Historical training execution sessions
remain recorded; runtime comparisons occur in the same fresh process/GPU.

Frozen K050, round_p=False, shortcut=False; BF16 parameters/activations, FP32
accumulation, no TF32 or reduced-precision BF16 reductions; B1/T2048 uncached
causal full forward with all50304 logits. Time native eager, native CUDA graph,
K050, and its h/z-only no-skip control. The control disables only joint h/z
tile bypass and short-row substitution; attention/input-projection skipping,
gates, weights, fusion and output contract remain unchanged. Source kernels
are byte-identical dependencies. No kernel search or retuning is introduced.

Primary boundary is synchronized-host full-forward latency with resident
inputs; CUDA-event timings are also retained. Recurring gates, detection,
packing and logits are included. Compilation, graph capture, static weight
preparation and equal input staging are excluded and reported separately.
Each threshold gets64 fixed validation inputs ×7 randomized paired passes
×3 fresh processes:1344 pairs per comparison. A preliminary4-input/8-block
smoke is excluded from accepted timing. Queue execution is sequential to
avoid GPU contention, overlapping training/setup/retrieval where possible.

Every process qualifies all implementations against each checkpoint's native
eager anchor on all338 blocks:691886 predictions, logit atol.25/rtol.02,
relativeL2<=.02 and pooled loss delta<=.001. Require90% or lower peak reserved
VRAM and one physical GPU UUID. Retain raw samples, numerical failures,
BF16 losses, full-validation kernel counters and diagnostics. Canonical FP16
training losses keep their own identity. A failed qualification prevents an
accepted speed claim.

## Files and verification

The run-local trainer/diagnostics adapt Run058 and frozen Run004 primitives.
`optimizer_boundary.py` adds a checked task-only path; `run_config.py` resolves
all ten explicit conditions. `02_train.py` owns each independent worker;
`03_verify.py` verifies sealed scientific artifacts, checkpoints and hashes.
`08_pipeline.sh` launches the assigned8/2 workers after complete production
preflights. `10_remote.py`, `15_transfer.py` and scoped deadline guards handle
transport and retention. `inference/` freezes inputs/kernels and runs the
paired benchmark; `17_latency_transport.py` and `18_retrieve_latency.py`
transfer immutable jobs and sealed evidence. `21_report.py` generates local
tables/PDF/observation after the complete cohort, followed by visual QA.

Local verification:16 scientific tests plus2 paired-timing reduction tests;
242 bootstrap tests. All passed. Real14M CPU FP32 mechanics passed for all
ten conditions atT16/MB1/one accumulated microbatch. Six real retained
reference forwards plus ten random-development forwards passed, with both
BF16 K050 and h/z-only no-skip installations. Python, shell and PowerShell
syntax passed. These do not establish CUDA FP16 production memory/ETC or
RTX5090 numerical/latency qualification. Exact commands and limitations are
retained under `prelaunch/`.

Artifacts become append-only after execution. Infrastructure retries receive
new attempt records; changing a scientific input requires a new numbered run.
Do not stage active artifacts, datasets, weights, runtime caches or credentials.

## Added OL1 geometry comparison

[Analysis044](../../analyses/044-2026-10-11-t2-ph-p2-ol1-geometry/README.md) adds the requested manuscript-style T2/Ph versus T2/P2 geometry [PDF](../../analyses/044-2026-10-11-t2-ph-p2-ol1-geometry/figures/01-t2-ph-p2-ol1-geometry.pdf), [table](../../analyses/044-2026-10-11-t2-ph-p2-ol1-geometry/results/REPORT.md) and source-linked observation. It audits all 7,120 retained optimizer boundaries and preserves the exact zero P2 median at kappa .5. Seven focused tests and rendered visual QA passed. This is local cross-run analysis of Runs041/044/070; the training and timing evidence remains unchanged.
