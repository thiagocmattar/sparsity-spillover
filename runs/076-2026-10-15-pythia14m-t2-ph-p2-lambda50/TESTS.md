# Run076 local verification

- Full bootstrap suite:242 passed (`python -m pytest tests -q`, CPU).
- Run076 training suite:13 passed. All four exact six-layer h/z gate ports,
  post-gate pressure capture/normalization atlambda50, topology checkpoint
  round-trip, complete validation/data-order invariants and atomic overflow.
  Independent accumulated L1N scalar-objective oracle checks parameters and both
  Adam moments for three updates. Independent OL1 oracle checks task-only moments,
  conflict projection and budgeted correction atlambda50.
- Benchmark suite:12 passed. Qualification/coverage/native-anchor checks, complete
  retained negative evidence, unique finite timing pairing, method/sites/lambda/
  budget consistency and process completeness. Historical fixtures are unchanged.
- Real14M CPU FP32 smoke:four conditions passed atB1/T16/GAS1 using identical
  random parameters and method-specific gradient/correction behavior. Capture:
  [local-smoke.json](prelaunch/local-smoke.json).
- Nine native CPU full-logit forwards and BF16 K050/no-skip installations passed:
  five trained lambda20/Base references and four untrained development models,
  B1/T16. Capture:[cpu-install.json](inference/prelaunch/cpu-install.json).
- Lambda20 quartet/Base reference job sealed;1415 source/checkpoint/cache
  identities verified, including1374 frozen archive source files. Benchmark CLI
  accepts tokens20/50 directly; no legacy wrapper needed.
- Scientific config comparison:only pressure weight20 to50 differs from Run075;
  random step-zero bytes identical.41 own Python sources parse; five Bash and
  five PowerShell scripts parse. All five frozen benchmark files are byte-identical
  to Run072. Capture:[source audit](prelaunch/source-audit-001.json).
- Production scheduled provider-stop/read-back scripts passed a local mock-CLI
  Task Scheduler probe, exit0/stopped status; task retired. This verifies
  independence from Codex, not a real provider stop. Capture:
  [guard probe](prelaunch/guard-probe-001.json).
- Runpodctl2.15.0 read-only authentication passed:the exact unrelated Pod ID/name
  from the MCP inventory is readable through the CLI used by the stop guard.
  No cloud mutations performed.
- Canonical training/validation caches freshly hash-verified. Deployment Git
  bundle and benchmark reference/job archives have verified outer SHA256/bytes
  and archive-member hashes. Final tags002/references-002 supersede001 after the
  stock refresh; source files and scientific inputs remain unchanged.

CPU checks do not establish production CUDA FP16 fit, throughput or custom-kernel
qualification. The four exact CUDA preflights and full RTX5090 checks occur only
after launch approval, using unchanged scientific inputs and tolerances.

Post-launch: all four exact lambda50 CUDA preflights passed on the owned two-A100
Pod. Six complete boundaries each, first warmup excluded; full338-block validation,
diagnostics/checkpoint round-trip, matching runtime/cache/initialization/order/
source identities, no overflow or skipped update. Median5.7365–5.9063s. Captures
copied and checked against remote SHA256; the local production-preflight validator
passed with the original provider-createdAt deadline. Scientific training started.
RTX5090 qualification was pending at that stage.

All four scientific conditions completed712 updates without skips. Complete local
cohort/source/config/coverage/gradient/retention/hash verification passed. All248
condition files and18 closed control files are locally verified, including48
models and12 full resume states. Native training exports have4 checkpoint,
48 site-layer and304 parameter rows. Training Pod deleted and read-back absent;
its independent scheduled task retired. RTX5090 qualification was pending here.

Final RTX5090 verification passed for complete source/input/runtime/GPU identity,
six full processes/two excluded smokes, all338-block numerical captures and1344
paired timings per checkpoint/Base comparison. All81 benchmark files and3 closed
controls copied/hash-verified. Exports:10 checkpoint,60 layer,760 parameter rows.
Frozen K050 passes all lambda20 references and3 new lambda50 checkpoints. P2 L1N
lambda50 fails input324 in every replicate; elementwise bound fails, maxabs.75,
relativeL2 .00085601455, loss difference about9.365e-7. Native graph/no-skip match
own native eager exactly. Negative evidence retained; failed candidate excluded
from practical selection. Both Pods deleted/read-back absent, all guards retired.
