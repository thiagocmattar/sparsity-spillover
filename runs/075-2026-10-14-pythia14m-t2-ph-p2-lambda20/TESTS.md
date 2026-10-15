# Run075 pre-launch verification

- Full bootstrap suite:242 passed (`tests`, CPU).
- Run075 training suite:13 passed. Exact six-layer h/z ports and post-gate
  pressure capture for all four conditions; lambda=20 applied; checkpoint topology
  round-trip; complete data schedule/validation invariants; atomic overflow;
  tensor-mean normalization. Independent accumulated joint-objective L1N oracle
  compares parameters and both Adam moments over three updates. Independent OL1
  oracle compares task-only moments and projected budgeted correction at lambda=20.
- Benchmark suite:12 passed. Complete retained negative evidence, qualification
  coverage/native anchors, finite and unique timing pairs, method/sites/lambda/
  budget consistency, six-process completeness and rejection of unqualified
  timings from practical comparisons. Historical fixtures remain historical.
- Real14M CPU FP32 smoke:four conditions passed, B1/T16/GAS1, identical random
  initial parameters and method-specific gradient/correction behavior. This does
  not establish CUDA FP16 memory fit or throughput.
- Nine native CPU full-logit forwards and BF16 K050/no-skip installations passed:
  five trained lambda=10/Base references and four untrained development models,
  B1/T16. No custom CUDA execution or latency qualification.
- Reference/source/cache inventory:1415 identities verified; four matched lambda=10
  references from Run074 and canonical Base from Run004; complete validation
  and1374 frozen source files. Lambda10 job sealed before benchmark execution.
- Python AST:40 own sources passed; three Bash scripts parsed; three PowerShell
  scripts parsed. Five frozen benchmark files byte-identical to Run072. Matched
  scientific config audit shows only pressure weight 10 to 20 changed.
- Independent Task Scheduler probe passed: production stop/read-back script ran
  against a local mock CLI, exited0 and observed EXITED. Task retired. This
  demonstrates independence from Codex process lifetime, not a real cloud stop;
  exact real-Pod guard checks occur after separately approved launch.
- Runpodctl read-only authentication passed; an exact stopped resource from the
  MCP inventory is readable through the CLI used by the scheduled guard. No cloud
  mutation. Canonical cache inventory and deployment bundle hashes verified.

Captures: [local smoke](prelaunch/local-smoke.json),
[source/config audit](prelaunch/source-audit-001.json),
[guard probe](prelaunch/guard-probe-001.json).
All four exact lambda=20 CUDA preflights passed on the owned two-A100 Pod before
scientific training. Each ran six complete FP16 optimizer boundaries, first
warmup excluded, full 338-block validation, diagnostics and checkpoint round-trip.
Medians:Ph5.7671s OL1/5.7500s L1N; P25.9075s OL1/5.8875s L1N. Peak reservation
61,400,416,256/85,093,777,408bytes (72.2%). No overflow/skipped updates; source,
initialization, schedule, runtime and canonical cache identities matched.
Four captures copied/hash-verified; the local production-preflight validator
also passed with the original lease deadline. Scientific training is active;
All four scientific conditions subsequently completed 712 updates without skips;
the full local cohort/source/coverage/gradient/retention/hash verifier passed.
All 48 models/12 resume states and 248 condition files plus 18 terminal control files
are retained locally. Training export has4 checkpoint/48 site-layer/304 weight
rows. Training Pod deleted/read-back absent; its scheduled task retired.
All six full RTX5090 processes and two excluded smokes completed. Complete
source/input/runtime/GPU/qualification/timing audit passed locally;78 benchmark
files and three closed terminal controls copied/hash-verified. Each graph mode
passed 30 checkpoint/process checks over 338 blocks each: zero failed blocks.
K050 maximum abs.25/relativeL2.00005405234; native graph/no-skip were numerically
identical to own native eager anchors. Export:10 checkpoint/60 layer/760 native
weight rows. Both owned Pods deleted/read-back absent; all owned guards retired.

The final transport review caught a historical5/10 token restriction in the
original17 CLI. New27 entry point reuses its functions with approved10/20 tokens;
local mocked lambda=20 push verifies bundle/job/readiness/connection closure,
and CLI help/AST pass. No cloud mutation or scientific source change.
