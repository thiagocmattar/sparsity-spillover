# Run073 prelaunch verification

Completed locally on 2026-10-13. These checks establish implementation mechanics
and retained input provenance. Later CUDA execution and recovery checks are
recorded below; this opening table retains the original prelaunch scope.

| Check | Result | Scope |
|---|---:|---|
| Bootstrap `pytest tests -q` | 242 passed | Repository methodology/invariants |
| `pytest .../test_run073.py -q` | 17 passed | L1N gradient/moment, capture, clipping, overflow, config and schedule |
| `pytest .../inference/test_latency.py -q` | 12 passed | Complete negative evidence, paired inputs, five checkpoint roles, twelve processes |
| `09_local_smoke.py` | Eight passed | Real14M random-replay CPU FP32 B1/T16/GAS1 training boundaries |
| `inference/11_cpu_install.py` | 17 passed | Nine retained references + eight untrained development14M models |
| `inference/01_prepare.py verify` | 1,447 identities verified | Nine reference checkpoints, cache and frozen source/code |
| Python AST parse | 38 files passed | Run and benchmark Python source |
| Bash `-n` | Three files passed | Setup and pipeline shell scripts |
| PowerShell AST parse | Passed | Scoped provider deadline stop guard |

The L1N mathematical test compares a direct scalar joint objective against
component-gradient accumulation over two microbatches and three AdamW updates,
for all four lambdas, including a pressure-only parameter. It verifies
parameters and both AdamW moments/step, rather than only mirroring intermediate
implementation outputs. Additional tests reject missing post-gate captures,
invalid method/budget/coverage and atomic component/combined overflow.

The CPU architecture smoke records
[local-smoke.json](prelaunch/local-smoke.json). It is not a full-budget run.
The benchmark CPU smoke records
[cpu-install.json](inference/prelaunch/cpu-install.json): finite FP32 B1/T16
full50,304 logits, then BF16 frozen K050/no-skip installation on clones with
correct h/z/skipping metadata. It does **not** execute custom CUDA kernels,
full validation or latency, and eight development models are untrained.

Historical negative benchmark fixtures are remapped only inside a temporary
test directory to the new same-lambda-OL1 role names. They exercise retained
failure handling; they are not new measurements or checkpoint inputs.

Run the three pytest suites in separate processes. A combined collection
attempt hit the repository's historical unqualified `run_config` module-name
collision (Run002 versus Run073); separate suite invocations all pass.
No scientific-code relaxation was made to work around this test collection issue.

Frozen K050 implementation identity is recorded in
[provenance/frozen-implementation.json](inference/provenance/frozen-implementation.json).
The five files are byte-identical to Run072, including their historical private
aliases. Dataset/model weights, archives, caches and raw failure tokens remain
local/remote retained artifacts and are excluded from Git.

All eight exact CUDA preflights subsequently passed, with zero skipped updates
and reserved memory 61,400,416,256 bytes on 80GB A100s. Six completed scientific
conditions passed `03_verify.verify_attempt`, including source/configuration,
all338-block validation, all712 gradient records and every checkpoint hash.
Their archives and all372 members were verified locally before installation.

`23_training_snapshot.py` re-ran those six scientific verifiers and emitted six
checkpoint rows and36 per-layer rows. A separate output audit checked every
recorded source/output SHA and byte size, integer-count pooling from layers,
and empty latency/MMA cells. Its Python AST and the control seal helpers'
Bash syntax checks passed. Deployed scientific code/configuration is unchanged.

The original lambda5 conditions were interrupted. Ph has since completed its
step712 diagnostic-only recovery, passed the original per-attempt verifier and
been retrieved: its archive and all120 members, including the interrupted
origin, are SHA/byte verified. P2 step512 continuation also completed and passed the complete cohort/origin audit. RTX5090
lambda1 smoke and all three full338-block processes passed. All remaining groups completed; full local benchmark evidence verification passed.

## Infrastructure recovery checks

`24_recover_training.py` leaves the deployed trainer intact and adapts only its
attempt lifecycle, restored state, inherited summaries and first loop index.
Four tests passed: restored weights/AdamW moments/scaler/RNG produce identical
subsequent randomized CPU updates; metadata drift is rejected; boundary, data,
LR, validation/diagnostic calls and recurring checkpoints remain unchanged.
All 242 bootstrap tests also passed again. Original interrupted attempts are
retained beside separate infrastructure attempts; adapted function/source hashes
and the eight narrow edits are retained in each new attempt.

A zero-update CPU restoration of the retained real14M lambda2 step512 checkpoint
preserved all 14,067,712 parameters, AdamW moments and scaler exactly. Parameter
SHA-256 was `9713609a5e0ad4b967ffd82125bc48f9e0dc55d8e4d91a139991d2485f805ba5`.
This did not assign A100 CUDA RNG state or execute cloud updates. Post-migration inspection found complete Ph712 and P2512 states. Both
actual A100 state restorations succeeded, including CUDA RNG assignment; Ph
completed and P2 emitted all resumed updates. The P2 launcher and recovery control
seal scripts passed Bash syntax checks. The scoped complete-cohort/origin
verifier and transfer-only SFTP change compile; their end-to-end checks passed after final training retrieval. The frozen scientific/runtime source identities are
unchanged.


`26_verify_recovery.py` passed on all eight selected completed conditions, each
with712 consecutive successful updates and complete338-block diagnostics. Both
interrupted origin inventories and inherited prefixes match retained evidence.
Training archives verify652 members including45 control files;119 model and29
optimizer/scaler/RNG checkpoints are retained. Both training Pods were deleted
and their absence verified. Control seal002 failed on an import path;003 failed
on relative paths;004 passed with absolute paths and the run import path, and
all failure logs remain in the verified control archive.

The original frozen17 transport file was restored after the source-identity
check flagged a transfer-only optimization. The larger-buffer retry is isolated
in27; no frozen source or validation contract is relaxed. Complete source
identity now passes unchanged. `28_training_tables.py` exported8 checkpoint,96
site-layer and608 stored-weight rows. An independent audit verified every source
and output SHA/byte size, per-site integer pooling,76 tensors per checkpoint and
complete14,067,712-parameter coverage.


## Final matched RTX5090 verification

Pinned environment/input verification and precompilation passed. Four excluded
smokes and twelve fresh full processes completed on one physical RTX5090 UUID
417e8e35-7f5f-8af7-6e46-681f7a7cb871. Each of the three tested graph
implementations passed60 full checkpoint/process checks,20280 blocks, with zero
failed blocks. Candidate maximum absolute error0.25 and relative L2
0.00012342575064394623 satisfy the unchanged bounds; qualification does not
claim bitwise candidate equality. Native/no-skip graph errors are zero.

The benchmark archive/all146 members and three additional closed control logs
are locally SHA/byte verified. `21_report.py` audited frozen source/input/runtime
identities, one GPU UUID, complete qualification, unique diagnostics and matched
64-input/seven-pass timing coverage:1344 paired observations per comparison.
`22_tables.py` emitted20 checkpoint,120 layer and1520 weight rows. Independent
checks passed for all source/output identities, pooled integer exact-zero/MMA
counts, positive timings and all60 full checks per implementation. Native
application timings and strongest qualified Base modes remain explicit. Peak
reserved process memory7.34765625GiB is across five checkpoints, not per-model.

RTX5090 Pod deleted after verification; all three owned Pods absent on final
read-back. Foreign stopped Pods/two network volumes unchanged; no new volume.
Duration/rate estimate including storage allowanceUSD25.7765 is withinUSD30;
posted billing remains incomplete. No kernel, tolerance, scientific input,
manuscript narrative or promoted finding was changed.
