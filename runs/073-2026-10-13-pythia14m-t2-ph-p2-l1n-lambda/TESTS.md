# Run073 prelaunch verification

Completed locally on 2026-10-13. These checks establish implementation mechanics
and retained input provenance; **CUDA fit, speed and qualification remain
pending the approved cloud preflights/execution**.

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

The two lambda5 conditions were interrupted and have not passed final artifact
verification. RTX5090 B1/T2048 smokes and full338-block qualification remain
unexecuted. No new latency or executed MMA/SIMT result is claimed.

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
This did not assign A100 CUDA RNG state or execute cloud updates. Actual lambda5
checkpoint completeness and CUDA recovery remain pending inspection.
