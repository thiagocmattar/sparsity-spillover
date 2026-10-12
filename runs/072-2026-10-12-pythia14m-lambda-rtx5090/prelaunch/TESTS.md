# Run072 prelaunch checks

All final checks passed in the repository Windows `.venv` (Python3.12.10,
Torch2.11.0+cpu, Transformers5.12.1; local Paramiko4.0.0 for transport).
The production Linux CUDA environment remains separately pinned.

| Check | Result | Scope |
|---|---|---|
| `inference/01_prepare.py freeze` / `verify` |1455 inputs plus five implementation identities verified| Retained checkpoints/metadata/provenance, validation, candidate catalog, package/wheel locks, frozen source archive; byte-identical benchmark leaf/adapters/precompiler/reducer |
| `python -m pytest -q .../inference/test_latency.py` |13 passed| Existing338-block negative evidence, coverage/gate integrity, qualification labels, timing pairing/completeness/finiteness, lambda/reference identity, nine-process sealer, practical-mode exclusion, corrupt transfer rejection |
| `python -m pytest -q tests` |242 passed| Full bootstrap mathematical/site/count/serialization suite |
| `inference/11_cpu_install.py` |Nine passed| All retained trained14M native FP32 CPU B1/T16 full-logit finite forwards; BF16 K050/no-skip adapter gate/skip flags; archived native source |
| Python AST parsing |Passed| All run-local Python; no imported CUDA extension execution |
| Git Bash `bash -n` |Passed| Pinned environment/setup shell |
| PowerShell parser |Passed| Scoped workstation provider-stop guard |
| Sealed deployment archive |1473 members verified| Every member matches its byte count/SHA256 and current input/source bytes; archive002 |
| Existing excluded GPU smokes |Three audited|8-block/4-input/2-pass scope accepted, native modes qualified, sparse failure flags retained; historical Run071 evidence only |

The first transport test invocation used system Python, which lacked Paramiko;
it failed before transfer code could import. Re-running in the existing repository
`.venv` passed all13 tests. No dependency/kernel/tolerance change was made.
The full bootstrap suite also passed in both environments; the final venv run
was242 tests in9.36s. The final CPU check uses archived native source and retained
trained checkpoints, not untrained development substitutes.

CPU checks do not establish custom CUDA execution, full-validation qualification,
RTX5090 memory fit or runtime gains. Those measurements require launch approval.
Source scripts and receipts remain beside the run; model/data/cache/archive
binaries and raw failure token captures stay outside Git.
