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

## Post-launch verification

After explicit approval, all five frozen dependencies compiled on theRTX5090.
Three excluded smokes and nine full processes passed complete qualification;
45 checkpoint/process checks per implementation,338 blocks each, zero failed
blocks. Each full timing mode has64 inputs x7 passes/process and full logits.
Peak reserved7.34765625GiB passes the10% headroom requirement.

The3,639,553-byte archive and all113 transferred members passed SHA256
verification. `inference/21_report.py` reverified1455 input/five frozen source
identities, source/config/jobs/checkpoints, full validation, paired timing,
complete diagnostics and one physical GPU. This passed before Pod deletion.

`22_tables.py` exported15 checkpoint/group,90 layer and1140 weight rows;
checks enforce integer count pooling, complete per-layer activation counts,
finite statistics and RMS identities. The closeout check verified every
table source/output hash, nine unique retained checkpoints, three groups,
qualification-summary coverage, report links and the90min/USD3 envelope.
Python syntax/diff checks passed. The unchanged pre-launch bootstrap suite
was not rerun merely to repeat an already passed check.
