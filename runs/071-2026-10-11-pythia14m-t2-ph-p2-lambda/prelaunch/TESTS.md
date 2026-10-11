# Prelaunch checks, 11 October 2026

Executed in the repository Windows `.venv`; all exit codes0.

| Command | Result |
| --- | --- |
| `python -m pytest -q runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda/test_run071.py` |16 passed in17.88s |
| `python -m pytest -q runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda/inference/test_latency.py --basetemp=.pytest_tmp/run071-latency` |3 passed in.03s |
| `python -m pytest -q tests --basetemp=.pytest_tmp/run071-bootstrap` |242 passed in12.09s |
| `python runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda/09_local_smoke.py` |Six real14M FP32 CPU boundaries passed; latest record in local-smoke.json |
| `python runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda/inference/11_cpu_install.py` |Three retained references and six random development models passed native forwards and BF16 adapter installation; CPU only |
| `python runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda/inference/01_prepare.py verify` |1399 source/input identities verified |
| `python -m compileall -q runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda -x archive` |All run-local Python parses |
| Git Bash `bash -n` separately for each of00_setup_remote.sh,08_pipeline.sh,inference/04_setup.sh |All three parse |
| `python runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda/07_prepare.py --tag 001` |Canonical cache byte/hash checks passed;223,688,275-byte committed source bundle sealed |

The report's h/z count parser was also exercised on the existing complete
Run070 P2/kappa0 BF16 diagnostic. Its integer pooled counters reproduce the
previously reported88.442884%/93.620643% zero fractions and.192995%/35.779459%
MMA bypass. This is a schema/aggregation check, not new scientific evidence.

The CPU smoke was refreshed after deployment-source edits so its run-code
identity matches the implemented files. None of these checks establishes
CUDA FP16 production fit, CUDA numerical equivalence or benchmark latency.
Full production preflights and scientific qualification require launch approval.

## Post-approval transport correction

Before benchmark deployment, `06_seal.py` was corrected to require this sweep's
exact nine unique full processes, replacing an inherited fifteen-process count.
`python -m pytest -q runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda/inference/test_latency.py --basetemp=.pytest_tmp/run071-seal-fix`
passed4 tests in.13s, including actual archive/member-hash verification and
missing/duplicate-process rejection. Training runtime identity still matches
the prelaunch CPU smoke and deployed commit28531a91. All1399 frozen identities
passed again before sealing replacement benchmark bundle references-002.

## Collection and report after numerical qualification failure

Four focused recovery tests passed: two in
`prelaunch/attempts/latency-execution-004/test_collection.py` and two in
`test_evidence_report.py`. Complete unqualified sparse evidence retains its
negative flag; incomplete blocks/predictions, unqualified native modes,
duplicate/missing gate indices and incorrectly promoted qualification are
rejected. Kernels, benchmark leaf, bounds and training inputs are unchanged.
