# Run072 launch proposal

Status: **executed and closed after verified retrieval**. The proposal below
records the reviewed launch definition. All nine processes qualified; Pod
`hfm3zd8xzd4gx6` was deleted and its absence verified. See
[execution record](README.md#execution-and-verified-closeout) and
[results](results/REPORT.md).

## Exact workload and checks

Retained14M T2/Ph and T2/P2 at kappa0/lambda1/1.5/2/5/b1 plus Base.
No retraining; unchanged checkpoint/kernel bytes and numerical bounds.
Three lambda groups each contain new Ph/P2, lambda1 Ph/P2 and Base.
Four modes: native eager/graph, frozen K050, h/z-only no-skip diagnostic.
Three excluded4-input/8-block smokes, then nine fresh full processes.
Every full process qualifies all338 complete validation blocks from500
documents;691886 predictions,1444 excluded tail tokens. BF16 B1/T2048
uncached full50304-logit forward,64 fixed inputs x7 paired passes x3 processes,
1344 paired observations per comparison. Complete sparse failures are retained
without retuning; native failure/incomplete evidence stops collection.

[Tests](prelaunch/TESTS.md):13 focused tests;242 full bootstrap tests;
nine retained trained-model CPU native forwards/BF16 K050/no-skip installations;
1455 input identities/five byte-identical implementation files; syntax checks.
These are local CPU/source/mechanics checks, not CUDA qualification.
The exact CUDA smokes/full-validation checks occur only after launch approval.

## Proposed resource and live stock

RunPod `get_gpu_type`, POD/count1/CUDA floor12.8, read UTC2026-10-12 11:32:13:

| Cloud | RTX5090 stock | Catalog GPU USD/hour | VRAM |
|---|---|---:|---:|
| Community |LOW; host CUDA13.1 available|0.69|32GB|
| Secure |NONE|1.19|32GB|

Use **one RTX5090**, name `run072-lambda-rtx5090-001`: the first available
Community/Secure card at no more thanUSD1.19/hour, preferring Community when
both have stock. This placement choice preserves the confirmed GPU model,
software/method and cost ceiling. No GPU-class substitution.
Availability is volatile: refresh immediately before creation and require
stock for the exact requested class/count/cloud/CUDA floor. Do not create if none.
The read did not return a Community data-center location; do not invent one.
Allow provider placement and retain actual location/machine/UUID/driver from
creation/read-back/environment capture. Secure data-center reads contain no
RTX5090 match. No network volume constrains placement.

Image is the exact digest visible on existing Pod `qa00sm05lmrs7w` in the
current account inventory, matching Runs070/071:
`runpod/pytorch@sha256:0a360022e8de4375af99430f84e8b38951acc397252163a37ceac7204d01be35`.
Python3.12/Torch2.11.0+cu128/Transformers5.12.1/NumPy2.5.0,
unchanged58-package freeze and verified official vendor wheels; CUDA floor12.8.

50GB container disk plus40GB Pod volume mounted `/workspace`.
Only22/tcp/SSH, with registered public key and public IP when using Community.
Use the inspected runpodctl2.14.0 `pod create` flags for the public-IP
requirement (not expressible by the current MCP create schema); subsequent
MCP read-back must verify name/image/GPU/count/cloud/disk/mount/SSH/rate.
Current CLI authentication passed and the account has two registered keys.
The three existing EXITED Pods and two network volumes are foreign and untouched.

## Time, fit and billable limits

Run071's same full queue completed in833.75s; summed leaf execution795.30s.
Maximum reserved GPU memory7.345703125GiB, allocated6.533906937GiB. Run070
already executed the same14M/full-logit class on32GB RTX5090. This is strong
fit evidence, not a new-device memory measurement; production requires10%
headroom and retains actual peaks.

Estimated creation-to-verified-retrieval ETC30--60min:
upload about450MiB using historical direct SSH rates.4--.47MiB/s
(roughly16--19min), provisioning/install/compilation about5--20min,
three smokes/nine full processes about15min, retrieval/audit about2--5min.
These intervals overlap imperfectly and are estimates; a slow machine or
transfer may exceed60min. CPU checks do not calibrate RTX5090 runtime.

**Maximum aggregate billable GPU time90min; maximum run costUSD3.**
At Community nominal rate, compute cap=.69*1.5=USD1.035;
at the reviewed Secure rate ceiling,1.19*1.5=USD1.785.
Running disk90GB atUSD.10/GB/month, using730h/month, costsUSD.018494
for90min; nominal combined capUSD1.053494 Community/USD1.803494 Secure.
Expected30--60min costs roughlyUSD.35--1.21 depending on cloud/duration.
The remainder ofUSD3 is a ceiling buffer, not permission for
more GPU hours, another class or concurrent Pods. Any infrastructure replacement
must fit the remaining aggregate90min and budget, preserve original attempts,
and use the same unchanged scientific inputs.

Storage/transfer source: [RunPod Pod pricing](https://docs.runpod.io/pods/pricing),
read12 October2026: container and running Pod volumeUSD.10/GB/month;
stopped volumeUSD.20/GB/month; no ingress/egress fees. At a deadline stop,
40GB workspace costsUSD8/month until verified retrieval/deletion. No new
network volume or standing resource is proposed. These are estimates;
provider billing/read-back rates and teardown receipts govern actual cost.

## Transfer inventory and source identity

One immutable compressed input archive contains nine retained checkpoints
(506,514,096 model-weight bytes total), their original provenance and all
three sealed jobs, validation cache,1374 archived source files, kernel catalog,
package/wheel locks, run-local source and config. The input audit covers1455
unique identities plus five unchanged measured-implementation files.
Uncompressed retained source/input content540,843,604 bytes, plus run-local code.
No training cache, new training checkpoint or recovery state is transferred.

Two undeployed packages are ready: `inference/bundles/inputs-001.tar.gz` for
Secure and `inputs-002.tar.gz` for Community. They differ only in the
pre-execution cloud/rate fields of `config.json`; all other1472 members,
checkpoint/kernel/job bytes remain unchanged. Select the cloud, copy its
corresponding `prelaunch/config-{secure,community}.json` bytes to
`inference/config.json`, and deploy the matching archive tag. The transport
rejects a package/config mismatch before upload. Archive byte count,
SHA256 and member inventory are in the bundle receipt and
[launch definition](prelaunch/launch-definition.json).
The credential-free guards are uploaded separately from committed source.
Require full archive hash and1455 input/five frozen source checks before running.
Record deployment commit/package freeze/nvcc/nvidia-smi/UUID/builds.

Retrieve every attempt result/manifest/events/raw timing/quality, complete
activation/weight/MMA diagnostics, first-failed-block top-error logit captures, smoke and
process logs, environment/deployment/setup files, queue status and control
logs. Prior Run071 retrieval was about5.7MB compressed; budget20MB and
five minutes for retrieval. Raw validation token captures remain local/outside Git.
Model/data/archive/wheel binaries and credentials are excluded from commits.

## Detached execution, monitoring and teardown

All logs/results/immutable inputs reside under persistent `/workspace`.
Run the setup/precompile/fixed queue in one detached process group, with
recorded PID, continuously written status/events and terminal exit file.
Pinned compiler/env paths are set explicitly for both precompile and leaf
processes; exact input verification precedes queue execution.

Monitor read-only every60s with idle waits. Report group/process/stage,
completed processes, latest BF16 native loss (pending until validation),
completion throughput, memory/disk/transfer health and refreshed ETC.
Use a shorter wait near projected completion. Warn/check sooner for terminal
failure, incomplete evidence, native qualification failure, memory>90%, stale
status/logs for five minutes, slow setup/upload, or insufficient remaining lease
for a600s leaf plus300s retrieval reserve. Failed K050 qualification alone
is a scientific result and does not trigger tolerance changes.

At creation, record a90min absolute stop deadline; arm the hidden workstation
provider-stop guard and credential-free on-Pod process guard. The latter ends
workload processes only; the workstation guard stops billable GPU compute.
Guards bind to the recorded created Pod ID/name. They are a backstop;
normal retrieval/deletion should occur well before the deadline.

After terminal completion, seal/hash the evidence archive, copy it, verify
every member locally, then audit all input/source/runtime/coverage/paired
timing/qualification/physical-device identities. **Only then delete the Pod**,
disarm its owned guard and verify absence by fresh provider inventory.
If retrieval fails, stop compute and preserve workspace for recovery; report
the observed continuing disk charge rather than falsely claiming deletion.
Reconcile posted billing later if provider buckets lag. No push or manuscript edit.

The user confirmed the scientific design, including retained diagnostics.
The pre-launch post-hoc question was answered: keep the confirmed measurements.
All checkpoint/cache/training-trace identities remain retained.
Launch approval explicitly authorizes this resource/envelope and normal
retrieval/verified teardown; it was explicitly received on12 October2026
([approval receipt](prelaunch/launch-approval.json)).

Capacity update UTC2026-10-12 11:40:47: both clouds reportNONE
([latest read](prelaunch/latest-capacity.json)).
The earlierLOW snapshot is retained as history; it is not current capacity.
Refresh both cloud reads before creation. If no matching card is available,
wait without creating a billable resource; do not substitute another GPU.

Post-approval refresh UTC2026-10-12 11:54:02: both clouds reportNONE
([retained read](prelaunch/capacity-20261012-115402.json)). No Pod created.
