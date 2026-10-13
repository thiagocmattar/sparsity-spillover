# Run073 launch definition

**Explicit USD30 launch approval received.** The design and diagnostics were
confirmed separately. The following reviewed definition remains the execution
contract; [approval](prelaunch/approval-001.json) and
[training lease](prelaunch/lease-training-a-001.json) record authorization and
the owned Pod, creation-based deadline and read-back rate.

## Proposed allocation and price

Read-only Runpod v2 catalog reads on 2026-10-13 report:

| Stage | Allocation | Secure GPU rate | Maximum running duration | GPU cost ceiling |
|---|---|---:|---:|---:|
| Training | One Pod, two A100-SXM4-80GB GPUs | $1.79/GPU-hour; $3.58/Pod-hour | 6.5 hours from creation | $23.27 |
| Benchmark | One Pod, one RTX5090 | $1.19/hour | 3 hours from creation | $3.57 |

Total GPU ceiling $26.84; proposed **maximum incremental bill $30** including
storage and transfer reserve. Running container/volume storage is
[$0.10/GB-month](https://www.runpod.io/pricing); the maximum-duration storage
estimate is about $0.16 using a 730-hour month. GPU rates also match that live
official pricing page. Verify each actual Pod rate before accepting the lease.
No paid transfer service is proposed; SSH transfers and pinned public downloads
use these Pods. Provider-specific unexpected charges count against the cap.

The latest two-GPU A100 Secure capacity is LOW in US-MD-1; its host CUDA13.2
supports the pinned CUDA12.8 runtime. Four/eight-GPU A100 placements were
unavailable in earlier reads. RTX5090 Secure capacity changed from LOW in
EU-CZ-1/EUR-IS-2/EUR-NO-1 to NONE in the last read; do not provision that stage
until matching stock returns. [Catalog receipt](prelaunch/cloud-catalog.json)
records this final proposal read. Availability waiting can extend wall-clock ETC
without renting an idle GPU. Completed training is retrieved/verified and its
Pod removed independently of any wait for the later benchmark allocation.
Capacity is ephemeral: refresh the exact product/cloud/count/CUDA-floor read
immediately before creation. No GPU-class, precision, batch or scientific
fallback is authorized. Do not create a second training Pod for a slow boot.

Training uses four independent two-GPU waves, ordered by lambda1,1.5,2,5
(Ph and P2 together). Each worker gets one GPU; no distributed training.
Provision the RTX5090 only near/after completion of the last training wave,
when its required inputs are ready, to avoid hours of paid idle time. The
four benchmark jobs execute sequentially on that one physical GPU.

## Image, storage and resource fit

Pinned image:
`runpod/pytorch@sha256:0a360022e8de4375af99430f84e8b38951acc397252163a37ceac7204d01be35`.
The session read of official template `runpod-torch-v280` confirms its tag
`runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`.
Install pinned Python3.12/Torch2.11+cu128/Transformers5.12.1 and verified vendor
wheels; benchmark package freeze is retained separately. CUDA floor12.8.

Expose SSH22/tcp only, using the existing account key; no public notebook/UI.
Use 50GB container disks, training80GB and benchmark40GB Pod volumes mounted at
/workspace. Checkpoints, caches, source and logs live under /workspace.
No new network volume: [research/COMPUTE.md](../../research/COMPUTE.md) explicitly
uses Pod volumes when artifacts need not remain on cloud after a Pod. This
repository instruction takes precedence over the generic Runpod pod-deploy
skill's network-volume default for training. US-MD-1 offers STANDARD network
volumes, but this run requires no retained cloud storage after verified
retrieval. A stop preserves the Pod volume; deletion destroys it.
**Retrieve and verify all agreed artifacts before deletion.**
Stopped disks bill $0.20/GB-month until deletion; deadline stops are a recovery
backstop, not normal cleanup.

Local GPU: RTX5070 Ti Laptop, 12,227MiB total VRAM (7,433MiB free at the read).
Matched Run071 exact A100 preflights reserved 61,400,416,256 bytes (~57.2GiB).
The unchanged production batch does not fit locally; no local production run is
proposed. Historical OL1 A100 medians were 5.739–5.883sec/update, about
68–70min/condition and 4.6–4.7h for four waves. This is a provisional proxy for
L1N, not an L1N CUDA measurement. Allow ~5–6h for training/setup/preflights/
diagnostics/retrieval and ~0.5–1.5h for RTX5090 work: roughly6–8h end to end and
$19–24 expected incremental cost, subject to fresh preflight measurements.

After approval, test all eight exact FP16 MB32/GAS32/T2048 conditions for six
boundaries each, complete validation and diagnostics, plus checkpoint reload.
Start fresh scientific training only if every preflight passes, reserved VRAM
<=90%, zero skipped updates, median boundary<=8sec, and projected full waves
fit the remaining lease with a 30min retrieval reserve. No preflight update
is reused as scientific training. RTX5090 gets four B1/T2048 smokes and
unchanged full-validation qualification.

## Transfer and retention

Upload the committed Git bundle and 56,279,344-byte random replay, verifying
their hashes remotely. Rebuild MiniPile once on the training Pod from pinned
dataset/tokenizer revisions; require canonical train/validation cache hashes
before preflight (train5,966,845,664 bytes; validation2,774,672 bytes).
Retain its cache metadata, hashes and identities locally; datasets are not
committed. Do not upload credentials or released model weights.

The benchmark reference bundle contains nine retained checkpoints, validation
bytes, 1,374 frozen source files, source/wheel/package manifests, benchmark code
and provenance. `inference/01_prepare.py verify` checks 1,447 source/input
identities including the five frozen implementation files. Hash receipts and
byte inventories are retained under prelaunch/ and inference/bundles/.
The prepared reference tar is 543,488,000 bytes, SHA-256
`926713d0dfde298e36cdb4bd1216c14dedf634531729ad2db5be5c33e7643a08`.
After each completed new lambda pair is hash-verified locally, seal an immutable
five-checkpoint benchmark job and transfer its two new final checkpoints.

Retrieve all96 model snapshots,24 optimizer/scaler states (~8GB uncompressed
estimated), per-update gradient traces, full validation/activation/weight/logical
diagnostics, runtime/preflight/control logs and transfer manifests. Retain all
12 full benchmark outputs, four excluded smokes, paired host/CUDA samples,
per-layer MMA/SIMT diagnostics, qualification arrays/failure captures, memory,
GPU UUID/environment and setup receipts. Every archive and member gets a local
SHA-256/byte verification; verification precedes installation of received files.

## Monitoring, stop and teardown

Detached process groups/logs survive SSH disconnection. A credential-free remote
deadline guard stops the workload; a hidden workstation provider guard stops
only the scoped Pod at its creation-based deadline and preserves /workspace.
Use pinned runpodctl2.15.0 and re-read SSH details for each connection.

The original launch definition used read-only monitoring every60sec. On
2026-10-13 the user explicitly requested longer `-Seconds` sleeps. Normal
monitoring now sleeps600sec between checks, with shorter completion-window
or warning checks. Each snapshot reports condition/update, current task/L1 loss,
tokens/sec, refreshed training/benchmark ETC, memory/disk and progress.
If projected completion is sooner than600sec, check in that completion window.
Warn/check sooner for nonfinite loss, any skipped scientific update, failed
native qualification, memory>90%, stale event>10min, disk pressure, process
failure, source/cache mismatch or an ETC that exceeds the lease/reserve.
A custom K050 qualification failure remains a result and does not trigger
kernel/tolerance changes.

Seal each completed condition and pipeline controls; transfer and verify locally.
After both complete cohorts pass their evidence verifiers, delete the two owned
Pods and re-list Pods/volumes to confirm cleanup. Leave foreign resources alone:
the three pre-existing stopped Pods and two pre-existing network volumes are
outside this run. No network volume or endpoint is being added.
If a deadline fires before retrieval, preserve the volume and report the
remaining storage/resource state; do not delete unverified evidence.
