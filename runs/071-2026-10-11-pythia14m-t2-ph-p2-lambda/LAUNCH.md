# Run071 launch proposal

Status: explicitly approved on11 October2026 within the combined USD30 ceiling.
This document and [launch-definition.json](prelaunch/launch-definition.json)
preserve the definition reviewed at approval. Actual creation, deployment and
verification receipts are appended to the [execution record](README.md).

## Workload

Six independent random-init14M conditions: T2/Ph and T2/P2, each at
kappa0/lambda1.5,2,5/b1. All run712 updates with the matched initialization,
data order, optimizer, budget, complete validation and retained diagnostic
package described in [README.md](README.md) and [config.yaml](config.yaml).
One condition per A100; no distributed gradients or batch change.

Every GPU first executes a non-evidence production preflight: six real
MB32/GAS32/T2048 FP16 boundaries (five measured after the first), complete
338-block validation and activation/logical diagnostics, and checkpoint
round-trip. Require canonical input/order/init hashes, declared six/twelve
captures, finite/correct OL1 weights/budget, no skipped updates and at least
10% VRAM headroom. Discard that state; fresh scientific training replays the
approved step-zero bytes. This does not shorten the712-update budget.

Each completed Ph/P2 lambda pair is retrieved/scientifically/hash verified
before immutable inference import. One benchmark job measures the pair plus
retained lambda1 Ph/P2 and Base on one physical GPU. Three full fresh processes
per job, sequentially; full338-block qualification,64 inputs x7 timing passes,
BF16 full-logit B1/T2048. Three excluded small smokes precede the jobs. Retain
MMA/activation counters in the first full process per lambda. Runtime comparisons
use remeasured controls; historical RTX5090 times are not denominators.

## Implemented checks

[Test record](prelaunch/TESTS.md), [CPU boundary smoke](prelaunch/local-smoke.json)
and [CPU adapter smoke](inference/prelaunch/cpu-install.json).

| Check | Result | Exact boundary |
| --- | --- | --- |
| Run-local scientific tests |16 passed | Actual six-layer gate/capture ports, Ph/P2 averaging, accumulation, all lambda weights, uncapped correction and b1 saturation, task-only Adam moments, atomic overflow, order/coverage, serialization |
| Run-local inference tests |3 passed | Paired estimator rejects missing/duplicate/nonfinite timings; five checkpoint keys preserve both lambda1 references and reject site/lambda/budget drift |
| Full bootstrap suite |242 passed | `python -m pytest -q tests` |
| Real14M CPU smoke |6 conditions passed | CPU FP32, T16, MB1, GAS1, one boundary; exact canonical random bytes |
| Reference/development CPU adapter checks |9 models passed | Three trained references +six random development models; native finite full logits, BF16 K050/no-skip installation |
| Frozen identity audit |1399 identities verified |1374 archived source files, validation, three checkpoint/provenance groups |
| Source/transport checks |Passed | Python compilation, three Bash syntax checks, existing complete diagnostic count parsing, sealed reference archive |

CPU checks do not establish production CUDA memory/ETC, CUDA kernel execution,
full-validation numerical qualification or measured latency on the new GPU.
Those checks execute after launch approval and before accepting evidence.

## Live resources and price

Source: [sanitized catalog/account read](prelaunch/live-catalog.json), RunPod MCP
`get_gpu_type` for POD/count6 A100 Secure and POD/count1 RTX PRO6000 Secure,
CUDA floor12.8. Snapshot UTC2026-10-11 13:38:06; refresh immediately before create.
The benchmark Community pool became unavailable, so the proposal uses the
same hardware in Secure Cloud at the higher current rate, within USD30.

| Role / proposed name | Hardware / cloud | Current GPU rate | Hard compute deadline | Container / workspace |
| --- | --- | ---: | --- | --- |
| training-a / run071-training-a-001 |6 A100 SXM80GB, Secure |USD10.74/hour (1.79/card) |2h from creation |50GB /80GB |
| latency / run071-latency-001 |1 RTX PRO6000 Blackwell Server Edition96GB, Secure |USD2.49/hour |3h from creation |50GB /40GB |

The six-card A100 read reports MEDIUM overall availability and LOW at US-MD-1,
EUR-IS-1 and US-KS-2. Prefer the available US-MD-1 placement and allow the
other two, without binding to an existing volume. RTX PRO6000 Secure reports
HIGH overall availability and LOW at the nine data centers enumerated in the
launch definition, including US-MD-1. The CUDA-scoped read includes supporting
hosts; returned host CUDA versions are not the container runtime version.

Image for both Pods:
`runpod/pytorch@sha256:0a360022e8de4375af99430f84e8b38951acc397252163a37ceac7204d01be35`
(tag reference `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`). A fresh
`list_pods` read verifies this exact image on preexisting qa00sm05lmrs7w;
that Pod is only an image reference and is not changed. The image includes
the CUDA12.8 compiler; setup installs the pinned Torch2.11/Transformers5.12.1
environments. Host CUDA floor12.8 is explicit on both create definitions.
Only22/tcp is exposed, SSH starts with the registered account keys (two keys
confirmed); no Jupyter or public application port.

Read back each created Pod before setup: exact GPU type/count, cloud, pinned
image, workspace and hourly price must match this definition. If placement
returns a different shape or higher rate, stop the empty owned Pod and report
the mismatch instead of beginning training.

No new network volume: all inputs/logs/checkpoints live under persistent
`/workspace`. Stop preserves that disk; termination deletes it and therefore
waits for complete local verification. The three unrelated EXITED Pods and two
unrelated network volumes observed in the account read remain outside scope.

## Fit, ETC and maximum cost

The local Windows environment reports no available CUDA device. Its real-model
CPU checks are mechanics only. Local free disk is approximately288GB, enough
for the approximately6.1GB checkpoint/recovery artifact inventory plus bundles
and verification staging.

Workload evidence: Run070 P2/kappa0 sustained median5.895934s/update,
355694.6 input tokens/s on A100 SXM80GB with the same T2048/MB32/GAS32 path;
total condition time4226.19s (70.44min) including final checks. Its preflight
reserved61,400,416,256 bytes on an85,093,777,408-byte GPU, approximately72.2%.
Ph and all new lambdas are not yet production-calibrated; use70--81min as
a training estimate until their own six-boundary preflights refine it.
The measured Run070 production event files are the source, not a GPU FLOPs
projection. Six-worker host contention and the new benchmark GPU remain
calibration uncertainties.

Expected end-to-end completion:100--140min, including provision/setup, the
single pinned cache rebuild, preflights, training, approximately6.1GB retrieval,
verification, pair delivery, nine benchmark processes/diagnostics and teardown.
Overlap setup/training/reference delivery and retrieve completed conditions
promptly. Reference archive:205,332,480 bytes, SHA256
8919ad9389c7109981b28c289ab1c0bf115ce005454bf97f720a2b5b01800e79.
Old training download probes measured6.13--11.64MiB/s; latency relay upload
measured0.47MiB/s. These are historical transfer observations, not guarantees
for the new hosts. Prepare the canonical cache on the Pod to avoid a6GB
workstation upload. Send only each new pair after one reference/source upload.

Maximum GPU compute within creation-time deadlines:

`6*1.79*2 + 2.49*3 = USD28.95`.

[Current RunPod storage pricing](https://docs.runpod.io/pods/pricing) lists
USD.10/GB/month for running container/workspace disks, USD.20/GB/month for
stopped workspace disks, and no ingress/egress fee. Using720hours/month, the
declared full leases cost approximatelyUSD.0736 in running storage; reserve
two further hours of stopped workspace storage, approximatelyUSD.0667.
Estimated full-deadline ceiling with that storage reserve:USD29.0903.
**Proposed maximum incremental total:USD30.** No additional paid Pod, lease
extension or fallback hardware is authorized by this proposal. Provider invoice
buckets may lag teardown; distinguish posted billing from a time-based estimate.

## Transfer inventory and teardown

- Prepared source bundle:223,688,275 bytes, SHA256
  b7f6f7809c80c9110582162be1cf442260be65215282f1a14237648250cbb63b;
  deployment commit28531a9159a6286e93563f6c9dee47dfda887d63. The actual Git
  commit is retained in the bundle; no fabricated deployment commit is used.
  [Canonical cache inventory](prelaunch/cache-inventory.json) passed a fresh
  local byte/hash verification during packaging. This later documentation and
  cache-ledger closeout does not change executable source identities.
- Upload the committed source bundle, its SHA256 receipt and the56.3MB
  untrained random initialization snapshot. Build caches once from pinned HF
  revisions and require the canonical train/validation hashes before any
  production preflight.
- Retain72 model snapshots and18 optimizer/scaler/RNG recovery states, all six
  final models, manifests/resolved configs,712 raw boundary events per condition,
  complete validation/activation/weight/logical/OL1 evidence, preflight results,
  environment/source identities and control logs. Based on Run070's1,015,160,455
  bytes per pressure condition, allow approximately6.1GB before compression.
- Deliver only the new final pair plus its provenance/job manifest to the
  benchmark Pod; approximately112.6MB model bytes per lambda. Verify the
  archive and every sealed reference/model/source/validation input there before
  marking that job ready.
- Retrieve all nine full benchmark results, raw paired samples,338-block
  qualification, complete MMA/activation diagnostics, runtime setup/compile
  logs, source/input identities, physical GPU UUID and transfer receipts.
- Seal each completed worker separately. Verify archive size/SHA256 and every
  member locally, then run the per-attempt scientific verifier. Run the complete
  six-condition verifier and inference reducer after the cohort arrives. Retain
  agreed checkpoints locally; avoid committing model/data/cache/bundle bytes.
- Terminate each created Pod only after its agreed artifacts pass local checks
  and it is no longer needed for transfer. Read back404/removal, disarm that
  scoped guard, and audit Pods/volumes. Leave preexisting resources unchanged.

## Monitoring and warning conditions

Detached process-group pipelines survive SSH disconnects; record PIDs and log
paths. Credential-free on-Pod guards end the workload at its creation deadline;
an independent hidden Windows provider-stop guard stops the recorded Pod at
that deadline and confirms the stopped state, preserving workspace.

Idle wait60s, then one read-only status check. Report active updates/tokens,
current task loss, throughput, refreshed completion estimate, GPU memory and
disk/process health. When ETC is shorter than60s, wait to its projected finish
window. Benchmark updates report stage/coverage and observed qualified-work
throughput once available; a queue waiting for training reports that state.

Warnings: nonfinite loss/geometry, any overflow/skipped boundary, source/input/
capture drift, production median>6.8s/update, peak reserved>90% VRAM, less than
10GB workspace free, no new event for10min, setup consuming the completion/
retrieval reserve, failed kernel compilation/qualification, or refreshed ETC
exceeding its lease. Require20min training retrieval reserve and at least5min
benchmark retrieval reserve; benchmark leaf timeout10min. Preserve failed
attempts/logs. Do not change scientific inputs or extend spend silently.

If a stop backstop fires before retrieval, keep the workspace and report its
continuing storage charge; recover agreed evidence before termination. That
backstop does not count as successful experiment completion.
