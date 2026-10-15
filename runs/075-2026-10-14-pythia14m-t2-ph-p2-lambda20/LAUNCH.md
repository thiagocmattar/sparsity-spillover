# Run075 approved launch definition

The user confirmed the four-condition lambda20/kappa0 design and prior
diagnostics, then explicitly approved theUSD22 launch. Training Pod
`niztzucl7pbavv` is owned by this run; its five-hour scheduled stop is armed.
The immutable source bundle deploys commit`d878e241`; subsequent records append
approval/resource/measurement evidence without changing scientific inputs.

## Execution and current catalog

The [latest RunPod catalog read](prelaunch/catalog-002.json) reports two Secure
A100-SXM4-80GB GPUs atUSD1.79/GPU/hour, LOW availability in US-KS-2 and US-MD-1.
Use one Pod `run075-training-a-001`, two GPUs, USD3.58/hour, one condition per GPU:
Ph OL1/L1N together, then P2 OL1/L1N together. No distributed gradients.
The four-GPU read has no data-center expansion; it is not a confirmed placement.

Secure RTX5090 reports LOW availability, host CUDA13.0, USD1.19/hour; the earlier
Community read reports NONE atUSD.69/hour. Prefer immediately available Secure stock for
`run075-latency-001`; Community is allowed when available. Re-read price and
stock immediately before creation. No substitution for the matched RTX5090
benchmark. Waiting for stock creates no owned running Pod.

Both stages use image
`runpod/pytorch@sha256:0a360022e8de4375af99430f84e8b38951acc397252163a37ceac7204d01be35`,
host CUDA floor12.8, pinned Python3.12/Torch2.11.0+cu128/Transformers5.12.1.
SSH only, TCP22; no Jupyter/application ports. Training has50GB container disk
and80GB persistent Pod volume at/workspace. Benchmark has50GB container disk
and40GB Pod volume. No new network volume is required; foreign resources remain
unchanged. Pod volumes survive stop/restart and are deleted with their Pods.

## ETC and billable envelope

[Historical matched lambda10 calibration](prelaunch/calibration-history-001.json):
five post-warmup boundaries per condition, medians5.7383–5.8841s; two training
waves sum to2.2995h before setup, cache rebuild, preflight, validation,
diagnostics/checkpointing and retrieval. Preflight peak61,400,416,256bytes out
of85,093,777,408bytes (72.2%). Lambda20 has not yet been calibrated on CUDA.

Expected full ETC **3.5–4.5 hours**, excluding GPU-stock wait. Maximum:

| Stage | Rate | Maximum from Pod creation | Compute ceiling |
|---|---:|---:|---:|
| Training, two A100s | USD3.58/hour | 5hours | USD17.90 |
| Benchmark, one RTX5090 | <=USD1.19/hour | 1.5hours | USD1.785 |
| Storage allowance | | | USD.50 |
| Conservative planned envelope | | | USD20.185 |

Requested total cap **USD22**; remainingUSD1.815 is reserve, not permission for
unplanned scientific changes or recovery beyond the declared stage deadlines.
No second training Pod or GPU shape is included. The bounds include setup and
transfer time, not only training. Stop deadlines preserve storage; an incomplete
transfer/run requires a separately approved extension before further compute.

The local environment has CPU Torch and no available CUDA device. Real14M CPU
smokes verify mechanics atT16/B1 but cannot establish full-workload GPU fit/ETC.
The fresh cloud preflight runs six complete FP16 MB32/GAS32/T2048 boundaries for
each method/recipe, first warmup excluded, full338-block validation, diagnostics,
checkpoint round-trip, initial/schedule/cache/source/runtime identities and
headroom. All four must pass before any scientific training. Nonfinite values,
overflow/skipped updates or failure of the approved preflight thresholds stop
the phase; scientific inputs are not adjusted automatically.

## Files, verification and transfer

Training scripts/config reuse the unchanged executed OL1/L1N boundaries and
full-validation primitives. `08_pipeline.sh` enforces the four-preflight barrier
then two waves. `09_local_smoke.py`, `test_run075.py` and the full bootstrap
suite passed. Frozen benchmark scripts/config prepare lambda10 references,
lambda20 final models and Base with complete identity/qualification checks.
See [TESTS.md](TESTS.md) for exact scope and limitations.

Before deployment, commit the closed implementation and create/hash-verify its
source bundle. Transfer the source commit, random step-zero snapshot, pinned
wheel inventory and training/cache contracts. The cloud rebuilds pinned MiniPile
and requires canonical cache hashes before preflight. Development/test weights,
datasets, caches, archives and credentials are not committed.

Retain/retrieve48 model snapshots,12 full resume states, four manifests/configs,
events, final metrics, validation and all agreed diagnostics, model checkpoint
metadata, closed per-attempt SHA256/byte inventories, four preflight captures and
terminal control/setup/training logs. Copy closed preflight captures before raw
retrieval. `24_retrieve_raw.py` streams each completed condition directly over SSH
and verifies every file against the trainer inventory. Run `03_verify.py` locally
before training-Pod deletion. Small control logs use `15_transfer.py`.

Benchmark input inventory contains four retained lambda10 models and Base,
complete validation tokens and1374 frozen source files;1415 identities verified.
Upload the four locally verified lambda20 final models after training. Benchmark
retains six full processes and two excluded smokes, all338-block numerical
captures, paired timings, h/z per-layer exact/near-zero/RMS/L2/MMA/SIMT, weight
norms, process memory, source/checkpoint/cache/runtime/GPU identities and closed
control logs. Verify archive/member hashes and full evidence before Pod deletion.

Transport entry point: use `27_latency_transport.py` for `prepare` and `push-job`
with tokens10/20. It reuses the unchanged17 transport functions and corrects a
legacy CLI restriction; [infrastructure note](prelaunch/INFRASTRUCTURE-NOTE-001.md).
The training source identity and frozen benchmark implementation remain intact.

## Monitoring, deadline and teardown

Normal read-only status checks use600-second PowerShell sleeps, shortened only
near projected completion or a declared warning. Report update/tokens, current
loss, throughput, refreshed ETC, memory/utilization, disk and stale events.
Warnings: stale events>=10minutes; nonfinite values; skipped update; OOM;
failed qualification/identity/transfer; or projected deadline/cost violation.

For each exact owned Pod, arm `13_local_stop_guard.ps1` immediately after creation
with the deadline measured from provider creation time. Verify scheduled action,
trigger, Pod ID/name and task readiness before deployment. Independent Task
Scheduler executes `14_stop_owned.ps1`, retries provider stop and reads back
stopped state; WakeToRun/StartWhenAvailable enabled. The production stop script
passed an independent scheduled local mock test; it requires the workstation
logged on/available. The remote guard carries no provider credentials and kills
workloads only; it cannot stop billing. Preserve volumes at a timeout.

On normal completion, retrieve/hash/scientific-verify every agreed artifact,
delete the training Pod independently of benchmark readiness, then benchmark and
delete its Pod after evidence retrieval. Retire only the exact owned scheduled
tasks. Re-list Pods/volumes and record absence of owned resources; never remove
the foreign stopped Pods/volumes. Posted billing can lag: record duration/rate
estimate separately, refresh posted billing and identify the superseding total.
