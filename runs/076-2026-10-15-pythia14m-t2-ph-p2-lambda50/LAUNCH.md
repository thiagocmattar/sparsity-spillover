# Run076 approved launch definition

The user confirmed the lambda50 design/diagnostics and explicitly approved the
USD22 launch. See prelaunch/approval-001.json. Fresh catalog-003 supersedes002:
two-A100 stock remains LOW at the approved rate; Community RTX5090 is now NONE.
Recheck both RTX5090 tiers when training artifacts are verified locally.

## Resources and live catalog

The [latest RunPod MCP get_gpu_type reads](prelaunch/catalog-002.json), with POD
availability and CUDA floor12.8, report Secure two-A100 stock LOW in US-KS-2/US-MD-1,
USD1.79 per GPU/hour. Use one `run076-training-a-001` Pod with two
A100-SXM4-80GB GPUs atUSD3.58/hour. One independent condition per GPU: Ph OL1/L1N
together, then P2 OL1/L1N. No distributed gradient aggregation or second Pod.

Community RTX5090 stock is LOW atUSD.69/hour, available host CUDA13.0, without a
data-center expansion. Secure stock is NONE atUSD1.19/hour, superseding the
earlier LOW result. Use `run076-latency-001`, one RTX5090: prefer available
Community stock; Secure is allowed at<=USD1.19/hour if availability changes.
Re-read current stock/rate immediately before creation; provider selects an
available Community location, or use a freshly confirmed Secure data center.
No GPU substitution. Stock wait does not retain an owned running Pod.

Both use pinned image
`runpod/pytorch@sha256:0a360022e8de4375af99430f84e8b38951acc397252163a37ceac7204d01be35`,
host CUDA floor12.8, pinned Python3.12/Torch2.11.0+cu128/Transformers5.12.1.
Only TCP22/SSH; no Jupyter. Training:50GB container disk,80GB persistent Pod
volume mounted/workspace. Benchmark:50GB container disk,40GB Pod volume.
No network volume creation or foreign-resource changes. Existing inventory:
three unrelated stopped Pods and two unrelated retained network volumes.

## ETC and cost ceiling

Historical lambda20 calibration has five post-warmup boundaries per condition,
medians5.7500–5.9075s; two training waves total2.309h before setup/cache rebuild,
preflight, validation/diagnostics/checkpoints and retrieval. Peak reserved
61,400,416,256/85,093,777,408bytes,72.2%. Run075 completed end-to-end in about3.4h.
These are historical evidence, not measured lambda50 performance.

Expected full ETC **3.5–4.5hours**, excluding stock wait. Proposed maximum:

| Stage | Rate | Maximum from provider creation | Compute ceiling |
| --- | ---: | ---: | ---: |
| Two A100s | USD3.58/hour | 5hours | USD17.90 |
| One RTX5090 | <=USD1.19/hour | 1.5hours | USD1.785 |
| Storage allowance | | | USD.50 |
| Planned envelope | | | USD20.185 |

Requested total cap **USD22**; reserveUSD1.815 does not authorize additional
resources, scientific changes or time beyond these stage deadlines. Includes
setup and transfer, not just training. No paid retry beyond the approved shape/
stage envelope without explicit approval. At a deadline, stop compute while
preserving the volume; unresolved recovery/storage is reported for approval.

Local Torch is CPU-only. CPU checks establish mechanics, not GPU fit. After
launch, all four production CUDA preflights must pass before scientific training:
six complete FP16 MB32/GAS32/T2048 boundaries each, first excluded as warmup;
all338-block validation, diagnostics/checkpoint round-trip, no overflow/skips,
source/runtime/cache/initialization/order identity and memory headroom. Maximum
preflight45minutes, post-warmup median<=8s; project the complete remaining work
against the5hour lease with1800s retrieval reserve. Failures stop the phase.

## Transfer and independent deadlines

Deploy a committed/hash-verified source bundle, retained random step-zero model,
public pinned wheel inventory and cache contracts. Rebuild pinned MiniPile on
the Pod, require canonical token hashes, then use fast local storage. Training
source bundle is approximately240MB and step-zero model56MB; exact receipts
are generated before launch. No dataset/weights/credentials enter Git.
Use deployment source tag002 and benchmark reference bundle`references-002`;
the lambda20 job uses`lambda-20-001`. These supersede the initial preparation
bundles after the catalog refresh; no scientific input changed.

Retain and retrieve48 models,12 complete resume states, all four configs,
manifests/events/metrics, validation and agreed diagnostics, checkpoint metadata,
closed SHA256/byte inventories, four CUDA preflight captures and terminal control
logs. Historical inventory is62 files/~1GB per condition; exact closed manifests
govern retrieval.24 streams each completed condition with per-file SHA checking;
copy preflight captures first, then run03_verify locally before deleting training
compute. Transfer independently completed conditions promptly.

Benchmark references comprise four retained lambda20 finals and Base, full
validation tokens and1374 frozen source files. Upload a verified reference bundle
and then four locally verified lambda50 final models (~225MB). Keep six complete
processes/two excluded smokes, all-block numerical captures, paired latency,
per-layer sparsity/MMA/SIMT, native weights, memory and source/input/runtime/GPU
identities. Verify archive/member hashes and full evidence before Pod deletion.

For each exact created Pod, arm13_local_stop_guard.ps1 immediately, using
provider-createdAt plus5hours/1.5hours. Windows Task Scheduler runs14_stop_owned
independently of Codex, confirms exact Pod ID/name and reads back stopped status.
If arming fails, stop the owned Pod immediately. Local mock probe passed using
the production scripts. This is independent of Codex process lifetime but
requires this workstation logged on/available; WakeToRun/StartWhenAvailable and
retries are enabled. The credential-free remote guard kills workloads only.

## Monitoring and completion

Use600-second PowerShell sleeps then one read-only status check, shortened near
projected completion or a declared warning. Report step/tokens, loss, throughput,
refreshed ETC, GPU memory/utilization, disk and guard state. Warnings: stale
events>=10minutes; nonfinite loss/gradients; skipped update; OOM; identity or
transfer failure; qualification failure; projected cost/deadline violation.
Numerical benchmark failures remain retained evidence, not tolerance changes.

After verified transfer, delete each owned Pod, confirm absence with list_pods,
retire its guard, and reconcile account resources without touching foreign
ones. Capture scoped posted billing and duration-based estimates separately;
billing can lag deletion. Report retained resources and any continuing cost.
