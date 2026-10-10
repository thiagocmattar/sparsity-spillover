# Run070 launch proposal

Status: design approved; launch approval pending. No cloud resources were created.
The approved scientific contract is in [README.md](README.md) and
[config.yaml](config.yaml). Approval is explicit user confirmation, not a config flag.

## Implemented behavior and checks

Ten fresh T2 conditions, P0/P2 at0/.01/.05/.1/.5, preserve the confirmed
initialization, data order,712 updates, optimizer, FP16 recipe, full validation,
gradient diagnostics and all model/recovery checkpoints. P0 is task-only
AdamW; P2 uses exact h/z OL1. Any skipped scientific update fails immediately
after its event is durably logged. Two independent Pod pipelines run8/2 workers.
Each production preflight measures six complete updates, retaining five after
warmup, complete validation/diagnostics and checkpoint roundtrip. Production
starts only after this Pod's workers pass memory, identity, numerical and ETC
checks. Require at least twenty minutes for retrieval within its lease.

One separate RTX5090 consumes scientifically/hash-verified threshold pairs
sequentially. It runs an8-block numerical smoke, then three fresh paired full
processes per threshold, including matched Ph and Base references. The exact
native eager/graph, K050 and h/z-only no-skip contracts are in the README.
Failed qualification or insufficient memory headroom prevents accepted timing.

Passed local checks:

- 18 focused tests:16 scientific cases and2 paired-timing estimand/coverage tests.
- 242 full bootstrap tests.
- Real14M FP32 CPU mechanics for all ten conditions, T16/MB1/GAS1, including
  approved random initialization hashes and finite optimizer boundaries.
- Six retained reference native CPU forwards plus ten untrained real14M
  forwards; BF16 K050 and h/z-only no-skip installations on all16 models.
- Python AST, all three shell scripts and PowerShell stop-guard syntax.
- All1423 frozen kernel/reference/input identities; six references exactly
  match the approved initial-parameter and data-order hashes.

These are CPU/source/mechanics checks. CUDA FP16 MB32/GAS32/T2048 memory/ETC
and complete RTX5090 numerical/latency qualification remain unknown until
the approved cloud preflights. No local test is presented as a GPU benchmark.

## Resource definition and live quote

Source: [live catalog/inventory](prelaunch/live-catalog-final.json), RunPod MCP
`get_gpu_type` for POD with CUDA floor12.8,8/2 H100s and1 RTX5090.

| Role/name | Cloud | GPUs | Live GPU hourly rate | Maximum lease | Disk / workspace |
|---|---|---|---:|---:|---|
| training-a / run070-training-a-001 | Secure |8 H100 SXM80GB |USD31.92/h |2h from creation |50GB /80GB |
| training-b / run070-training-b-001 | Secure |2 H100 SXM80GB |USD7.98/h |2h from creation |50GB /80GB |
| latency / run070-latency-001 | Community |1 RTX5090 32GB |USD.69/h |3h from creation |50GB /40GB |

H100 is USD3.99/GPU-hour. The8-card read has LOW availability in EUR-NO-2;
the2-card read has HIGH aggregate availability across its listed data centers.
Use EUR-NO-2 for training-a and another listed placement for training-b to
avoid competing for the same8-card host. RTX5090 Community availability is
LOW. Its read does not identify a data center; use flexible placement with
direct SSH and a public IP. Refresh price/stock before creation. Do not exceed
the quoted GPU rates or create replacement/additional Pods without recording
a concrete revised launch definition within the approved envelope.

Pinned image for all three:
`runpod/pytorch@sha256:0a360022e8de4375af99430f84e8b38951acc397252163a37ceac7204d01be35`.
Host CUDA>=12.8; pinned Python3.12, Torch2.11.0+cu128, Transformers5.12.1,
NumPy2.5.0 and the declared dependencies. Only22/tcp is exposed for batch-job
SSH; no application service, endpoint or network volume is created. Register/
verify the existing SSH public key before creation; credentials stay local.
Use the verified CLI2.14.0 for SSH and the current MCP schemas for lifecycle.
The CLI's self-update announced2.15.0 but did not leave its indicated download;
no infrastructure operation relies on that absent binary.

Current inventory has three pre-existing EXITED Pods and two network volumes.
They are outside this conversation's ownership and are not used or modified:
kykdwoonqs0z9s,mtd2dlb7w1mslf,qa00sm05lmrs7w;
volumes9luykg5yc3,mja1prpve4. This proposal adds only the three named Pods.

## Fit and ETC

Local GPU is an RTX5070 Ti Laptop with12,227MiB. The matched Run058 preflights
reserved61,412,999,168 bytes (57.20GiB) on H100s with85,017,493,504 bytes
capacity (79.18GiB), so production does not fit locally. Local CPU checks are
appropriate for implementation mechanics, not this training workload.

Run058 P2's two representative medians are3.471902/3.476091 seconds/update,
five timed updates per threshold after warmup. Individual timed boundaries
range3.467538--3.485784s. Full validation took.409906/.417990s; activation and
logical diagnostics took1.883071--1.928863s and6.703704--6.755884s; model
serialization took.087585--.108078s. 712 updates project41.20--41.25 minutes
of training per P2 worker. P0 and the other thresholds are unmeasured here;
use the same conservative planning rate until their actual preflights.
Eight-way host/storage contention also remains to be measured.

Expected end-to-end ETC:100--150 minutes, including provisioning/setup,
parallel cache/source upload, simultaneous training, ten-condition retrieval,
paired RTX5090 qualification/timing, local hash/scientific verification and
report/PDF QA. Training Pods are expected to live about65--90 minutes;
the separate latency Pod overlaps setup/training and is expected to finish
in about90--150 minutes. Run059 warm two-checkpoint leaves took99--168s;
this run has additional references and controls, so plan150--270s per leaf
plus cold setup/precompilation and five excluded smokes. These expanded-leaf
times are estimates, not measurements. Calibrate and refresh ETC at runtime.

Existing verified caches eliminate fresh tokenization. Upload the immutable
5.97GB training cache and metadata to each training Pod, verifying SHA256 at
each destination; keep random-read cache access on fast local storage where
the actual placement requires it, retaining a persistent original. Copy the
56MB step-zero replay separately. The current frozen inference reference
bundle is approximately374MB. All sources/caches/logs/checkpoints persist
under/workspace; runtime/compiler/source acceleration copies may live under/tmp.

## Billable envelope

Ten H100s totalUSD39.90/hour; with RTX5090, peak GPU rateUSD40.59/hour.
Creation-time ceilings give maximum GPU cost:
`10 * 3.99 * 2 + .69 * 3 = USD81.87`.

Official [Pod pricing](https://docs.runpod.io/pods/pricing) quotes running
container/workspace storage atUSD.10/GB/month, stopped workspace atUSD.20,
and no ingress/egress fees. Using a stated30-day/720-hour month, the declared
running disks cost aboutUSD.11 over their full leases; two additional hours
of stopped200GB workspace would add aboutUSD.11. Storage billing conventions
and posted GPU buckets are reconciled from the final ledger rather than
treating this estimate as an invoice.

Expected total:approximatelyUSD45--65, conditional on normal setup/transfer.
Proposed aggregate ceiling:USD100, covering preflights, training, benchmarking,
storage and retrieval. No unbounded retry or alternative-GPU spending is
authorized by this proposal. H100 is selected using measured matched workload
evidence and current10-worker capacity; there is no measured evidence here
that a more expensive GPU would shorten this exact workload's total ETC.

Each lease gets an identity-scoped hidden workstation provider-stop guard
and a credential-free remote workload deadline. Stop preserves workspace for
retrieval; do not automatically delete unretrieved evidence. The creation-time
deadline is2h for each training Pod and3h for latency. Primary cleanup occurs
earlier immediately after local verification, followed by a resource audit.
If a backstop fires, report retained storage and its continuing cost, retrieve
and verify the available evidence, then perform explicit scoped deletion.

## Transfer and monitoring

Return all120 model checkpoints and30 recovery states, final full-validation
activation/weight/logical diagnostics, every optimizer-boundary event,
manifests/configs, complete preflight records, terminal control/setup/worker
logs and package/environment identities. Run058 implies about10.15GB of
training payload for ten conditions, excluding disposable preflight model
files. Return every latency smoke/scientific result, raw input/pass timing,
numerical check/failure example, diagnostic, runtime/source/input identity and
terminal log. Produce inventories with byte counts and SHA256; verify archives
and every member locally, then run the scientific verifier before deleting
the associated Pod. Preserve the original run and reference artifacts.

Monitor every60 seconds with a bounded idle wait and one read-only check.
Report each active condition's step/tokens, current task/validation loss,
throughput, refreshed ETC, GPU memory/utilization, disk and process health.
Latency reports include stage/process progress, current quality/error and
measured full-forward throughput once available. Use actual preflight times
for validation/diagnostic/checkpoint/retrieval overhead, not training time alone.
Check at projected completion if sooner than the normal interval.

Warnings: nonfinite loss/gradient/output, any skipped optimizer boundary,
numerical qualification failure, OOM or >90% reserved VRAM, <10GB free
workspace, preflight median>6.8s/update, ETC exceeding the lease with its
retrieval reserve, or stale training progress>10min. During compilation,
inspect compiler activity before declaring a stale scientific process.
Latency leaves have600-second timeouts and reserve300s for retrieval; warm
leaf timing/coverage is fixed and is not tuned after results are seen.

## Approval requested

Approve the three-Pod definition above,100--150-minute projected ETC,
creation-time2h/3h backstops,USD100 aggregate ceiling, confirmed artifact
inventory, monitoring and verified teardown. This is the repository-required
launch confirmation; the earlier confirmation approved design/implementation.
