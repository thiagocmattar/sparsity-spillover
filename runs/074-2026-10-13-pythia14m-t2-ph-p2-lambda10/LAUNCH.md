# Run074 proposed launch

User explicitly approved the USD25 envelope. Four confirmed14M lambda10 conditions at
kappa0: OL1/L1N crossed with Ph/P2. Training/diagnostics/retention are in README.md.

Launch-time stock refresh: four-A100 shape NONE; two-A100 shape LOW atUSD3.58/hour.
Select the approved two-A100/five-hour fallback, two waves, ETC3-4hours.
The original four-A100 prepared bundle remains historical; the deployment bundle002
records the selected infrastructure, with scientific inputs unchanged.

## Billable definition

Prefer one Secure Pod named run074-training-a-001 with four A100-SXM4-80GB,
USD1.79/card/hour =USD7.16/hour, at most3 running hours from Pod creation.
Live stock is LOW for this count and CUDA>=12.8. An approved infrastructure
fallback is the same one Pod with two A100s atUSD3.58/hour, at most5 hours;
the same four workers execute two waves. Re-read count/stock before creating.
Use only this GPU class; no hardware or scientific-input substitution.

One later Pod named run074-latency-001 with exactly one RTX5090/32GB, preferably
Community atUSD.69/hour (live stock LOW), or Secure atUSD1.19/hour (current
stock NONE) if available at deployment. At most1.5 running hours from creation.
The benchmark starts only when both groups are ready; never hold an idle GPU
while waiting for training. One physical GPU for all six full processes.

Maximum envelope:4-A100 training21.48 +Secure RTX50901.785 +storage allowance.50
=USD23.765. Two-A100 fallback maximum17.90 +1.785 +.50=USD20.185.
Proposed hard total capUSD25, including storage. Actual cost may be lower;
these are duration/rate ceilings, not settled provider invoices.
Stock and prices must be re-read immediately before creation. If no approved
shape is available, wait without creating substitute billable resources.

Both Pods use pinned runpod/pytorch image digest
sha256:0a360022e8de4375af99430f84e8b38951acc397252163a37ceac7204d01be35,
the verified Run071/073 stack: Python3.12,Torch2.11.0+cu128,Transformers5.12.1.
Pin CUDA host floor12.8. Install the same verified vendor wheels/package versions.
50GB container disk; persistent /workspace80GB on training and40GB on latency.
No new network volume: owned Pod storage survives stopping and is transferred
before Pod deletion, preserving placement flexibility. Expose only22/tcp for
authenticated SSH with already registered account keys; no service/Jupyter port.
No API credentials go to either Pod.

## ETC, fit and gate

No local CUDA device is available. Historical matched A100 production boundaries
at lambda5 take5.73-5.89 seconds; one712-update wave is about1.17 hours.
Four-worker GPU peak calibration is57.2GiB per80GB card, with headroom.
Exact lambda10 CUDA memory/timing remains unmeasured before deployment.
Six production preflight boundaries/worker, first warmup excluded from the
five-boundary timing sample; full validation/diagnostics/checkpoint round-trip.
Reject skipped updates, source/cache/initialization/schedule mismatches,
peak reservation>90%, median boundary>8seconds, wrong pressure behavior, or
projected completion exceeding the lease with30minutes reserved for retrieval.

Expected end-to-end ETC2-3hours with four A100s, including setup/cache/preflight,
training, validation/diagnostics/checkpoints, transfer verification and benchmark.
Two-A100 fallback about3-4hours. Stock waiting is unbounded and unbilled.
Historical RTX5090 lambda5 full processes take121-187seconds; six full processes
plus compilation/smokes/diagnostics/retrieval are budgeted at30-60minutes.
Fresh preflights replace historical calibration before production.

## Artifact inventory and closeout

Training: exact configs/source/runtime identities, all train/validation events,
complete activation/weight/logical diagnostics, manifests/metrics/integer counts,
48 model snapshots and12 full resume states, preflight/calibration and closed
setup/cache/pipeline logs. Estimated uncompressed training evidence about4.8GB,
plus four preflight model copies if retained separately. Local pinned caches are
already verified; one canonical6GB cache is rebuilt/verified on the Pod.

Benchmark: five retained reference checkpoints, four new final checkpoints,
immutable kernels/validation/package provenance and sealed jobs; two smokes and
six full result/timing/quality/manifests, complete layer/weight/MMA/SIMT diagnostics,
qualification failures if any, runtime/compilation/queue logs and all transfer
inventories. Reference bundle002 is about318MB; new quartet bundle is expected
about227MB. No dataset/model weights/caches/archives enter Git.

All processes detach and publish bounded progress. Normal user monitoring uses
Start-Sleep -Seconds600 then one read-only snapshot; report step, current task
loss, throughput and refreshed ETC. Check sooner only on projected completion,
stale events>120seconds, nonfinite/overflow/skipped updates, process failure,
disk/memory headroom failure or projected deadline/cost violation.

Workstation provider guards stop only the exact owned Pod id/name at its
deadline and preserve /workspace; remote guards carry no provider credentials.
Never auto-delete checkpoint storage at a timeout. At normal completion, copy
and verify archive/member SHA256 and bytes, run scientific/evidence audits,
delete the training Pod independently of benchmark stock, then delete the
benchmark Pod after its verified retrieval. Re-list Pods/volumes and report
owned-resource absence without modifying foreign resources. An incomplete
run at the envelope boundary requires a separately approved recovery extension.
