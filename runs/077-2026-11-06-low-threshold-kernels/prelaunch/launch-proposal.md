# Concrete Run077 launch proposal

Prepared 6 November 2026. Launch remains pending the repository's separate
confirmation. No cloud resource was created or changed during preparation.

## Scope and decision

Use the twelve retained final checkpoints: Base and T2/Ph at kappa
0, .01, .05, .1 and .5, for both 31M and 70M. Prioritize the first three
thresholds. Preserve their learned functions and compare complete-forward
latency, including conversion and full vocabulary logits. No retraining,
new pruning or claim that a kernel improves checkpoint loss.

Search the fixed 18 projection candidates on training inputs only. Freeze one
policy per model size across thresholds. Measure seven implementations in
three fresh processes per checkpoint, with full 338-block validation and
same-session native Base, efficient Base, and previous-kernel references.
The earlier Run051 result is the stronger 70M comparison, even though the
manuscript frontier used an older implementation.

Positive target: at least 5% faster full forward than the strongest retained
qualified implementation at a low threshold, faster than native Base, and
absolute pooled loss deviation at most .001 from its own native checkpoint.
Sparse benefit additionally requires beating the matched efficient dense
control. Negative results and failed qualification remain in the record.

## Resources, cost and deadline

One RTX5090 32GB, matching the paper's hardware class. The live catalog queried
at 17:16 UTC reported low stock, Community $0.69/GPU-hour and Secure
$1.19/GPU-hour. Prefer available Community; Secure is allowed only within
that stated rate cap. Recheck stock, account balance and price immediately
before creation. Do not substitute another GPU for final evidence.

Use the catalog's `runpod-torch-v280` template, image
`runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, then install the retained
package lock. One GPU, 40GB container disk, 60GB persistent Pod volume at
`/workspace`, SSH only. No new network volume. Existing Pods and volumes
are unrelated and remain untouched.

Planning ETC is 2–4 hours including transfer, compilation, selection,
qualification and diagnostics; this is an estimate, not a measured 5090
runtime. Allow at most eight aggregate billable GPU hours, including setup
and infrastructure retries, and $12 total new-resource spend. At the maximum
GPU rate eight hours cost $9.52. Running 100GB disk for eight hours adds
about $0.11; retaining the stopped 60GB volume for 24 hours adds about $0.40.
These estimates use the published disk rates of $0.10/GB-month running and
$0.20/GB-month stopped; ingress/egress has no provider fee. Source:
https://docs.runpod.io/pods/pricing . Reconfirm rates before launch.

The detached workload stops starting work when less than 25 minutes remain
and kills an overrun child with a 20-minute retrieval reserve. A separately
registered Windows scheduled task stops this exact owned Pod at the absolute
deadline and verifies provider state. The guard was tested against a mock
provider; it depends on this workstation being awake and connected. Verify
the real task's read-back before starting remote work. If setup fails or a
numerical smoke fails, retain the failure and stop rather than spending the
remaining budget on an expanded search.

## Transfer, monitoring and retention

Upload about 2.49GB: twelve inference checkpoints and metadata, complete
validation tokens, 128 training blocks, frozen historical sources, new code,
package lock and hash inventory. The complete training cache and optimizer
states are not needed. The twelve original final checkpoints remain retained
locally. Verify archive and individual file hashes on arrival.

Monitor once per 60 seconds using read-only status and GPU queries. Report
stage/progress, loss and throughput when available, and refreshed ETC.
During compilation these metrics are unavailable and must be labeled so.
Warning conditions: process exit, failed numerical qualification, nonfinite
outputs, insufficient 8GiB final-run GPU headroom, no progress for 10 minutes,
unexpected GPU identity/rate, or approaching the work/budget cutoff.

Retrieve raw timings, qualification and loss, full-validation activation
statistics, support indices/work counters, weight norms, compiler/PTX/LLVM
records, CUPTI traces, selections, logs, failures and runtime/source identities.
Expected output is below 2GB, but transfer the complete agreed artifact set.
Hash-verify the archive and every member locally before deleting the owned
Pod. If the deadline arrives first, stop compute and retain its disk until
retrieval succeeds. Read back deletion and inspect for unintended resources.

Post-hoc coverage includes exact/near-zero counts, RMS/L2, weight norms,
logical projection products, tensor-core padding/work bypass, thresholds and
sites. Gradient conflict and OL1 boundary histories come from retained
training artifacts; inference cannot reconstruct them. No new gradients are
generated. Work bypass is not itself a measured speedup or a direct hardware
MMA instruction counter.

Before launch, confirm whether any additional post-hoc measurements beyond
this retained set are needed. The final checkpoints and cache identities are
already preserved for later inference diagnostics.

See `verification.json` for exact local tests and their scope. Local smoke
measurements are excluded from the final scientific cohort.
