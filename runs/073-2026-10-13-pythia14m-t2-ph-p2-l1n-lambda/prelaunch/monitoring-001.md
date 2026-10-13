# Run073 monitoring and connection record

All eight exact CUDA preflights passed before fresh training began. Median
boundaries were 5.7378–5.7401 seconds for Ph and 5.8770–5.8898 seconds for P2,
with peak reserved memory 61,400,416,256 bytes in each condition. These are
non-evidence preflight measurements, not final training/quality results.

The first training workers waited on Git status while refreshing an index with
42,826 entries on the shared filesystem. No source, scientific input or Git
index configuration was changed. Fresh attempts are `001-20261013-140456-6c4bf415`
(Ph lambda1) and `005-20261013-140458-033ab63b` (P2 lambda1).

At about 14:20 UTC, direct SSH reset and then timed out. Provider state remained
RUNNING with both GPUs active; system logs showed no restart event. The
provider-reported basic SSH proxy restored read-only monitoring at 14:25 UTC.
At 14:26:41 UTC the unchanged workers were at 209/203 updates, with losses
5.648/5.815 and throughput 365k/356k input tokens/sec; no skipped update was
reported. The connection issue did not require a Pod restart or training retry.
Its underlying network cause is unresolved. Proxy routing/host-key receipts
remain local and are excluded from staged evidence.

`monitor-proxy-001.py` scopes the target to the approved lease and registered
key, uses the verified provider host key, bounds its shell lifetime and runs
only `status-training-light-001.sh`. This helper reads manifests/events using
standard-library Python, avoiding repeated imports of the training environment.
The scientific/deployment source identity remains unchanged.

The user explicitly requested longer `-Seconds` sleeps at about 14:54 UTC.
Normal local monitoring now uses `Start-Sleep -Seconds 600` before one
read-only snapshot. Completion windows and the launch's warning conditions
can shorten the interval. The creation-based cost/deadline guards remain armed.
