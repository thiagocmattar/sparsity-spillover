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

Direct SSH was reachable again at 15:15 UTC. Both lambda1 workers completed
712 successful updates. Their separate archives and all 62 files per worker
were copied and SHA-verified locally, including 12 model snapshots and three
optimizer/scaler recovery states each. Canonical full-validation loss was
5.117598355874508 (Ph) and 5.295484638778416 (P2). Their five-checkpoint benchmark
job was sealed after both local scientific verifiers passed; its bundle contains
112,732,160 bytes, SHA-256 `fedaae4af35a1db7cafe6fe8f8d17676285dbaca41447b43fc8d898b3810e543`.
No latency result exists yet.

The 16:09 UTC scheduled proxy monitor received scoped CLI identity without an
`ssh_key` field. A fresh API/CLI read restored complete metadata, and the proxy
retry confirmed uninterrupted training at 16:10:38 UTC (Ph/P2 lambda1.5 steps
504/492, zero skipped updates). Provider `startedAt` remained 13:22:12 UTC.
