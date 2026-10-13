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

By 16:33:50 UTC both lambda1.5 workers completed 712 successful updates, without
overflow or skipped updates. Their archives and all 124 members were copied and
SHA-verified locally at about 16:46 UTC. Canonical full-validation losses are
5.115077292425393 (Ph) and 5.283594072217772 (P2). All checkpoints and recovery
states remain retained. The matched five-checkpoint lambda1.5 benchmark job
passed 1,415 source/input identities; its 112,742,400-byte bundle has SHA-256
`73ea82bd92cec085600e6a84e6413cfd570079f49a93c16c61ca2275cd09262a`.

The lambda2 pair started fresh attempts `003-20261013-164002-05fd887b` and
`007-20261013-164001-a1c2a5fa`; the 16:44:14 UTC snapshot showed both at 27/712,
365k/357k tokens/sec and zero skipped updates. Lambda5 remains queued.
Completed-worker seal helpers use separate detached processes and preserve
the deployed scientific code/configuration. Normal monitoring still sleeps
600 seconds before each read; no RTX5090 Pod has been provisioned yet.

At 17:53:00 UTC both lambda2 workers had completed 712 successful updates,
without overflow/skips. Their 124 files were retrieved and SHA-verified locally
by about 18:05 UTC; full-validation losses are 5.134059302200227 (Ph) and
5.28838052128899 (P2). The matched five-checkpoint benchmark job passed all
1,415 input/source identities; its 112,742,400-byte bundle has SHA-256
`03781e9e8b63422ea319138b8dfcc59afea69db51aaeff7aa22ec0a49d813705`.

Fresh lambda5 attempts are `004-20261013-175631-cf74cbd1` and
`008-20261013-175631-eafc76db`. At 18:03:24 UTC they were at 59/58 updates,
with throughput 366k/357k tokens/sec and no skipped updates. The 17:53 catalog
read found SECURE RTX5090 availability LOW in EU-RO-1 at USD1.19/hour, CUDA13.2.
This was a read only; stock will be refreshed before provisioning. No benchmark
Pod or new volume has been created.

At 19:05:42 UTC the final lambda5 pair was at Ph708/P2691, with no skipped
updates. System logs then recorded `stop container` at 19:06:07 UTC and
`remove container` at 19:06:08 UTC. Read-back status was EXITED and no runtime
remained. The workstation guard still logged only ARMED for 19:52:12.113 UTC;
it did not request this earlier stop. The system log does not identify the
initiator or directly establish the cause of the stop.

An owned-Pod start request returned HTTP402. A confirming scoped runpodctl2.15
start returned `Your account balance is too low to rent a pod. Please add funds
to your account.` No restart succeeded. The user's funding response is pending.
The original deadline remains armed. Final lambda5 artifact completeness cannot
be assumed; saved model/recovery states must be inspected after access returns.
No recovery source change, scientific retry or benchmark Pod was launched.

The 19:05 catalog read found SECURE RTX5090 LOW in EUR-IS-1, CUDA12.8, at the
approved USD1.19/hour. Funding, rather than that read's stock, blocked further
execution. [Training snapshot](../results/TRAINING-SNAPSHOT-001.md) retains
the six locally verified conditions, full-validation loss and FP16 per-layer
activation statistics; missing latency/MMA cells remain empty. The stopped
training volume continues to incur storage billing until verified rescue and
deletion. Foreign Pods/volumes remain untouched.

The user reported funding complete at about 19:34 UTC; the scoped CLI account
read confirmed a positive balance. MCP start returned HTTP400, and the scoped
CLI start explained that the original host has insufficient free GPUs. No
restart succeeded. The previous funding blocker has therefore been resolved;
the current blocker is host resource availability.

The published GraphQL `PodResumeInput` was used for the owned Pod's documented
zero-GPU recovery path. At 19:38:57 UTC, `gpuCount=0, syncMachine=true` still
returned the insufficient-GPU error. At 19:39:26 UTC, explicitly setting
`computeType=CPU, gpuCount=0` returned `MACHINE_INSUFFICIENT_RESOURCES` with
insufficient host memory. Both exact requests and sanitized responses are
retained in `zero-gpu-rescue-001.json` and `zero-gpu-rescue-002.json`.
No storage or scientific input was modified. The current REST-v2 action schema
offers only start/stop/restart/terminate; it exposes no CPU-only recovery or
migration parameters. GraphQL introspection is disabled by the provider.

Browser inventory failed because the computer-use browser bridge could not
start its app server (missing executable path). The user was asked to try
"Start with CPUs only" for this exact retained Pod in the console. No browser
action, new Pod, GPU-class fallback, recovery training, or deadline extension
was performed. The original 19:52:12.113 UTC stop guard remains armed.
The fresh SECURE RTX5090/CUDA>=12.8 catalog read reported NONE at USD1.19/hour;
the benchmark stage remains pending without paid GPU idle time.

At 19:41:48 UTC the user selected GPU migration in the console and confirmed
automatic migration in chat. Migration `cmv737dau005m6kna8wdmk77i` maps source
`u2rf7ly40mkbt5` to `pyf3hlqp2x59wa`, named `run073-training-a-001-migration`,
with the same two A100-SXM4-80GB GPUs and USD3.58/hour. The source is locked
during transfer. The displayed percentage/ETA changes across transferred files.

The replacement guard is ARMED for 20:27:53.163 UTC. Remaining running allowance
is 2,765.113 seconds: 6.5h minus the original creation-to-stop interval
(13:22:12.113 to 19:06:07 UTC). Replacement migration time counts against it.
Stopped time is excluded from GPU time; the original creation-based lease is
retained as history. This follows the user's requested continuation at the same
allocation/rate within the aggregate GPU-hour and USD30 ceilings. The old local
guard was retired only after the replacement logged ARMED; neither Pod was
mutated. The replacement lease is `lease-training-migration-002.json`.

Four continuation fidelity/scope tests and 242 bootstrap tests passed while
migration ran. A real14M CPU checkpoint restoration preserved parameters,
AdamW moments and scaler exactly without an update. Recovery creates separate
attempts and retains original interrupted attempts and discarded suffix traces.
No CUDA recovery is launched yet; lambda5 saved state remains uninspected.


## Approved migration recovery and RTX startup

Migration completed. Inspection found complete Ph712 and P2512 states. The
user explicitly approved the extension through21:11:48.050 UTC within USD30.
Provider guard47400 was armed before retiring prior target guard56696. Ph
completed in attempt104-20261013-201252-e2fe5ece, then archive/all120 members
were locally verified; full FP16 validation loss5.211214034515019. P2 resumed
in attempt108-20261013-202248-cc4611b3 on visible GPU1 from512. At20:23:53 UTC
it reached516/712, task loss5.455364346504211 and357782 tokens/s, predicting
about19min remaining training plus diagnostics/sealing/retrieval. Original
suffixes and all checkpoint bytes remain retained.

Fresh Secure stock allowed RTX5090 tq17sqgmmc6vc1 in EUR-NO-1 atUSD1.19/h.
Created20:22:44.693 UTC, guard59988 armed through23:22:44.693 UTC. The543MB
reference archive was uploaded/hash-verified; a default-SFTP transfer slowdown
was resolved by using the existing training transport's larger window/socket
buffer. The interrupted local upload was resumed by byte offset and final SHA
verification; no remote benchmark process had started, and frozen source/input
bytes were unchanged. Setup is detached; the next check uses a300sec startup
completion window, then normal status checks use600sec.


At20:45:09 UTC both selected lambda5 attempts were complete. P2 final training
loss5.390848696231842,358049 tokens/s; full FP16 validation loss5.333952680847348.
Eight selected attempts/103 retained origin files passed the unchanged scientific
verifier and prefix/inventory checks. Ph120+P2115+prior372+control45 archive
members are locally verified;119 model and29 recovery states retained. Both
training Pods were deleted/read-back absent at about20:48 UTC, then their local
guard was retired. Control sealing002/003 failures are retained;004 succeeded.
Complete FP16 activation/FP32 weight tables passed independent byte/SHA, pooling
and tensor-coverage audits. RTX5090 completed three lambda1 processes, all
qualified, and startedlambda1.5 first full process at20:45. Remaining benchmark
ETC at that read was about30min plus verification. The lambda5 job/bundle is
ready locally; upload waits until the benchmark queue requests that group,
avoiding transfer during timing. Next scheduled read is20:55:09 UTC.


Final queue completed all twelve processes with exit0. All60 checkpoint/process
checks per implementation passed;146 archive members and three control files
verified locally. Full source/input/GPU/qualification/timing and table audits
passed, including20 checkpoint/120 layer/1520 weight rows. The final RTX5090
Pod was deleted/read-back absent at about21:15 UTC and its local guard retired.
Foreign stopped Pods/two volumes unchanged. GPU duration/rate estimate25.56687
plus storage allowance.20961 totalsUSD25.77648; posted billing remains incomplete.
Ph1.5 loss5.115077, .635748ms versus strongest qualified same-session Base
.714853ms. All119 model/29 recovery checkpoints retained locally.
