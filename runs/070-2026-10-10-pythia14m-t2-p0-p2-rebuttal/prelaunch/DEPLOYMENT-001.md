# Authorized A100 deployment, attempt 001

The user's "Go with A100" approved the reviewed launch after design confirmation
and implementation review. Deployment commit: `682c29d2f0c397e9a3c9fcd1575529a7f1a2b033`.
Scientific source and inference source identities stay frozen during execution.

| Role | Pod ID | Device allocation | GPU rate | Created UTC | Creation-time deadline UTC |
|---|---|---|---:|---|---|
| training-a | z36znox954ruyj | 8 A100 SXM 80GB, US-MD-1 Secure | $14.32/h | 2026-10-10 23:45:38 | 2026-10-11 01:45:38 |
| training-b | x03uhorpx3aabs | 2 A100 SXM 80GB, EUR-IS-1 Secure | $3.58/h | 2026-10-10 23:45:53 | 2026-10-11 01:45:53 |
| latency | orb76zgc2j5w67 | 1 RTX5090, Community | $0.69/h | 2026-10-10 23:46:13 | 2026-10-11 02:46:13 |

Read-back identities and prices are in the three lease JSON records. GPU billing
at all creation-time limits is $37.87; storage/transfer remain within the
previously approved $100 total ceiling. Provider stop guards are armed on the
workstation, with credential-free process guards on the Pods. Workspace disks
are retained on stop; termination follows local scientific and hash verification.
No network volume or preexisting account resource was changed.

The first eight conditions occupy training-a. P0/P2 at kappa 0.5 occupy
training-b. All ten are independent GPU workers; no data-parallel scaling or
scientific batch change was introduced. Production preflights precede fresh
training on each Pod. Full snapshots are retained under `monitoring/`.

## Transfer infrastructure retries

The original direct workstation-to-latency SFTP transfer was approximately
0.055 MiB/s. A larger SFTP window and a raw SSH stream remained slow. Scoped
local upload processes were stopped, preserving the immutable partial archive.
No scientific leaf had started. Local disk speed was verified separately.

`latency-upload-relay-001.py` resumed reference archive 003 through the already
owned training-a SSH connection, approximately 0.470 MiB/s, and verified its
SHA256 before canonical inference setup. SSH credentials remain local; the
relay opens no new public port. A pinned environment prefetch in a separate
temporary venv shares the canonical UV download cache without changing the
runtime environment definition.

An 8 MiB hash-verified temporary probe through training-b measured 0.260 MiB/s;
the probe was removed. The faster training-a route is retained for checkpoint
delivery. `push-latency-delta.py` sends only each new P0/P2 pair and its frozen
provenance/job manifest, verifies the archive remotely, preserves already
installed files during extraction, and verifies every job input before marking
it ready. Frozen source kernels, retained Ph/Base references and validation data
are not retransmitted. This changes transport only.

Terminal retrieval, numerical qualification, actual billing and teardown will
be recorded after completion; this document is not a completion claim.

## Startup and package mirror retry

Training-b's two fresh workers spent approximately three minutes in Git's
repository-state scan on the pod filesystem after their successful preflights.
They subsequently started normally without a runtime source change. Verified
16 MiB download prefixes measured 11.64 MiB/s for training-a and 6.13 MiB/s for
training-b; these refine the transfer estimate, rather than guarantee it.

The latency pod's PyPI package downloads were too slow to rely on for prompt
setup. `inspect-wheel-mirrors.py` compared each large GPU dependency's PyPI
wheel digest to the official vendor links listed on PyTorch's CUDA128 index.
All fifteen NVIDIA wheels matched exactly. Triton's vendor wheel digest
differed and that mirror was excluded. An 8 MiB NVIDIA probe measured 1.80
MiB/s including request startup.

Before any scientific latency attempt, `retry-latency-setup-001.py` stopped
only the unfinished canonical package-installer PID after checking its scoped
command and process ancestry. The original setup log is preserved. The retry
keeps the same provider/process deadlines and uses an infrastructure shell
under the control directory; frozen inference source files are not edited.
`latency-vendor-download-001.py` downloaded and independently SHA256-verified
all fifteen byte-identical wheels in approximately 37 seconds, then installed
them from a local wheel directory using their normal name/version requirements.
The original pinned requirements installer supplies the remaining packages.
Before precompilation, the retry requires an exact 58-line environment freeze
match and independently checks all installed versions. Canonical source/input
verification, kernel compilation and the fixed queue then execute as reviewed.
The full mirror inventory and retry scripts are retained alongside this record.

## Filesystem and executable-path retries

After the exact package freeze was verified, setup found that the inference
folder needed the repository depth expected by frozen source-resolution code.
Before any scientific latency leaf, infrastructure retry 002 moved the folder
into that layout and retained the original shallow path as a symlink. All
fourteen frozen root-file digests were checked unchanged. The original setup
logs and environment records are retained.

Retry 003 then supplied the pinned venv bin directory on PATH so PyTorch's
extension builder could find the already installed Ninja executable. No kernel
or benchmark source changed. All five frozen CUDA extensions compiled, the
exact 58-package environment was verified, and the fixed queue waited for
scientifically verified training inputs. These Linux GPU setup issues were
outside the CPU mechanics smoke's stated coverage.

## Training-a teardown

All eight assigned workers completed 712 real optimizer updates, full validation
and diagnostics. Their sealed archives and 62-file inventories per worker were
verified locally. The terminal control archive (41 files) was also retrieved
and verified. Each of the four threshold jobs passed local scientific checks
and remote archive/input digest verification on the RTX5090.

After read-back of the owned id/name, training-a was permanently deleted at
2026-10-11 01:24:51 UTC; provider response 204 and subsequent get-pod 404 confirm
removal. Its scoped local stop guard was disarmed only after that verification.
No artifact or remaining SSH relay required this Pod.

## Training-b teardown

Both workers completed, with P2 at kappa .5 taking 4,330 seconds including final validation/diagnostics. All ten cohort members passed local scientific verification, with zero skipped updates. The final two sealed archives and sixteen terminal-control files were retrieved and hash-verified. The last job was delivered through training-b at 0.255 MiB/s and remotely verified before teardown. Training-b was permanently deleted at 2026-10-11 01:38:31 UTC; response 204 and subsequent 404 confirm removal. Its scoped local guard was disarmed after verification.

The catalog GPU-memory field preserved in raw sanitized leases is not a VRAM measurement. Hardware/preflight readings show 81,920 MiB per A100 and 32,607 MiB on the RTX5090; production reserved about 61.4 GB on each A100.

## Latency teardown

All five smoke processes and fifteen full scientific processes completed and qualified on one physical RTX5090. Every full process evaluated all 338 blocks. The sealed 4,794,723-byte archive and its 196 evidence files passed local digest checks; the paired timing reducer verified all fifteen fresh processes, sources, inputs and coverage. The RTX5090 Pod was permanently deleted at 2026-10-11 01:44:12 UTC; provider 204 and subsequent 404 confirm removal. Its scoped local guard was disarmed after verification. All agreed training and inference evidence remains local.

## Account and cost closeout

Final account reads list only the three preexisting EXITED Pods and two preexisting network volumes. No experiment Pod or new volume remains. GPU cost from the live hourly rates and creation-to-delete duration is USD31.7547, including setup, idle and transfer time. Provider billing returned USD17.1827 posted GPU/disk charges and only two early hourly buckets; it is incomplete and is not represented as a final invoice. The full sanitized reads and timing-based estimate are retained in final-account-and-billing-001.json and results/compute-closeout.json.

Final local cohort verification and the fifteen-process paired reducer passed. The generated PDF was rendered with Poppler and visually reviewed successfully. All 196 latency evidence files and all training/control inventories were verified before teardown. Manuscript and findings were unchanged.

The run-local Git attributes now also preserve the byte identities of nested inference artifacts, inference config/results/inventories and terminal controls on Windows/Linux checkouts. No runtime or scientific source was altered. The index was checked against actual file bytes for sealed evidence; credentials, weights, datasets and caches are excluded.
