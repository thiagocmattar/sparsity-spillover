# Run075 monitoring

User-approved normal interval:600-second PowerShell sleeps followed by one
read-only status capture. Shorten only near projected completion, for a declared
warning or a new user status request. The scheduled provider stop remains
independent of this monitoring process.

- Training Pod `niztzucl7pbavv`, US-MD-1, two A10080GB, USD3.58/hour;
  created2026-10-14T23:25:02.008Z. Five-hour deadline2026-10-15T04:25:02.008Z.
- Exact scheduled task `Run075-Stop-training-a-001-niztzucl7pbavv` read-back Ready.
  Persistent80GB/workspace volume retained at timeout; no credentials on Pod.
- Source bundle and random step-zero snapshot transferred/hash-verified.
  Measured workstation upload11.22/11.26MiB/s respectively. Deployment commit
  `d878e241e63821749fcf86f02eb50302e1fc310c`; detached persistent pipeline launched.
- 23:27:18UTC: setup downloading packages; both A100s visible. Scientific training
  not started, no task loss or training throughput yet. ETC remains3.5–4.5h from
  creation excluding benchmark stock wait; fresh CUDA preflights precede updates.

Warning conditions: stale events/logs>=10minutes, nonfinite values, skipped
updates, OOM, failed qualification/identity/transfer, projected deadline/cost
violation. Completed conditions are retrieved/hash-verified independently; all
agreed checkpoints/diagnostics/control logs must pass locally before Pod deletion.
