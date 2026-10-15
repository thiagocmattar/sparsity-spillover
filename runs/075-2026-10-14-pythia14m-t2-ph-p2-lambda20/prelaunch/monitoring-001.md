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

- 23:38:25UTC: environment ready; cache tokenization540160/1000000 documents.
  No scientific updates yet. First raw status capture is Windows UTF16LE from
  Tee-Object; preserve its bytes. Later captures use explicit UTF8 without BOM.
- 23:49:27UTC: canonical cache rebuilt and all four production preflights passed.
  Captures copied/hash-verified locally, including source/ETC check against the
  original deadline. Both Ph methods atstep4/712, losses10.7232 OL1/10.8411 L1N,
  throughput364587/365428 tokens/s, no skipped updates. Ph wave remaining68min;
  P2 wave follows. Remaining complete ETC2.7–3.2h, excluding benchmark stock wait.
  Read-only helper26_monitor_training.ps1 also checks the scheduled task at each
  normal interval; no scientific runtime/code identity change.
- 00:01–00:46UTC: Ph progressed130 to594/596 updates, throughput about365k
  tokens/s; finite/no skipped updates. Every scheduled guard read-back Ready.
- 00:59:41UTC: both Ph conditions completed712 updates. P2 OL1/L1N atstep6,
  losses10.4946/10.6843 and355763/357007 tokens/s. All Ph artifacts streamed
  directly and every124 member hashes verified; per-attempt scientific checks
  passed locally. Canonical full-validation losses5.235405 OL1/5.639795 L1N;
  both exceed theirlambda10 losses. Keep the result descriptive; latency pending.
  Remaining complete ETC1.4–1.8h, excluding benchmark stock wait.
- 01:10–02:05UTC: P2 progressed112/113 to669/672 updates, about356k tokens/s,
  no skipped updates and all scheduled guard reads Ready. Interval shortened
  to330seconds at the completion window.
- 02:11:29UTC: all four conditions complete, terminal pipeline exit0. P2 final
  task losses5.654845/5.749528; final full-validation losses5.569263/5.670575.
  Two P2 raw streams/all124 files and terminal control archive/all18 files copied
  and hash-verified. Full scientific verifier and48-model/12-resume inventory
  passed locally; canonical tables exported. Pod deleted/read-back absent at
  02:14:41UTC, training task retired. No idle A100 retained for benchmark stock.
- 02:15:48.029UTC: Secure RTX5090 `eofv3lbqxvbiqj`, EUR-NO-1, USD1.19/hour,
  created after the A100 deletion. Scheduled stop armed until03:45:48.029UTC.
  UUID `GPU-c7da1ffd-ea91-bdf5-5a95-3d8dd8523449`. Reference transfer initially slow,
  then recovered; cancelled duplicate raw retry is recorded intransport-002.
  Original pinned setup installed and verified1415 identities; K050 compiling.
  Lambda10/20 job bundles copied/hash-verified and readiness markers published.
- 02:26:31UTC: setup/precompile complete, both job markers ready; lambda10 smoke
  running on the same UUID. 02:37:30UTC: three lambda10 full processes complete,
  lambda20 smoke qualified and first full process running. Normal interval600s
  shortened to450s for the projected complete-queue window.
- 02:46:07UTC: all six full processes complete, terminal exit0;78 benchmark files
  and three closed control files subsequently copied/hash-verified. Complete
  evidence audit passed; all graph modes have30 checkpoint/process checks each
  over338 blocks with zero failures. Tables exported10/60/760 rows. RTX Pod
  deleted/read-back absent at02:48:55UTC and guard retired. All owned compute gone.
  Final duration/rate plus storage-allowance projectionUSD11.2793 withinUSD22;
  latest postedUSD8.456191 is incomplete (RTX not posted). See cost-closeout-001.
