# Run074 measured status, 14 October2026

All four14M conditions at lambda10/kappa0 completed712 updates. The read-only
remote snapshot at11:18:21 UTC reports pipeline exit0 and no skipped final
boundaries. All four complete712-update traces and artifact inventories are
now locally hash/scientific-verified, including48 models and12 resume states.

| Recipe | Method | Final training task loss | Canonical FP16 validation loss |
|---|---|---:|---:|
| T2/Ph | OL1 |5.275977|5.222345|
| T2/Ph | L1N |5.462132|5.392093|
| T2/P2 | OL1 |5.562934|5.491660|
| T2/P2 | L1N |5.566872|5.493936|

Each validation covers all500 documents/338 complete2048-token blocks,1444
excluded tail tokens. Training task loss is the last update's training estimate,
not validation quality. Terminal throughput was365377/365934inputtokens/s
for Ph OL1/L1N and356172/356904 for P2 OL1/L1N. No active training remains.

The six-process RTX5090 queue passed qualification; all benchmark/control files
are locally hash-verified. Both owned Pods are deleted. Complete loss, layer,
MMA/SIMT, latency and memory tables are in [REPORT.md](REPORT.md). Lambda10
latencies are.548658-.559857ms versus strongest qualified Base native graph
.620029ms, with worse canonical loss in every case.

The originalUSD25 cap was exceeded after the local provider guard disappeared.
The user approvedUSD4 additional; CPU recovery/data verification completed and
owned Pod udehawq4vwhvla was deleted. Posted billingUSD41.032070662709884
at13:28 UTC was incomplete. Latest training posting isUSD41.043181774322875;
RTX charges have not posted. Provisional duration/rate/storage estimate is at
mostUSD41.90; additional compute estimateUSD.8101 within the approvedUSD4.
See the preserved
[incident and prepared recovery](../prelaunch/recovery-002/README.md).

Evidence: [terminal remote snapshot](../prelaunch/recovery-002/terminal-training-001.json),
all four attempt metrics/transfer inventories and local03_verify.py, current MCP
billing, Pod state and system stop log. Full training-cohort verification passed;
the RTX5090 evidence audit also passed. The complete report/observation gives
the measurement boundaries and interpretation limits.
