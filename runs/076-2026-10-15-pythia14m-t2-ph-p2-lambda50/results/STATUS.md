# Run076 status — 2026-10-15 11:03 UTC

Training active; four CUDA preflights passed. No final validation or RTX5090
results yet. All four conditions are 14M, lambda50, scalar h/z kappa0,712 updates.

| Recipe/method | Progress | Latest training task loss | Input tokens/s |
| --- | ---: | ---: | ---: |
| T2/Ph OL1 | 437/712 | 5.364735 | 364983 |
| T2/Ph L1N | 437/712 | 6.073496 | 365746 |
| T2/P2 OL1 | Not started | unknown | unknown |
| T2/P2 L1N | Not started | unknown | unknown |

Training losses are current optimizer-boundary observations, not final canonical
validation quality. No skipped updates. Ph remaining about26minutes, then P2
about71minutes plus final diagnostics/retrieval. Full remaining ETC about2–2.5h,
including RTX5090 setup/qualification/timing, excluding stock wait.

Owned training Pod`mv7uiiz7hm3g7v`, two Secure A100-SXM4-80GB in US-KS-2,
USD3.58/hour, created09:42:05.329UTC. Independent scheduled stop Ready at
14:42:05.329UTC. Total approved capUSD22. No latency Pod created yet; no new
network volume. Foreign stopped Pods/volumes unchanged.

Fresh preflight medians5.7365–5.9063s, peak61,400,416,256 of85,093,777,408bytes
per GPU; all runtime/cache/source/initialization/order identities match. Four
captures locally SHA-verified and production-preflight validator passed.

Sources:prelaunch/status-011.json and guard-check-011.json; four
remote-preflight captures and preflight-transfer-001.json. Training attempt IDs:
001-20261015-102023-0a148842 (Ph OL1),002-20261015-102023-32c625f5 (Ph L1N).
Raw scientific artifacts remain on persistent Pod storage while running. Final
checkpoints/logs/diagnostics will be copied and verified before deletion.
