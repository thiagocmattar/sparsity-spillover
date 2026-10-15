# Run076 status — 2026-10-15 12:14 UTC

Ph complete and locally verified; P2 active. Four CUDA preflights passed; no
RTX5090 results yet. All conditions are14M,lambda50,scalar h/z kappa0,712 updates.

| Recipe/method | Progress | Final validation loss (FP16) |
| --- | ---: | ---: |
| T2/Ph OL1 | 712/712, verified | 5.2411453371 |
| T2/Ph L1N | 712/712, verified | 5.8629284808 |
| T2/P2 OL1 | 393/712 | unknown |
| T2/P2 L1N | 393/712 | unknown |

Final quality covers all338 blocks/500 documents,1444 tail tokens excluded.
Ph finished without skips; all124 transferred files have verified SHA256/bytes,
including24 models and6 complete resume states. Per-attempt scientific verifiers
passed locally. P2 latest training task losses5.800243/6.059212, throughput
355635/356909 input tokens/s, no skips. P2 remaining31minutes plus final
diagnostics/retrieval. Full remaining ETC about1–1.5h,
including RTX5090 setup/qualification/timing, excluding stock wait.

Owned training Pod`mv7uiiz7hm3g7v`, two Secure A100-SXM4-80GB in US-KS-2,
USD3.58/hour, created09:42:05.329UTC. Independent scheduled stop Ready at
14:42:05.329UTC. Total approved capUSD22. No latency Pod created yet; no new
network volume. Foreign stopped Pods/volumes unchanged.

Fresh preflight medians5.7365–5.9063s, peak61,400,416,256 of85,093,777,408bytes
per GPU; all runtime/cache/source/initialization/order identities match. Four
captures locally SHA-verified and production-preflight validator passed.

Sources:prelaunch/status-018.json and guard-check-018.json, both Ph retrieval
receipts and completed metrics; four remote-preflight captures and
preflight-transfer-001.json. Training attempt IDs:
001-20261015-102023-0a148842 (Ph OL1),002-20261015-102023-32c625f5 (Ph L1N).
Ph artifacts are retained locally and on the Pod; active P2 artifacts remain on
persistent Pod storage. All remaining artifacts will be verified before deletion.
