# Run076 status — 2026-10-15 12:52 UTC

All training complete and locally verified; waiting for RTX5090 stock without
owned compute. No RTX5090 results yet. All conditions are14M,lambda50,scalar
h/z kappa0,712 updates.

| Recipe/method | Progress | Final validation loss (FP16) |
| --- | ---: | ---: |
| T2/Ph OL1 | 712/712, verified | 5.2411453371 |
| T2/Ph L1N | 712/712, verified | 5.8629284808 |
| T2/P2 OL1 | 712/712, verified | 5.6386935640 |
| T2/P2 L1N | 712/712, verified | 5.8958858992 |

Final quality covers all338 blocks/500 documents,1444 tail tokens excluded.
All four finished without skips;248 condition files and18 terminal control files
have verified SHA256/bytes, including48 models/12 complete resume states. The
complete scientific verifier passed locally. Native FP16 tables:4 checkpoint,
48 site-layer and304 parameter rows. Benchmark remaining ETC30–45minutes after
RTX5090 stock becomes available; stock-wait duration is unknown.

Training Pod`mv7uiiz7hm3g7v`, two Secure A100s in US-KS-2 atUSD3.58/hour, was
deleted/read-back absent12:50:52UTC; its independent task is retired. Total
approved capUSD22. No latency Pod yet or new network volume; foreign resources
unchanged. Duration-based compute estimate aboutUSD11.26; postedUSD7.731392 is
incomplete and not the final bill. Storage/benchmark charges are additional.

Fresh preflight medians5.7365–5.9063s, peak61,400,416,256 of85,093,777,408bytes
per GPU; all runtime/cache/source/initialization/order identities match. Four
captures locally SHA-verified and production-preflight validator passed.

Sources:prelaunch/status-022.json, all four retrieval receipts and complete
artifacts/verification.json; teardown-training-a-001.json and catalog-004.json;
completed metrics, four remote-preflight captures and
preflight-transfer-001.json. Training attempt IDs:
001-20261015-102023-0a148842 (Ph OL1),002-20261015-102023-32c625f5 (Ph L1N).
All training artifacts are retained locally; no owned Pod is being retained.
