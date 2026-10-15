# Run076 complete — 2026-10-15

All training, benchmarks, retrieval and verification complete. Both owned Pods
are deleted and all guards retired. All new conditions are 14M, lambda=50,
scalar h/z kappa=0, 712 successful updates.

| Recipe/method | FP16 loss | BF16 native loss | Qualified host ms | Mode |
| --- | ---: | ---: | ---: | --- |
| T2/Ph OL1 | 5.241145 | 5.246502 | 0.566511 | K050 |
| T2/Ph L1N | 5.862928 | 5.865878 | 0.541990 | K050 |
| T2/P2 OL1 | 5.638694 | 5.648788 | 0.556445 | K050 |
| T2/P2 L1N | 5.895886 | 5.898108 | 0.722486 | native graph |
| Base, lambda50 group | 5.208583 | 5.209999 | 0.681421 | native graph |

Final quality covers all338 blocks/500 documents,1444 tail tokens excluded.
All four finished without skips;248 condition files and18 terminal control files
have verified SHA256/bytes, including48 models/12 complete resume states. The
complete scientific verifier passed locally. Native FP16 tables:4 checkpoint,
48 site-layer and304 parameter rows. Six full RTX5090 processes/two excluded
smokes completed;81 benchmark files and3 terminal controls locally hash-verified.
Exports contain10 checkpoint,60 site-layer and760 parameter rows. Same physical
GPU for lambda20/lambda50/Base, BF16 B1/T2048 full50304-logit forward;1344 paired
observations per checkpoint/Base comparison. Full report and precision caveats:
[REPORT.md](REPORT.md), [observation](../observations/001-lambda50-results.md).

Training Pod`mv7uiiz7hm3g7v`, two Secure A100s in US-KS-2 atUSD3.58/hour, was
deleted/read-back absent12:50:52UTC; its independent task is retired. Total
approved capUSD22. Latency Pod`js9xcqovb4gwwe`, one RTX5090 in EUR-NO-1 atUSD1.19/h,
was deleted/read-back absent13:32:51UTC; task retired. No new network volume or
owned billable resources remain. Foreign stopped Pods/volumes unchanged.
Duration-based compute estimateUSD11.830954; including the fullUSD.50 storage
allowanceUSD12.330954. PostedUSD10.127057 is incomplete; RTX billing has no rows
yet, not zero incurred cost. This estimate is not a settled provider bill.

Fresh preflight medians5.7365–5.9063s, peak61,400,416,256 of85,093,777,408bytes
per GPU; all runtime/cache/source/initialization/order identities match. Four
captures locally SHA-verified and production-preflight validator passed.

K050 P2 L1N lambda50 fails elementwise agreement on input324 in all3 replicates,
maxabs.75, relativeL2 .00085601455, loss difference about9.365e-7. Native graph/
no-skip pass; raw K050 .5253045ms is diagnostic only. All other checkpoints
qualify. This P2 L1N point is worse than Base in both quality and qualified latency.
Ph OL1 lambda50 has worse FP16 but better BF16 loss than lambda20; keep precision
explicit. Failure details:[qualification-details.json](qualification-details.json).

Sources:all retrieval receipts, artifacts/verification.json, both teardown
records, preflight-transfer-001.json, latency-status-004.json, table provenance
and prelaunch/cost-closeout-001.json. All raw checkpoints, resume states and
logs remain local. Runtime GPU UUID73ab6d72-7460-5fc3-8ad3-59185960db15.
