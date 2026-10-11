# O001: T2/P0 versus T2/P2 across κ

Question: how does h/z OL1 change quality, logical opportunity and measured full-forward latency with T2 gates fixed?

Method and coverage: ten fresh random-init 14M conditions, seed1234, matched data order and 712-update budget; full500-document validation. Timing uses one physical RTX5090, BF16 B1/T2048, all50304 logits, resident inputs;64 inputs ×7 passes ×3 processes per threshold, with per-checkpoint eager anchors and full numerical qualification.

Caption/legend: left shows canonical FP16 loss versus count-pooled R_model; right shows BF16 eager loss versus K050/native-graph latency for P0, P2 and retained Ph. Black star is the best measured qualified Base mode. Lines connect increasing κ, not a causal interpolation.

Result: exact measurements and signed within-κ differences are retained in [REPORT](../results/REPORT.md) and [results.json](../results/results.json). Interpret both quality and runtime; no automatic success classification.

Caveats: one seed, historical Ph/Base references, one GPU and full-sequence inference. Logical opportunity and diagnostic no-skip gains are separate from practical latency. Canonical FP16 and BF16 qualification losses retain separate identities.

Source script: [21_report.py](../21_report.py); paired timing reducer [20_analyze.py](../inference/20_analyze.py). Figure: [PDF](../figures/01-quality-sparsity-latency.pdf).

Verified result: P2 lowers loss and latency versus P0 at kappa 0/.01/.05, but raises loss at .1/.5. All P2 points have higher loss than retained same-threshold Ph; the fastest P2 point (.5) also has higher latency than Ph. Intermediate within-cohort tradeoffs are reported without a global-frontier or matched-quality claim. All fifteen full processes match their own native anchors exactly on logits and pooled loss. Figure visual QA passed after Poppler rendering. Full signed differences, strongest measured native Base mode and historical/global comparison limits are in the linked report.
