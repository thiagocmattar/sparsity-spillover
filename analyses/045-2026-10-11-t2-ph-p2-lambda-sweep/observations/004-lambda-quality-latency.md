# O004: quality and latency versus lambda at kappa zero

Question: how do quality and full-model latency change over λ=1/1.5/2/5 for
14M scalar T2/Ph and T2/P2, keeping κ=0 and relative budget b=1?

Method and sources: [06_lambda_quality_latency.py](../06_lambda_quality_latency.py)
reuses the hash-verified [latency-quality record](../data/latency-quality.json).
Left-panel losses are deduplicated by recipe, λ and checkpoint identity, giving
eight checkpoints. Right-panel timings use only the same physical RTX PRO 6000
Blackwell GPU from Run071: 15 qualified observations, comprising six new-model
native timings, six λ=1 native control retimings and three best-qualified Base
references. Twelve numerically failed K050 observations are excluded from the
figure. No cross-GPU timing is included in this λ figure. The λ=1 controls
remain separate by timing group; no control latencies are averaged. The
[coordinate table](../results/LAMBDA-QUALITY-LATENCY.md) and
[source receipt](../data/lambda-quality-latency.json) retain exact values.

Coverage: one seed, 712 updates, 1,493,172,224 training input tokens per model.
Canonical FP16 quality uses all 500 validation documents, 338 complete T=2048
blocks, 692,224 input / 691,886 predicted tokens and 1,444 excluded tail tokens.
BF16 latency is synchronized-host full forward at B=1/T=2048, resident inputs
and full 50,304 logits. Each mode has 64 fixed inputs × seven randomized paired
passes × three processes = 1,344 samples. Recurring gate/detection/packing and
output production are included; staging, compilation, capture and static
preparation are excluded. Numerical qualification covers all 338 blocks.

Figure caption: **14M scalar T2/Ph and T2/P2 versus OL1 pressure weight λ,
at κ=0 and b=1.** λ is X in both panels at its true linear positions.
(a) Canonical FP16 validation loss; labels give each checkpoint's loss. Teal
circles/dashes denote Ph; orange diamonds/solid lines denote P2. The dotted
horizontal guide gives Base loss; Base has no OL1 pressure weight.
(b) Median BF16 full-forward latency on Blackwell. Hollow circles/diamonds
denote qualified native CUDA graph. All three λ=1 control retimings remain
visible at X=1. No numerically unqualified timing is plotted.
Gray Base stars are positioned at each matched timing group's λ=1.5/2/5;
these are reference measurements of one unchanged Base checkpoint, not Base
trained at those λ values. Vertical bars span process medians, not seed-level
confidence intervals. Lines join measured settings as visual guides. The
right-axis detail range is 0.620–0.709 ms and contains every process median.

Result: increasing λ worsens canonical FP16 loss monotonically in each recipe
in this seed. Ph remains lower-loss than Base at all four λ values; P2 remains
higher-loss than Base. Native graph latency changes little relative to the
matched λ=1 controls; group-to-group timing shifts also affect unchanged Base
and λ=1 checkpoints. The λ sweep establishes no qualified sparse acceleration;
failed candidate results remain in the source tables, outside this figure.

Caveats: this fixed-κ figure isolates the available λ sweep. Other κ values
have λ=1 data only and remain in the single-panel trade-off figure, not in a
fully crossed λ-by-κ experiment. Canonical FP16 quality and BF16 runtime are
different precision contracts. Training sessions/hardware differ for historical
controls; Ph and P2 use different normalized global pressure objectives.
One seed and descriptive process ranges do not establish statistical or causal
claims. The cause of the failed candidate logit bound remains unresolved.

Verification: exact checkpoint/loss deduplication, all four λ values, 15 qualified
timing coordinates, exclusion of all 12 failed observations, Base references, source/PDF hashes and
in-bounds plotted coordinates are checked in
[figure verification](../data/figure-verification.json). The PDF is rendered
with Poppler and reviewed for labels, spacing and marker legibility in
[visual QA](../data/figure-visual-qa.json).

Figure: [PDF](../figures/03-14m-t2-ph-p2-lambda-quality-latency.pdf).
Manuscript connection: the quality/execution boundary in
`manuscript/draft/12-appendix-kernel-validation.tex`; descriptive analysis only,
no finding promotion or manuscript TeX edit.
