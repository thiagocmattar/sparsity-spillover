# O004: quality and latency versus lambda at kappa zero

Question: how do quality and full-model latency change over λ=1/1.5/2/5 for
14M scalar T2/Ph and T2/P2, keeping κ=0 and relative budget b=1?

Method and sources: [06_lambda_quality_latency.py](../06_lambda_quality_latency.py)
reuses the hash-verified [latency-quality record](../data/latency-quality.json).
Left-panel losses are deduplicated by recipe, λ and checkpoint identity, giving
eight checkpoints. Right-panel timings use only Run072's physical RTX5090 UUID
`d88ce4fd-739b-2c64-25cc-7157aabc257b`: 15 qualified observations, comprising
six new-model K050 timings, six λ=1 K050 control retimings and three best-qualified
native-graph Base references. Original Run071 Blackwell timings remain in the
historical tables, outside this updated figure. The λ=1 controls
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
(b) Median BF16 full-forward latency on the matched RTX5090. Filled teal
circles/orange diamonds denote qualified K050. All three λ=1 control retimings
per recipe are retained at X=1, including naturally coincident markers.
Gray Base stars are positioned at each matched timing group's λ=1.5/2/5;
these are reference measurements of one unchanged Base checkpoint, not Base
trained at those λ values. Vertical bars span process medians, not seed-level
confidence intervals. Lines join measured settings as visual guides. The
right-axis detail range is 0.545–0.660 ms and contains every process median.

Result: increasing λ worsens canonical FP16 loss monotonically in each recipe
in this seed. Ph remains lower-loss than Base at all four λ values; P2 remains
higher-loss than Base. Qualified K050 latency decreases with increasing λ,
trading worse quality for lower latency relative to the matched λ=1 control.
At λ=1.5/2/5, Ph medians are 0.583028/0.579698/0.560768 ms and P2 medians
are 0.582468/0.572938/0.555323 ms, versus matched native-graph Base medians
of 0.640628/0.641468/0.641378 ms. These are full-model BF16 B=1/T=2048
measurements, not arithmetic-bypass estimates. The same precision/workload
qualification bounds pass for all checkpoint/process combinations in Run072.

Caveats: this fixed-κ figure isolates the available λ sweep. Other κ values
have λ=1 data only and remain in the single-panel trade-off figure, not in a
fully crossed λ-by-κ experiment. Canonical FP16 quality and BF16 runtime are
different precision contracts. Training sessions/hardware differ for historical
controls; Ph and P2 use different normalized global pressure objectives.
One seed and descriptive process ranges do not establish statistical or causal
claims. This rerun establishes qualified RTX5090 measurements; hardware and
driver/session effects are not independently isolated as causes of the earlier
Blackwell failure. No tolerance or kernel implementation was changed.

Verification: exact checkpoint/loss deduplication, all four λ values, 15 qualified
timing coordinates from Run072, matched Base references, raw process medians,
GPU identity, source/PDF hashes and
in-bounds plotted coordinates are checked in
[figure verification](../data/figure-verification.json). The PDF is rendered
with Poppler and reviewed for labels, spacing and marker legibility in
[visual QA](../data/figure-visual-qa.json).

Figure: [PDF](../figures/03-14m-t2-ph-p2-lambda-quality-latency.pdf).
Manuscript connection: the quality/execution boundary in
`manuscript/draft/12-appendix-kernel-validation.tex`; descriptive analysis only,
no finding promotion or manuscript TeX edit.
