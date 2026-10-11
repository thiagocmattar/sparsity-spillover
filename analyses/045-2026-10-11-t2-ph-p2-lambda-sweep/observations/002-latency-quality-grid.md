# O002: 14M T2/Ph-P2 latency-quality grid across kappa and lambda

Question: where do the new λ=1.5/2/5 points sit alongside all measured κ values
for scalar T2/Ph and T2/P2, with Base as a reference?

Sources: Run070's verified latency report and 15 complete raw result/timing
processes supply λ=1, κ=0/.01/.05/.1/.5. Analysis045's verified Run071 reduction
supplies κ=0, λ=1/1.5/2/5, including three retimings of each λ=1 control and
Base. The same λ=1/κ=0 checkpoints and canonical losses match exactly between
GPU cohorts. [Coordinates and hashes](../data/latency-quality.json) retain
48 observations for 16 distinct recipe/κ/λ conditions, plus Base and repeated
execution/control measurements. [Coordinate table](../results/LATENCY-QUALITY-POINTS.md).

Method and coverage: x is pooled median synchronized-host BF16 full-forward
latency; y is canonical FP16 validation loss. Each mode has 64 fixed inputs ×
seven randomized paired passes × three processes (1,344 samples). Host ranges
span the three process medians. Loss uses all 500 MiniPile validation documents,
338 complete T=2048 blocks, 691,886 predictions; the 1,444-token tail is excluded.
Workload is B=1/T=2048, resident input, full 50,304 logits. Recurring gates,
detection, packing and output production are included; staging, compilation,
graph capture and static preparation are excluded. All models have one
initialization/data-order seed and 712 training updates.

Figure caption: **14M scalar T2/Ph and T2/P2 over the measured κ/λ grid.**
(a) RTX5090: λ=1, all five κ values. Filled symbols are qualified K050; hollow
symbols are qualified native CUDA graph. Lines connect increasing κ as a
visual guide, not a causal interpolation. The star is the best qualified Base
mode from the κ=0 group, chosen among native eager/graph and K050; the custom
no-skip diagnostic is excluded from baseline selection.
(b) RTX PRO 6000 Blackwell: κ=0, λ=1/1.5/2/5. Hollow symbols are qualified
native CUDA graph; crossed symbols are numerically unqualified K050. All three
λ=1 control retimings and all three group-specific Base references remain
visible. Teal circles identify Ph; orange diamonds identify P2. Horizontal
bars span process medians, not confidence intervals. Shared axes retain both
GPU panels' complete range; absolute timings are not pooled or rescaled across
GPUs. Canonical FP16 quality and BF16 runtime are separate precision contracts.

Result: the new higher-λ models worsen canonical loss versus their recipe's
λ=1 reference, while their qualified native times remain near that control.
K050 timings decrease with λ in the new cohort, but all six new models and
the repeated controls fail sparse logit qualification on Blackwell. These
points cannot extend a qualified sparse frontier. The older five-κ RTX5090
measurements qualify and retain their original latency/quality coordinates.

Limits: the grid is measured, not fully crossed: λ>1 is available only at κ=0.
Standalone Run058 λ=1/κ=0,.1 checkpoints have no retained inference timings
and are not assigned fabricated latency coordinates. This figure uses the
complete timed scalar cohort used by Run070/071; tile/head variants, P0,
31M/70M and untimed duplicate checkpoints are outside its scope. Different
training sessions/hardware remain a limitation, and the two GPU panels do not
support a hardware-independent runtime ordering. No numerical bound was
relaxed, and the failed Blackwell kernel's cause remains unresolved.

Verification: hashes and full validation/paired timing coverage pass. All 48
main symbol coordinates and 12 crossed failure overlays match the reduced
values; no point falls outside the axes. Poppler render review passed after
moving the legend above the panels to clear the x-axis labels. Numerical
[verification](../data/figure-verification.json) and
[visual QA](../data/figure-visual-qa.json) retain output hashes.

Source script: [03_latency_quality.py](../03_latency_quality.py).
Figure: [PDF](../figures/01-14m-t2-ph-p2-latency-quality.pdf).
