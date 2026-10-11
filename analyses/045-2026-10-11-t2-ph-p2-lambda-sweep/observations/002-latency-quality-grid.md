# O002: 14M T2/Ph-P2 latency-quality grid across kappa and lambda

Question: where do the new λ=1.5/2/5 points sit alongside all measured κ values
for scalar T2/Ph and T2/P2, with Base as a reference?

Sources: Run070's verified latency report and 15 complete raw result/timing
processes supply λ=1, κ=0/.01/.05/.1/.5. Analysis045's verified Run071 reduction
supplies κ=0, λ=1/1.5/2/5, including three retimings of each λ=1 control and
Base. The same λ=1/κ=0 checkpoints and canonical losses match exactly between
GPU cohorts. [Coordinates and hashes](../data/latency-quality.json) retain
48 observations for 16 distinct recipe/κ/λ conditions, plus Base and repeated
execution/control measurements. The figure displays 26 qualified observations:
the fastest qualified native graph/K050 per checkpoint, GPU and benchmark
group. Twelve unqualified K050 observations and ten slower qualified RTX5090
native controls are omitted, following the user's request for a cleaner figure.
All 16 recipe/κ/λ conditions, six λ=1 retimings and four Base references remain.
The [coordinate table](../results/LATENCY-QUALITY-POINTS.md) marks plotted rows.

Method and coverage: x is canonical FP16 validation loss; y is pooled median
synchronized-host BF16 full-forward latency. The single-panel layout follows
the user's standing [plotting convention](../../../research/PLOTTING.md).
Each mode has 64 fixed inputs ×
seven randomized paired passes × three processes (1,344 samples). Host ranges
span the three process medians. Loss uses all 500 MiniPile validation documents,
338 complete T=2048 blocks, 691,886 predictions; the 1,444-token tail is excluded.
Workload is B=1/T=2048, resident input, full 50,304 logits. Recurring gates,
detection, packing and output production are included; staging, compilation,
graph capture and static preparation are excluded. All models have one
initialization/data-order seed and 712 training updates.

Figure caption: **14M scalar T2/Ph and T2/P2 over the measured κ/λ grid.**
One panel shows quality on X and latency on Y, both lower-is-better. Teal
denotes Ph; orange denotes P2. Circles identify RTX5090 and squares identify
RTX PRO 6000 Blackwell. Hollow squares are qualified native CUDA graph;
filled circles are qualified K050. No unqualified timing is plotted.
Explicit κ labels identify all five λ=1 settings in each recipe; λ labels
identify the three new κ=0 settings, alongside the three retained λ=1 control
retimings per recipe. Dashed Ph and solid P2 lines connect increasing κ on
RTX5090 as visual guides, not measured interpolations or a mixed-GPU frontier.
Black stars identify the RTX5090 Base reference; gray stars identify three
Blackwell group-specific Base retimings. Each is the best qualified mode among
native eager/graph and K050; the custom no-skip diagnostic is excluded. All four
selected references are native graph. Vertical bars span three process medians,
not confidence intervals. Absolute timings are neither pooled nor rescaled
across GPUs. Canonical FP16 quality and BF16 runtime are separate contracts.

Result: the new higher-λ models worsen canonical loss versus their recipe's
λ=1 reference, while their qualified native times remain near that control.
K050 timings decrease with λ in the new cohort, but all six new models and
the repeated controls fail sparse logit qualification on Blackwell. These
failed measurements are excluded from the figure and cannot extend a qualified
sparse frontier. The older five-κ RTX5090
measurements qualify and retain their original latency/quality coordinates.

Limits: the grid is measured, not fully crossed: λ>1 is available only at κ=0.
Standalone Run058 λ=1/κ=0,.1 checkpoints have no retained inference timings
and are not assigned fabricated latency coordinates. This figure uses the
complete timed scalar cohort used by Run070/071; tile/head variants, P0,
31M/70M and untimed duplicate checkpoints are outside its scope. Different
training sessions/hardware remain a limitation. The combined display does not
support a hardware-independent runtime ordering or cross-GPU speedup. No numerical bound was
relaxed, and the failed Blackwell kernel's cause remains unresolved.

Verification: hashes and full validation/paired timing coverage pass. All 48
evidence rows remain unchanged, and the 26 displayed coordinates match their
fastest qualified selections. No unqualified observation is displayed;
every requested κ and new λ label appears for both recipes; no point
falls outside the axes. Poppler render review checks the single panel, axis
orientation, parameter labels, hardware legend and bars. Numerical
[verification](../data/figure-verification.json) and
[visual QA](../data/figure-visual-qa.json) retain output hashes.

Source script: [03_latency_quality.py](../03_latency_quality.py).
Figure: [PDF](../figures/01-14m-t2-ph-p2-latency-quality.pdf).
