# O002: 14M T2/Ph-P2 latency-quality grid across kappa and lambda

Question: where do the new λ=1.5/2/5 points sit alongside all measured κ values
for scalar T2/Ph and T2/P2, with Base as a reference?

Sources: Run070's verified latency report and 15 complete raw result/timing
processes supply λ=1, κ=0/.01/.05/.1/.5. Run072's verified report and nine complete
raw result/timing processes supply κ=0, λ=1/1.5/2/5, including three retimings
of each λ=1 control and Base. The retained training identities and canonical
losses reconcile with Analysis045's Run071 reduction; λ=1/κ=0 checkpoints and
losses also match Run070 exactly. Both timing cohorts use RTX5090, on distinct
physical cards/sessions. [Coordinates and hashes](../data/latency-quality.json) retain
48 observations for 16 distinct recipe/κ/λ conditions, plus Base and repeated
execution/control measurements. The figure displays 26 qualified observations:
the fastest qualified native graph/K050 per checkpoint and run/group. All
recipe selections are K050, and all Base selections are native graph. Twenty-two
slower qualified native alternatives are omitted for clarity. All 48 retained
observations qualify; no failed Blackwell timing is part of this updated cohort.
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
denotes Ph; orange denotes P2. Filled circles identify Run070's K050 κ sweep;
hollow diamonds identify Run072's K050 λ sweep and λ=1 retimings, both RTX5090.
Explicit κ labels identify all five λ=1 settings in each recipe; λ labels
identify the three new κ=0 settings, alongside the three retained λ=1 control
retimings per recipe. Dashed Ph and solid P2 lines connect increasing κ on
Run070 as visual guides; dotted lines connect Run072's λ>1 points. These are
not measured interpolations or a combined-session frontier.
Black stars identify the Run070 Base reference; gray stars identify three
Run072 group-specific Base retimings. Each is the best qualified mode among
native eager/graph and K050; the custom no-skip diagnostic is excluded. All four
selected references are native graph. Vertical bars span three process medians,
not confidence intervals. Absolute timings are neither pooled nor rescaled
across sessions. Canonical FP16 quality and BF16 runtime are separate contracts.

Result: the new higher-λ models worsen canonical loss versus their recipe's
λ=1 reference. Qualified K050 latency decreases with λ in the Run072 cohort
and is lower than each group's native-graph Base reference. Ph retains lower
canonical loss than Base at every measured λ; P2 remains higher-loss than Base.
The older five-κ RTX5090 measurements retain their original coordinates.
Higher λ trades quality for latency versus matched λ=1; it does not establish
an improved overall frontier against the retained κ alternatives.

Limits: the grid is measured, not fully crossed: λ>1 is available only at κ=0.
Standalone Run058 λ=1/κ=0,.1 checkpoints have no retained inference timings
and are not assigned fabricated latency coordinates. This figure uses the
complete timed scalar checkpoint cohort used by Run070/071, with λ timings
replaced by Run072; tile/head variants, P0,
31M/70M and untimed duplicate checkpoints are outside its scope. Different
training sessions/hardware remain a limitation. Run070 RTX5090 UUID is
`e9b8e6eb-534d-4b40-b1ac-1e1cb0670f6c`; Run072 UUID is
`d88ce4fd-739b-2c64-25cc-7157aabc257b`. Cross-session absolute differences do
not isolate a training intervention; latency ratios require matched references.
No numerical bound was relaxed. Run072's success does not isolate the GPU from
driver/session effects as the cause of Run071's earlier qualification failure.

Verification: hashes and full validation/paired timing coverage pass. All 48
evidence rows reconcile with raw RTX5090 timings, and the 26 displayed coordinates match their
fastest qualified selections. No unqualified observation is displayed;
every requested κ and new λ label appears for both recipes; no point
falls outside the axes. Poppler render review checks the single panel, axis
orientation, parameter labels, run legend and bars. Numerical
[verification](../data/figure-verification.json) and
[visual QA](../data/figure-visual-qa.json) retain output hashes.

Source script: [03_latency_quality.py](../03_latency_quality.py).
Figure: [PDF](../figures/01-14m-t2-ph-p2-latency-quality.pdf).
