# Analysis045: 14M T2/Ph and T2/P2 lambda sweep

Status: complete; latency figures updated on 12 October with qualified Run072
RTX5090 K050 measurements. This analysis consolidates the six completed
Run071 models at κ=0, OL1 λ=1.5/2/5 and relative budget b=1, alongside the
retained λ=1 Ph/P2 and native Base controls. The update uses existing artifacts
only; no new training, evaluation, benchmark, cloud resource or manuscript edit
was started by this analysis.

Higher λ worsens canonical FP16 validation loss in both recipes in this seed.
On the matched RTX5090, qualified K050 latency falls with λ and is lower than
the matched native-graph Base. Ph retains lower canonical loss than Base;
P2 has higher loss than Base. The [Run072 report](../../runs/072-2026-10-12-pythia14m-lambda-rtx5090/results/REPORT.md)
contains the matched latency comparisons and qualification evidence.

The original [overview table](results/SUMMARY.md) and ten experiment tables
below retain the historical Run071 RTX PRO 6000 Blackwell measurements.
K050 and its h/z no-skip control failed numerical qualification there on every
checkpoint/process. Those historical timings and MMA counters establish no
qualified sparse speedup on that device/environment; they are not the runtime
measurements now plotted. The two figure-coordinate tables use Run072 instead.

The [14M latency-quality figure](figures/01-14m-t2-ph-p2-latency-quality.pdf)
combines all 16 measured recipe/κ/λ conditions, qualified K050 execution,
retimed λ=1 controls and Base references. It follows the standing user convention:
one panel, quality on X and latency on Y. Explicit κ/λ labels and distinct run
markers identify the entire measured grid: Run070's κ sweep and Run072's λ
sweep, both on RTX5090. Slower qualified native controls on the same checkpoints
are omitted for clarity.
All 48 evidence rows remain in the coordinate table, with a plotted flag;
26 qualified observations are displayed. Separate physical cards/sessions are
identified; latency ratios require matched same-session references.
[Coordinates](results/LATENCY-QUALITY-POINTS.md),
[source record](data/latency-quality.json), and
[caption/limits](observations/002-latency-quality-grid.md) accompany the PDF.

The [OL1 figure versus lambda](figures/02-14m-t2-ph-p2-ol1-by-lambda.pdf)
holds κ=0 and b=1 fixed, showing median/IQR opposing component and pre-cap
pressure budget for λ=1/1.5/2/5. It retains the earlier **unweighted**
opposing-component definition; the budget ratio includes λ.
[Table](results/LAMBDA-GEOMETRY.md), [full traces](data/lambda-geometry.json)
and [caption](observations/003-ol1-geometry-by-lambda.md) explain the distinction.
The [λ-quality/latency figure](figures/03-14m-t2-ph-p2-lambda-quality-latency.pdf)
uses λ on X in two panels: canonical FP16 loss on the left and BF16 latency
on the right, holding κ=0/b=1. It includes all four λ values, both recipes,
qualified K050, separate λ=1 retimings and native-graph Base references. Timing
uses only Run072's single physical RTX5090; Base has no OL1 λ and its right-panel
positions identify the benchmark groups.
[Coordinates](results/LAMBDA-QUALITY-LATENCY.md),
[source record](data/lambda-quality-latency.json) and
[caption](observations/004-lambda-quality-latency.md) accompany it.
All three PDFs passed numerical [verification](data/figure-verification.json) and
Poppler [visual QA](data/figure-visual-qa.json).

## Historical Run071 tables

These ten tables preserve the original Blackwell benchmark and training
diagnostics. Current RTX5090 timings appear in the two coordinate tables above
and the linked Run072 report; do not combine historical MMA counters with the
new latency measurements as if they came from one execution.

| Table | Contents |
| --- | --- |
| [Overview](results/SUMMARY.md) | Six new models: loss and delta vs λ=1, pooled h/z sparsity and MMA bypass, native/K050 latency |
| [Quality](results/QUALITY.md) | Nine checkpoints: canonical FP16 and native/candidate BF16 full-validation losses |
| [Per-layer BF16 sparsity and MMA](results/PER-LAYER-BF16.md) | Pooled counters and all six layers for λ=1/1.5/2/5 in both recipes; Base; SIMT totals |
| [Canonical FP16 activations](results/ACTIVATIONS-FP16.md) | Pooled and per-layer exact/near-zero mass, RMS, mean absolute value and L2 |
| [Latency](results/LATENCY.md) | Native eager/graph, K050 and no-skip; qualified paired ratios; host P90, CUDA timings, process ranges and excluded setup |
| [Numerical qualification](results/NUMERICAL-QUALIFICATION.md) | Failed-block ranges and logit error extrema, with unchanged qualification bounds |
| [OL1 budget](results/OL1.md) | Raw/applied norm ratios, caps, effective λ, projected boundaries and gradient conflicts |
| [Logical products](results/LOGICAL-PRODUCTS.md) | R_block, R_model, analytic R_model,max and per-operation zero-product opportunity |
| [Weights](results/WEIGHTS.md) | Per-layer QKV, Wo, W1/W2 weight L2 and all-parameter layer norms |
| [Training](results/TRAINING.md) | Final train loss, throughput, duration, memory, skips and overflows |

[data/tables.json](data/tables.json) retains unrounded values, integer
numerators/denominators, checkpoint/source identities, full statistical
summaries and the benchmark protocol. [Verification](data/verification.json)
records the source and rendered-table checks. Read the
[observation](observations/001-lambda-sweep-tables.md) for interpretation.

## Measurement and comparison boundaries

All models have 14,067,712 parameters, six layers, hidden width 128 and FFN
width 512. They started from the same approved random step-zero parameter
bytes, with initialization/data-order seeds 1234 and the same realized schedule:
712 updates, 1,493,172,224 input tokens. T2 uses one-sided scalar h/z gates
at κ=0. Ph applies OL1 to h; P2 applies OL1 to h and z. Ph averages six h
tensors, with 65 eligible parameter tensors; P2 averages twelve h/z tensors,
with 69. These are different normalized global objectives, not an isolated
test of the added z correction.

Canonical FP16 quality/activation diagnostics cover all 500 MiniPile validation
documents through all 338 complete 2,048-token blocks: 692,224 input tokens,
691,886 predicted tokens, and 1,444 excluded tail tokens. Near-zero thresholds
are raw |x|≤0.001/0.01 and include exact zeros. Canonical Base did not capture
the z port, so that historical statistic remains unknown. Its z operands were
captured by the BF16 benchmarks.

Historical BF16 latency and candidate-path operand/MMA counters use one physical
RTX PRO 6000 Blackwell Server Edition GPU, Torch 2.11.0+cu128, CUDA 12.8 and
Transformers 5.12.1. B=1/T=2048 is an uncached causal full forward returning
all 50,304 logits. Synchronized-host latency includes recurring gates,
detection, packing and output production; it excludes equal input staging,
compilation, graph capture and static preparation. CUDA-event timings and
mode preparation times are retained separately. Each lambda group uses 64
fixed validation inputs × seven randomized paired passes × three fresh
processes = 1,344 samples per mode/comparison. Numerical qualification uses
all 338 blocks in each process. Preliminary smokes are excluded.

In that historical Run071 session, native eager and native CUDA graph passed
every checkpoint/process. Frozen K050 and no-skip failed the unchanged logit gate
(atol=0.25, rtol=0.02). Across 45 checkpoint/process combinations, candidate
failures occur in 48–336 blocks of 338; maximum absolute logit error is 5.1875.
Maximum relative L2 is 0.008740 (bound 0.02), and maximum pooled loss difference
is 0.000120337 (bound 0.001). Passing aggregate loss/L2 criteria does not
override a failed elementwise gate. The numerical cause remains unresolved.

The replacement λ timings use the same retained checkpoints and frozen K050
implementation in Run072 on RTX5090 UUID
`d88ce4fd-739b-2c64-25cc-7157aabc257b`, driver 580.126.16. Library/compiler
versions, workload, full validation, three-process protocol and bounds are matched
to Run071; the Run071 driver was 595.91.07. All 45 checkpoint/process K050
checks pass in Run072, with zero failed block gates. No qualification tolerance
was relaxed. This establishes qualified measurements in the RTX5090 environment;
it does not isolate GPU hardware from driver/session effects as the cause of
the earlier failure. Run070's retained κ timings use a different RTX5090 UUID,
`e9b8e6eb-534d-4b40-b1ac-1e1cb0670f6c`.

MMA bypass pools integer bypassed/(issued+bypassed) atoms, including SIMT
substitution and kernel padding. It is distinct from exact-zero sparsity,
logical-product opportunity and measured acceleration. Canonical FP16 and
BF16 candidate counts are separate tables because their operands differ.
R_model includes actual zeros outside the selected h/z sites. At P2 λ=5,
10.8749% of causal PV products have a zero operand, so R_model=6.0761%
exceeds the selected-topology all-zero reach ceiling of 5.3471%. That ceiling
is not a bound on this broader measured numerator.

λ=1 Ph, λ=1 P2 and Base come from Runs041, 070 and 004. Ph λ=1 was trained
on H100; P2 λ=1/Base and the six new models used A100s, in different sessions.
Training hardware/session nondeterminism is not isolated by matching seeds,
parameter bytes and data order. All runtime controls in the historical tables
were remeasured on the Run071 GPU. All runtime controls in the updated λ figure
were remeasured on the Run072 RTX5090. The combined trade-off figure also imports
the separately identified Run070 RTX5090 timings. Repeated historical control
losses/counters are shown once; figure latency controls remain separated by
group. Canonical FP16 checkpoint losses are unchanged by the timing update.

OL1 summaries include all 712 boundaries, including the first zero-learning-rate
boundary. IQRs and process min–max ranges are descriptive intervals, not
confidence intervals across seeds. Historical Ph λ=1 lacks explicit effective-λ,
cap-active and budget event fields; those three are derived from its logged λ,
trust_scale and recorded b, and marked as derived in the JSON.

Run071 estimated cost was USD21.13; posted billing was incomplete. Both owned
Pods were deleted after verified retrieval. This local analysis has no new
cloud cost. Retained checkpoints and recovery states remain in their owning
run folders outside Git.

## Reproduce and verify

```powershell
.venv/Scripts/python.exe -X utf8 analyses/045-2026-10-11-t2-ph-p2-lambda-sweep/01_tables.py
.venv/Scripts/python.exe -X utf8 analyses/045-2026-10-11-t2-ph-p2-lambda-sweep/02_verify_tables.py
.venv/Scripts/python.exe -X utf8 analyses/045-2026-10-11-t2-ph-p2-lambda-sweep/03_latency_quality.py
.venv/Scripts/python.exe -X utf8 analyses/045-2026-10-11-t2-ph-p2-lambda-sweep/04_lambda_geometry.py
.venv/Scripts/python.exe -X utf8 analyses/045-2026-10-11-t2-ph-p2-lambda-sweep/06_lambda_quality_latency.py
.venv/Scripts/python.exe -X utf8 analyses/045-2026-10-11-t2-ph-p2-lambda-sweep/05_verify_figures.py
```

The builder checks incoming transfer hashes and sealed job/diagnostic identities,
complete training and validation coverage, checkpoint matching, repeated
control consistency, integer pooling, source-report agreement and paired timing
ratios. Independent verification checks 115 source identities, 102 canonical
and 108 BF16 site/layer records, 5,696 OL1 boundaries, rendered rate/loss tables,
60 timing modes and their numerical qualification labels. All thirteen Markdown
table files pass column-count checks, including escaped mathematical vertical bars.
Figure verification checks 48 retained RTX5090 latency observations, selection
of 26 qualified displayed points (all 16 conditions plus retimings), omission
of 22 slower native alternatives, four Base observations, every opposing/budget
trace, eight median/IQR summaries and their Matplotlib coordinates/intervals. It also
checks the one-panel orientation and all κ/λ labels, eight λ-quality checkpoints
and 15 qualified λ-latency observations (12 K050 recipe observations and three
native-graph Base references). It independently reconciles the Run072 report,
raw process medians and physical GPU identity; all current evidence rows qualify.

After a figure/table change, run `02_verify_tables.py` again, then regenerate
`03`, `04` and `06` before `05`: figure receipts include the table-verification
identity. Training/quality values, OL1 geometry and the original ten historical
tables are unchanged by the 12 October RTX5090 timing update. Figure coordinate
tables and their provenance receipts now use Run072 K050 measurements.

The manuscript connection is the OL1 update/budget definition in
`manuscript/draft/08-appendix-interventions.tex` and the quality/execution
boundary in `12-appendix-kernel-validation.tex`. This is a descriptive analysis;
no finding is promoted and no result-bearing TeX is changed.
