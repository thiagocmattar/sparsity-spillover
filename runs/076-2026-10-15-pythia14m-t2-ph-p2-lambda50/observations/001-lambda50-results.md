# Lambda50: matched Ph/P2 OL1/L1N results

## Question and method

What changes when lambda rises from 20 to 50 in T2/Ph and T2/P2 for OL1 and
ordinary L1N? Four fresh 14M random-pretraining conditions reuse the initial
parameter bytes, seeds 1234, pinned corpus and realized order, and 712 successful
updates (1,493,172,224 input tokens per condition). Scalar h/z one-sided kappa=0
gates; Ph pressure at h, P2 at h/z. Tensor means receive equal weight. OL1 retains
task-only moments and correction budget b=1; L1N jointly clips task+lambdaL1
before AdamW. Equal lambda does not equate effective pressure or isolate projection.

All four CUDA preflights passed; all training runs finished without skips. All
48 model snapshots, 12 full resume states and agreed diagnostics are locally
verified. Both owned Pods were deleted after retrieval and verification.

## Coverage and table caption

Validation covers all 500 documents, 338 complete 2048-token blocks, 692224 input/
691886 predicted tokens; 1444 tail tokens excluded. One physical RTX5090,
UUID 73ab6d72-7460-5fc3-8ad3-59185960db15, retimed the retained lambda20 quartet/
Base and new lambda50 quartet/Base. Three fresh full processes and one excluded
smoke per group. There are 1344 paired timing observations per checkpoint/Base
comparison (64 inputs x 7 passes x 3 processes). Frozen K050 and bounds unchanged.

Latency is synchronized host time for BF16 B1/T2048 uncached causal forward,
all 50304 logits, resident inputs, including recurring gates/detection/packing.
Setup, staging and capture are excluded. Select the fastest qualified mode,
excluding no-skip diagnostics. FP16 canonical and BF16 inference losses are
separate measurements. All new conditions below use lambda=50 and kappa h=z=0.

| Recipe/method | FP16 loss | BF16 native loss | Qualified mode | Host ms |
| --- | ---: | ---: | --- | ---: |
| T2/Ph OL1 | 5.241145 | 5.246502 | K050 | 0.566511 |
| T2/Ph L1N | 5.862928 | 5.865878 | K050 | 0.541990 |
| T2/P2 OL1 | 5.638694 | 5.648788 | K050 | 0.556445 |
| T2/P2 L1N | 5.895886 | 5.898108 | native graph | 0.722486 |
| Base, lambda50 group | 5.208583 | 5.209999 | native graph | 0.681421 |

The next table pools BF16 post-gate integer counts over all six layers/338 blocks.
MMA bypass is bypassed/(issued+bypassed), including padding/SIMT substitution;
it is arithmetic accounting, not time saved. P2 L1N counters describe the failed
K050 diagnostic path, while its selected latency above uses native graph.

| Recipe/method | h zeros % | z zeros % | h MMA bypass % | z MMA bypass % |
| --- | ---: | ---: | ---: | ---: |
| T2/Ph OL1 | 99.5945 | 68.1391 | 76.4769 | 0.231548 |
| T2/Ph L1N | 99.9593 | 53.8513 | 98.3704 | 0.004358 |
| T2/P2 OL1 | 98.6446 | 99.3770 | 38.7264 | 93.5713 |
| T2/P2 L1N | 99.5289 | 99.7576 | 75.7434 | 99.3205 |

## Results

Relative to lambda20, canonical FP16 loss increases by .005740 (Ph OL1), .223133
(Ph L1N), .069430 (P2 OL1), .225311 (P2 L1N). For BF16, the Ph OL1 ordering
reverses: 5.252673 at lambda20 versus 5.246502 at lambda50, a decrease of .006170.
The other three BF16 losses increase. Claims about quality must name precision.

Qualified host medians decrease 1.78% (Ph OL1), 4.00% (Ph L1N), 1.07% (P2 OL1)
versus lambda20. These are between-process-group comparisons on one GPU, not
within-process paired lambda effects. All three have worse quality than Base
in both precisions: lower latency is a trade-off. This cohort does not establish
an improvement over the complete historical-lambda frontier.

P2 L1N lambda50 fails K050 on zero-based validation input 324 in every full
replicate. Maximum absolute error .75; relative L2 .00085601455 passes its .02
limit, and loss difference about 9.365e-7 passes .001. The failed criterion is
elementwise agreement with unchanged atol=.25/rtol=.02. All other checkpoints
qualify K050. Native graph/no-skip match native eager exactly across all 30
checkpoint/process checks per implementation.

P2 L1N raw K050 median .5253045 ms remains diagnostic and supports no speedup
claim. Its qualified native-graph latency .7224865 ms is slower than Base
.6814215 ms, with worse quality: Base dominates this point. The sparse path is
implicated by the passing no-skip control, but the underlying numerical cause
is not isolated. Passing controls share the same GPU, so this is not an isolated
hardware comparison.

## Caveats and sources

One seed/horizon; no robustness estimate. Methods differ in clipping/moments/
budget, not projection alone. Training statistics use FP16, inference uses BF16.
Peak reservation 7.34765625 GiB spans five checkpoints and is not per-model memory.
No retuning, extra clipping sweep, manuscript edit or promoted finding.

[Report](../results/REPORT.md), [checkpoint table](../results/checkpoint-metrics.csv),
[per-layer table](../results/per-layer-metrics.csv), [weights](../results/weight-statistics.csv),
[canonical training table](../results/training-checkpoints-complete.csv),
[canonical layers](../results/training-layers-complete.csv),
[qualification summary](../results/qualification-summary.json),
[failed block details](../results/qualification-details.json).
Generating scripts: [21_report.py](../inference/21_report.py),
[22_tables.py](../22_tables.py), [23_training_tables.py](../23_training_tables.py),
[31_qualification_details.py](../31_qualification_details.py).
Source/output hashes are in table provenance, sealed inventories and retrieval
receipts. [Provisional cost](../prelaunch/cost-closeout-001.json): USD12.33 with
the full USD.50 storage allowance, within USD22; posted billing is incomplete.
