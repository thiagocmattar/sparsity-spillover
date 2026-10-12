# O001: higher OL1 lambda at kappa zero

Scope note, 12 October: this observation and the original ten tables retain
Run071's historical Blackwell measurements. Updated qualified RTX5090 K050
latencies from Run072 are covered by [O002](002-latency-quality-grid.md) and
[O004](004-lambda-quality-latency.md), with separate coordinate tables. The
failure statements below describe Run071, not the replacement figure cohort.

Question: how do λ=1.5, 2 and 5 change loss, layerwise h/z activation sparsity,
MMA bypass, latency and pressure-budget use for 14M T2/Ph and T2/P2 relative
to the retained λ=1 models?

Method: read the completed Run071 training artifacts and nine complete benchmark
processes; reconcile them with Runs041/070/004 controls through the frozen
benchmark input manifests. Verify hashes, coverage, checkpoint identities,
matched initialization/order/budget and source-report values. Pool integer
activation and MMA counts before computing rates. Keep canonical FP16 and
candidate-path BF16 diagnostics separate. Calculate qualified native ratios
from matched input/pass samples, preserving the three process results. No
new GPU computation or tolerance change is made.

Coverage: six new models, two λ=1 controls and Base; one initialization/data-order
seed (1234), 712 updates each. Quality and counters use all 500 documents / 338
complete T=2048 blocks, excluding the 1,444-token tail. Latency uses BF16,
B=1/T=2048, all 50,304 logits, resident input on one RTX PRO 6000 Blackwell:
64 inputs × seven passes × three processes per lambda group. Setup and staging
are excluded; recurring sparse machinery and logits are included.

Table legend/caption: lower cross entropy is better. Layer indices are 0–5.
Zero rates and near-zero mass use named activation ports and count denominators.
MMA bypass is bypassed/(issued+bypassed), including SIMT substitution and padded
work. R_block/R_model measure logical zero products; R_model,max is an analytic
selected-topology reach ceiling. None is a latency gain. Native graph timings
qualify; all K050/no-skip timing and operand-counter rows describe an
unqualified implementation. A dash marks missing evidence, not zero.

Result: canonical loss rises from 5.128602 to 5.192614 across Ph λ=1→5 and
from 5.276822 to 5.372015 across P2 λ=1→5. Every new model has worse canonical
loss than its recipe's λ=1 control. BF16 native loss has a different ordering
at P2 λ=1.5/2 (5.300799/5.297795), so the monotonic statement is restricted
to canonical FP16 quality.

Pooled BF16 h sparsity/MMA bypass rise from 93.14%/3.02% to 98.09%/24.32% for
Ph λ=1→5. P2 z sparsity/MMA bypass rise from 93.62%/35.78% to 98.06%/78.16%.
The changes are not uniform across layers: Ph λ=5 h bypass ranges from 1.77%
in layer 0 to 42.34% in layer 1. Its z zero rate is only 34.82% in layer 0
despite a pooled 65.63%. P2 λ=5 z bypass spans 32.40–97.98%; its h bypass
remains 7.37% pooled. Ph z bypass is nonmonotonic (0.03%, 0.00%, 1.11%,
0.45% at λ=1/1.5/2/5; rounded values can hide small positive counts).

All new native graph medians are 0.662123–0.673593 ms. Matched λ=1/native
paired ratios are 0.999088–1.001204, close to unity. Best qualified Base/new
native ratios are 0.950705–0.952453, so the new native models are slower than
Base on this workload. Ph has lower canonical loss than Base, while P2 has
higher canonical loss; the checkpoints have different gates and quality.
Faster K050 medians (0.581378–0.624558 ms) cannot establish useful acceleration
because every checkpoint/process fails sparse numerical qualification.

Ph λ=5 caps 313/712 boundaries (43.96%). P2 cap counts are 60/712, 5/712 and
11/712 at λ=1.5/2/5. Raw ratio medians are not simply proportional to λ
across separately trained models; their learned gradients and Adam state also
differ. The retained evidence does not isolate the cause of those trajectories.

P2 λ=5 R_model=6.0761% exceeds h/z R_model,max=5.3471% because the measured
numerator also credits zero operands in untargeted operations; causal PV
opportunity alone is 10.8749%. This is count accounting, not exceeding an
observed-runtime bound.

Caveats: one seed and one benchmark GPU/workload; historical training sessions
and Ph λ=1 training hardware differ. Ph/P2 change both target normalization and
the eligible global parameter pool, so they do not isolate z pressure. Base
canonical z was not captured. Sparse failure cause remains unknown; small
aggregate loss/L2 errors do not make the failed elementwise logits acceptable.
Gradient summary intervals reflect updates, not replicate uncertainty. No
manuscript conclusion or new finding is promoted.

Source scripts: [01_tables.py](../01_tables.py), [sources.py](../sources.py),
[02_verify_tables.py](../02_verify_tables.py).
Evidence: [tables and source hashes](../data/tables.json),
[verification](../data/verification.json), [overview](../results/SUMMARY.md),
[original Run071 report](../../../runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda/results/REPORT.md).
