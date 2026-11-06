# Low-threshold T2/Ph execution on RTX 5090

## Question and scope

Can exact execution of the existing 31M and 70M T2/Ph checkpoints improve
complete-forward latency at the lower thresholds, without changing their loss?
This addresses the paper's cross-scale quality/latency frontier and execution
appendix. It does not test a new training intervention or repair the quality
penalty relative to Base. The manuscript has not been changed.

The final manuscript frontier uses an older 70M implementation, opt073 from
Run045. Run051's later `sparse_c` is the stronger retained comparator and already
improves on native PyTorch. Gains against the older figure alone are not novel
kernel evidence. At 31M the previous implementation is Run054's joint h/z path.

## 31M result: efficient fallback repairs the old implementation

All twelve h/z sites selected `dense_dot`. Neither new sparse family nor the
historical union candidates cleared the confirmation rule. The resulting route
is numerically identical to native eager on every measured 31M logit: maximum
absolute error, relative L2 and pooled loss difference are zero over six
checkpoints, 338 blocks and three processes (6,084 block evaluations).

At kappa=0, native PyTorch takes 0.950997 ms, the previous joint implementation
0.963710 ms, and the selected route 0.639938 ms. This is 1.4861x versus native
PyTorch on the same checkpoint (conditional paired 95% interval 1.4851-1.4867x),
or a 32.71% latency reduction. It is also about 29.8% below native Base
(0.911776 ms), but only about 2.4% below efficient dense Base (0.655680 ms).
The selected checkpoint's BF16 loss is 4.691256 versus Base's 4.567768. The
checkpoint-quality penalty remains; execution did not repair it.

The selected route and matched dense control are the same algorithm here:
their measured ratio is 0.99954x with interval 0.99906-1.00026x. No-skip and
branch-ablation routes also collapse to this dense fallback. Their small timing
differences do not establish a sparse effect. The practical win is replacing
the inefficient previous projection implementation with efficient dense
execution, within the existing optimized scaffold.

Four-replay CUPTI profiles at kappa=0 localize the bottleneck. The previous h/z
stage costs 417.783 microseconds, including 18.007 microseconds of row inspection
and 399.775 microseconds of joint projection/combination. The replacement costs
98.095 microseconds including both projections and combination. GPU-active total
falls from 940.532 to 620.484 microseconds. The unchanged vocabulary head costs
223.151 microseconds in the replacement profile, 35.96% of GPU-active time;
h/z accounts for 15.81%. These are instrumented kernel durations, not additive
fractions of the primary host-latency measurement.

## 70M result: existing union kernels remain strongest

The frozen policy selects historical `union_m8`, `union_m4`, `union_m16` and
`union_m16` at h layers 1, 2, 3 and 4 respectively (zero-based). h layers 0/5
and every z site stay dense; z.2 uses `dense_dot` and the others `dense_fused`.
Neither newly implemented sparse family wins the minimax selection. Packed
variants do beat dense at some 70M sites, but the historical union candidate
is better under the selection rule. This is not a claim that every new
candidate is slower than dense everywhere.

At kappa=0, selected latency is 1.193360 ms versus native PyTorch's 1.653125 ms
and the previous Run051 route's 1.198821 ms. The latter improvement is only
0.456% (speedup 1.00458x, conditional paired 95% interval 1.00415-1.00499x).
At kappa=.01 the reduction versus previous is 0.246% (1.00247x,
interval 1.00188-1.00307x). At .05/.1/.5 latency increases by 0.512%, 1.008%
and 1.528% respectively. None meets the 5% full-model improvement target over
the strongest retained implementation. These small low-threshold gains are
policy changes among existing kernels, not a successful new sparse family.

The selected kappa=0 checkpoint has loss 4.136329 versus Base's 4.107690. It is
25.75% faster than native Base (1.607152 ms), but only 3.90% faster than the
strongest qualified Base route (Run051, 1.241784 ms). That Base route retains
its efficient native h/z fallback when gates are absent; the newly selected
dense Base route at 1.270828 ms is a weaker reference and must not replace it
in a practical claim. The largest selected-versus-native pooled loss difference
across the 70M cohort is 0.000039669, below .001. Maximum logit absolute error
is .5 and maximum relative L2 is .0010043; every elementwise relative/absolute
gate and every full-validation loss check passes. The absolute error alone is
not the qualification threshold.

At kappa=0, the four selected sparse h projections bypass 92.05% of padded work
relative to their own same-tiling dense execution. Their remaining padded work
is 15.90% of ideal dense products for those projections, because narrow row
groups incur padding. They cover 53.33% of logical dense h/z projection products,
not 53.33% of the complete model. Full-forward latency falls only 3.59% against
the matched efficient dense control (1.237748 ms). The no-skip contrast is
1.2555x, a much weaker diagnostic comparison. Thus a large work bypass and a
large no-skip speedup do not imply a large practical improvement.

## Complete checkpoint summary

All entries below are qualified, in milliseconds, with BF16 validation loss.
The seven-route, 84-cell table including ablations, process ranges, canonical
FP16 loss where available and Base ratios is in
[complete-results.md](../results/complete-results.md) and
[complete-results.csv](../results/complete-results.csv).

| Size | kappa | Selected loss | Native | Previous | Dense | Selected |
|---|---:|---:|---:|---:|---:|---:|
| 31M | Base | 4.567768 | .911776 | 1.049060 | .655680 | .655777 |
| 31M | 0 | 4.691256 | .950997 | .963710 | .639641 | .639938 |
| 31M | .01 | 4.703772 | .950303 | .957733 | .639063 | .639465 |
| 31M | .05 | 4.705319 | .950413 | .910354 | .639025 | .639413 |
| 31M | .1 | 4.759870 | .950658 | .851505 | .639201 | .639547 |
| 31M | .5 | 5.222517 | .950865 | .636580 | .639384 | .641187 |
| 70M | Base | 4.107690 | 1.607152 | 1.241784 | 1.270017 | 1.270828 |
| 70M | 0 | 4.136329 | 1.653125 | 1.198821 | 1.237748 | 1.193360 |
| 70M | .01 | 4.157411 | 1.652954 | 1.191844 | 1.237853 | 1.188913 |
| 70M | .05 | 4.200074 | 1.652748 | 1.166394 | 1.237425 | 1.172369 |
| 70M | .1 | 4.190055 | 1.652101 | 1.153889 | 1.236898 | 1.165522 |
| 70M | .5 | 4.846478 | 1.650146 | 1.129015 | 1.235841 | 1.146272 |

Threshold and quality are not monotonic: the 70M .1 checkpoint has lower loss
than .05. The 31M .5 selected route is also slower than previous in its mean;
the paired interval includes parity. The third-process selected-route increase
is retained rather than removed as an outlier. No threshold is dropped to
improve the apparent frontier.

## Mechanism: zeros, executable work and latency are different

Complete validation at kappa=0 has 94.59% exact h zeros and 74.72% exact z zeros
at 31M; at 70M these are 97.00% and 85.66%. Almost no complete rows are zero:
0.0430% of 31M h rows, 0.0415% of 70M h rows and zero z rows at either size.
This limits a whole-row bypass despite high scalar sparsity.

For 16-row groups, 98.22% of 31M h chunks and 98.64% of z chunks contain at
least one nonzero within their contiguous 16-feature span. At 70M the rates
are 89.73% and 93.81%. Contiguous-block lists therefore retain most chunks.
At 31M h.0 the checked post-hoc block-list candidate bypasses **zero** padded
products on the kappa=0 confirmation inputs and costs 32.223 microseconds versus
21.873 for dense. The extra representation does not buy arithmetic savings.

Shrinking row groups helps union support but introduces tensor-core row padding.
Counterfactual 31M validation work for GM4/BK32 has 81.76% same-tiling h bypass
and 60.95% z bypass, yet still costs 72.96% and **156.20%** of ideal dense product
positions respectively. GM16 avoids row padding but retains 36.42% of h union
features and 42.17% of z features. These are integer-histogram-derived work
estimates, not runtime measurements of rejected kernels or hardware counters.

The rejected 31M h.1 `packed_m8_n128` illustrates the difference directly.
During the original screen, its worst development latency ratio to dense was
.93572, but confirmation was .97766, missing the 5% promotion margin. In the
separate fixed-winner diagnostic at kappa=0, confirmation buffers show 89.33%
same-tiling bypass and remaining padded work of 21.34% of ideal dense. Host
latencies are 22.329 microseconds sparse, 40.652 no-skip and 21.789 dense:
1.821x against no-skip, but .976x against dense. The first development input's
CUPTI profile separately spends 4.552 microseconds converting and 4.840 consuming
the packed representation. Conversion is nearly half of those two kernels'
GPU-active time. That one-input profile must not be substituted for the pooled
confirmation host measurement or treated as a causal partition of it.

At 31M z.2, historical union skips 63.98% of same-tiling work on confirmation
inputs, yet costs 18.607 microseconds versus 15.584 dense. Its first-development
profile spends 2.528 microseconds converting and 4.248 consuming, versus 3.656
for dense. Conversely, 70M h.1 does amortize sparse overhead: 95.44% checked
bypass, 24.940 microseconds versus 40.348 dense on confirmation inputs. This
supports a site/shape-dependent interpretation rather than a scalar-zero-rate
rule. The data do not isolate memory traffic, occupancy or every source of
gather inefficiency, so those remain explanations to test, not measured causes.

## Rebuttal use

The new evidence supports three scoped statements: (1) the poor 31M frontier
is partly an implementation bottleneck that efficient dense fallback repairs;
(2) the stronger existing 70M implementation already captures most available
gain in this bounded search; and (3) measured work bypass is insufficient for
a practical speedup claim without conversion costs, padding, strong dense
references and complete-model timing. A claim that the new packed/block kernel
families established a new sparse frontier is not supported.

## Method and coverage

The twelve checkpoints are Base and T2/Ph at kappa 0, .01, .05, .1 and .5 for
each size. T2 means HZ; Ph is post-gate h-only orthogonal L1, lambda=budget=1.
The one-sided gates retain equality. h replaces GELU in T2; Base uses GELU with
no gates or pressure. The exact checkpoint paths, hashes, canonical FP16 losses,
cache identities and metadata are in [inputs.json](../provenance/inputs.json).
The historical initialization, optimizer and training budget are in the run
[README](../README.md). There was no retraining or new pruning approximation.

The bounded search contains 12 new packed-union/contiguous-block candidates,
three historical union candidates and three dense controls. All rebuild sparse
metadata on each forward. Training blocks 0:16 propose a per-site minimax choice
across kappa 0/.01/.05; blocks 64:80 only confirm or veto it. A sparse candidate
must be at least 5% faster than the fixed dense comparator at every threshold
and split. One policy per architecture is frozen across all five thresholds.
The validation set is not used for selection. Each size has 96 block/checkpoint
screen evaluations, 62,208 paired component timings and 1,296 aggregated
candidate cells.

The primary boundary is synchronized host latency for a CUDA Graph complete
forward, B1/T2048, BF16, all 50,304 vocabulary logits. Gates, conversion, indices,
projections and output writes are included. Compilation, static weight layout,
capture and equal input staging are excluded. Native eager is the numerical
anchor; native PyTorch graph is the application timing baseline. Previous,
efficient dense, selected policy, conversion-preserving no-skip, h-dense and
z-dense graphs form the other six routes. Native Base and optimized Base are
separate checkpoint comparisons, not within-checkpoint execution controls.

All conditions share RTX 5090 UUID
`GPU-b205002e-90c1-8333-806d-4cc4b112e733`, PyTorch 2.11.0+cu128 and Triton 3.6.0.
Three fresh processes use the same 64 randomly selected validation inputs,
seven paired passes and randomized mode order: 1,344 observations per cell,
84 cells and 112,896 host-latency observations. The second process round
reverses checkpoint order. Runtime seed is 2801 and timing seed is 2504.
Times are geometric means; figure bars span the three process means.

Numerical qualification covers all 500 MiniPile validation documents, 338
complete blocks, 692,224 input tokens and 691,886 predictions, excluding the
1,444-token tail. Every mode must be finite, satisfy per-logit
`abs(error) <= .25 + .02*abs(reference)`, relative L2 <= .02, and absolute pooled
loss difference <= .001. BF16 measured loss is distinct from the manuscript's
canonical FP16 loss. Small accepted numerical loss differences do not indicate
a quality improvement.

Paired intervals average seven log-ratios per input, then jointly resample
the 64 shared input identities and three processes (4,000 draws, seed 2514).
They are conditional on these checkpoints, inputs and this GPU; they do not
measure training-seed or hardware-population uncertainty. Cross-checkpoint Base
ratios use separate processes in the same session and are not paired intervals.

Full-validation diagnostics retain exact/near-zero counts at .001/.01, RMS/L2,
row/union/chunk occupancy and BF16 weight norms. Actual selected sparse buffers
are checked against an independent support oracle. Counts are pooled before
division. A separately declared post-hoc diagnostic applies the already frozen
development winner at each site to the original 96 training block/checkpoint
inputs, including rejected winners. It compares that candidate, its no-skip
control and the frozen dense control without retuning. CUPTI profiles use four
replays of the first development block per checkpoint/site. Their durations
are GPU-active measurements, never rescaled into host latency.

All 792 cloud operator checks passed; all 2,592 aggregated screen candidate
cells across both sizes were numerically qualified. All 84 final cells and all
144 post-hoc comparisons qualified. The post-hoc profiles at kappa=.05 contain
missing kernel events: 24 of 72 checkpoint/site profile sets are incomplete,
and their timing breakdowns are null. The 48 sets at kappa=0/.01 have all four
recorded launches per kernel. The primary host timing, work counters and
numerical checks are complete at .05. All 31M full-model profiles used above
also pass launch-count reconciliation.

## Figure caption and legend

[Figure 1: complete quality-latency cohort](../figures/01-complete-quality-latency.pdf).
MiniPile BF16 validation loss (X, lower is better) against complete-forward
CUDA Graph host latency in milliseconds (Y, lower is better), on one RTX 5090,
B1/T2048 and all 50,304 output logits. T2/Ph uses lambda=budget=1; Base has no
gates or pressure. All six checkpoints and seven implementation routes at both
sizes are retained. Colors identify native PyTorch, previous implementation,
efficient dense, selected policy, no-skip, h-dense and z-dense. Solid/filled
marks identify 31M; dashed/hollow marks identify 70M. Stars identify Base;
circles, squares, up/down triangles and plus markers identify kappa
0/.01/.05/.1/.5. Lines connect threshold order, not a fitted Pareto frontier.
Bars span three process geometric means, with 1,344 host observations per cell.
All routes pass full 338-block numerical qualification. Coincident routes share
markers, with selected policy drawn last; this includes dense-fallback aliases
and Base routes. The lower selected 31M curve does not establish a sparse gain.
No-skip and branch ablations are diagnostic controls. The figure uses measured
BF16 loss, not canonical FP16 manuscript loss.

## Interpretation limits

Nsight Compute is installed but the host driver denies hardware-counter access
(`ERR_NVGPUCTRPERM`). The retained work evidence consists of verified conversion
buffers, padded product-position counts and compiler/PTX records, not sampled
hardware MMA instructions. Same-tiling work bypass can be large while actual
padded work remains substantial relative to ideal dense arithmetic. The
no-skip control retains conversion but reads original gated X at full K; it
changes operand access and is not an isolated MMA-instruction ablation.

Training structure diagnostics observe operands from the previous implementation
used during screening; complete-validation structure diagnostics observe the
selected policy. Counterfactual packed-work estimates for rejected candidates
are labeled separately from runtime-buffer measurements. No memory-traffic
counter or model-wide hardware MMA total was measured. Training gradient/OL1
interaction is not reconstructed from inference.

The stopping criterion is the fixed 18-candidate search and numerical/full-model
confirmation. A negative result rejects these candidates under this workload;
it does not establish that all possible sparse kernels are uncompetitive.

## Sources and reproduction

The complete returned artifacts live in the run-local, Git-ignored
`transfer/verified-001/artifacts/`; the archive and per-member hash verification
receipt must accompany closeout. Original checkpoints remain locally retained.
Scientific deployment source identity is commit `f8fd1729`; post-hoc diagnostic
deployment is recorded separately at commit `a0a96d69`.

The archive is 20,724,429 bytes; every member passed SHA256 verification before
Pod deletion at 21:16:43 UTC on 6 November 2026. See
[retrieval receipt](../prelaunch/retrieval-001.json),
[completeness audit](../prelaunch/artifact-completeness.json),
[teardown receipt](../prelaunch/teardown-001.json) and
[billing closeout](../prelaunch/billing-closeout.json). Estimated new-resource
cost is USD4.07 including the failed infrastructure attempt; the then-current
USD2.85 ledger was incomplete, so the estimate is not a settled invoice. No
task-owned Pod or independent volume remains. Existing stopped Pods and shared
volumes were untouched. No further cloud experiment is running.

Reducers: [09_evidence.py](../report/09_evidence.py),
[11_structure.py](../report/11_structure.py),
[14_mechanism.py](../report/14_mechanism.py),
[15_profile31.py](../report/15_profile31.py).
Figure generator: [10_plot.py](../report/10_plot.py).
Each derived JSON retains source hashes and its generating script identity.
