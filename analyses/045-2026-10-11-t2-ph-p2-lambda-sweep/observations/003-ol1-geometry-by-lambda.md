# O003: OL1 pressure budget and opposing component versus lambda

Question: how does OL1 geometry change across the four available λ values for
14M scalar T2/Ph and T2/P2 at fixed κ=0 and relative budget b=1?

Sources: Run071 supplies λ=1.5/2/5; Run041 supplies Ph λ=1 and Run070 supplies
P2 λ=1. Each retained manifest/event inventory is hash-checked. Every recorded
optimizer boundary passes the existing adaptive geometry/projection/cap audit,
and λ=1 traces match Analysis044 exactly. See
[traces, quantiles and source hashes](../data/lambda-geometry.json) and
[numerical table](../results/LAMBDA-GEOMETRY.md).

Method and coverage: all 712 boundaries for each of eight conditions (5,696
total), including aligned zero opposing components and the first
zero-learning-rate boundary. Medians and 25th/75th percentiles are computed
within each condition, using linear quantile interpolation. Intervals describe
variation over optimizer boundaries; they are not confidence intervals or
uncertainty across training seeds. All models use the same random initial
parameter bytes, data-order seed, realized schedule and 712-update budget.

The opposing component keeps Analysis044's definition:
`100*max(0,-dot(u,w))/(||u||²+eps)`, where w is the unweighted preconditioned
pressure gradient. This is the removed component relative to task-direction
norm, before multiplying by λ, applying the cap or scaling by learning rate.
The separate λ-weighted alternative equals λ times this value and is retained
in the companion table/JSON; it is not substituted into panel (a).
The pressure-budget ratio is `r/b=λ||w_safe||/(||u||+eps)/b`, after projection
and before the cap/LR. Both use the global eligible parameter pool and exclude
decoupled weight decay.

Figure caption: **OL1 geometry versus λ at κ=0 on Pythia-14M.** (a) Unweighted
removed opposing component, as a percentage of task-direction norm.
(b) Pre-cap pressure/task norm ratio r/b, including λ. Markers show medians;
bars span the IQR of all 712 boundaries. Teal circles/dashed lines denote Ph;
orange diamonds/solid lines denote P2. Both x axes use the actual numerical
λ values 1, 1.5, 2 and 5. The dotted budget line is b=1. Lines connect measured
summaries as a visual guide; they do not interpolate a training trajectory.
Rare extrema are not the plotted estimand; full traces and the raw-ratio
maximum remain available in the JSON and existing OL1 table.

Result: Ph median r/b rises 0.3571→0.4643→0.7441→0.9408 with λ=1/1.5/2/5.
At λ=5 its IQR is 0.6305–1.3531 and 313/712 boundaries are capped. P2 median
r/b is nonmonotonic, 0.7521→0.7487→0.6324→0.7622; cap counts at the three
new weights are 60, 5 and 11. These separately trained models have different
learned gradients and Adam states, so their ratios need not scale linearly
with λ.

Ph's unweighted opposing-component medians are 1.9400%, 2.2380%, 2.2299% and
1.8057%. P2's decline from 1.5086% to 0.9446%. Multiplying by λ gives larger
λ=5 weighted medians of 9.0286% and 4.7232%, respectively, but neither is the
post-cap applied correction. Projection and relative budget do not imply
validation-loss preservation; the corresponding canonical losses worsen.

Limits: one seed; historical Ph λ=1 was trained on H100 while the new models
used separate A100 workers. Ph averages six h tensors/65 eligible parameter
tensors; P2 averages twelve h/z tensors/69. Cross-recipe differences do not
isolate z pressure. This is training geometry, independent of the numerical
failure of the post-hoc Blackwell sparse implementation; it establishes no
runtime gain or new manuscript finding.

Verification: all raw opposing/budget traces, quantiles, exact λ positions,
plotted medians and IQR endpoints reconcile with source events. Both complete
one-page PDFs pass source/output hash checks and Poppler visual review.
[Numerical verification](../data/figure-verification.json);
[visual QA](../data/figure-visual-qa.json).

Source script: [04_lambda_geometry.py](../04_lambda_geometry.py).
Figure: [PDF](../figures/02-14m-t2-ph-p2-ol1-by-lambda.pdf).
