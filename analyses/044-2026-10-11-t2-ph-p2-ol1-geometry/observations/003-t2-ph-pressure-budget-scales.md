# O003: T2/Ph pressure budget at 31M and 70M

Question: do the retained larger-model T2/Ph experiments contain the same OL1
pressure-budget trajectories, and how do those traces compare by threshold?

## Sources, method and coverage

Yes: all five thresholds (kappa 0/.01/.05/.1/.5) have complete scalar T2/Ph logs
at both sizes. Run054 supplies 31M; Run043 supplies 70M at 0/.01/.05/.1 and
Run046 supplies .5. Each completed condition has all 712 updates, no overflow
or skipped steps, and lambda=1, relative norm budget b=1, projection eps=1e-12.
The total is 7,120 optimizer boundaries. The retired 90-step Run054 kappa=.1
attempt is excluded in favor of the completed replacement; its identity remains
in the reduction's exclusion record.

Both sizes use six-layer random-initialized Pythia architectures, one-sided h/z
gates and pressure on six post-gate h tensors, equally weighted at 1/6. Within
each size all thresholds match initial parameter bytes and architecture revision.
Across sizes the initialization seed (1234), realized training order, MiniPile
and tokenizer cache identities, token budget (1,493,172,224), MB4/GAS256,
global batch 1,024 and sequence length 2,048 match. Width/FFN are 256/1,024 at
31M and 512/2,048 at 70M, so initial parameter vectors and architecture revisions
differ. The declared optimizer recipe is fused AdamW, betas (.9,.95), eps1e-8,
weight decay .1 excluding bias/LayerNorm, clipped task gradient norm 1,
dynamic FP16 and peak/minimum LR .001/.0001 with 1% warmup.

The collector verifies raw-event transfer SHA-256/byte identities, completed
manifests, topology, pressure capture sites/counts, code identities under the
recorded CRLF-to-LF normalization, common input protocol, and every boundary's
projection/cosine/trust-scale relationships. Global geometry uses 65 eligible
parameter tensors per condition, whose element counts differ between sizes.

The ordinate is `r/b=lambda*norm(w_safe)/(norm(u)+eps)/b`, after conflict
projection and before norm capping, group learning rates and decoupled weight
decay. All steps are plotted exactly, including the first zero-learning-rate
boundary. There is no smoothing, time pooling or cross-threshold median overlay.

## Caption and legend

**T2/Ph OL1 pressure budget on Pythia-31M and Pythia-70M.** (a) 31M; (b) 70M.
The common key identifies kappa 0 (charcoal solid circles), .01 (blue dashed
squares), .05 (orange dash-dot triangles), .1 (green dotted diamonds) and .5
(purple patterned dashes/downward triangles). Markers appear every 100
boundaries; all 712 recorded values are connected. Identical logarithmic
vertical limits contain the full observed range in both panels. The dotted
gray line at r/b=1 marks the norm cap. Lambda=b=1; one seed per size; all
boundaries, including the initial zero-learning-rate geometry, are retained.

## Result

The [numerical table](../results/PRESSURE-BUDGET-SCALES.md) gives median, final,
minimum/maximum ratios and integer cap counts for every condition. Median r/b
decreases with threshold within each size. At kappa 0/.01/.05/.1/.5, medians
are .164266/.146093/.126353/.119395/.022618 for 31M and
.142194/.135894/.108107/.084383/.015868 for 70M. All 70M medians are lower;
this does not imply pointwise ordering or that trajectories cannot cross.

Each size has 10/3,560 cap-active boundaries (0.281%), including five initial
zero-learning-rate boundaries. The large initial ratio is preserved rather
than omitted; cap-active zero-LR geometry does not move parameters.

## Caveats and verification

This comparison is descriptive: one seed, different historical sessions,
architecture widths and parameter-element counts. The global task-normalized
adaptive directions do not establish a scaling law, isolate a site effect,
guarantee validation-loss preservation or demonstrate a latency benefit.
Complete validation exists in the source runs, but this figure uses training
geometry rather than validation measurements. No manuscript narrative or
research finding is changed.

All ten plotted traces were checked against the raw-event ordinates and steps,
their threshold labels/color/marker mappings and the shared legend. The axes
contain every value without truncation. Poppler rendering and full-page visual
review passed; [QA](../data/pressure-budget-scales-visual-qa.json) records the
checks. [Full traces and provenance](../data/pressure-budget-scales.json) retain
source hashes, code identities, matching protocol and the excluded attempt.

Source script: [03_pressure_budget_scales.py](../03_pressure_budget_scales.py).
Figure: [PDF](../figures/03-t2-ph-31m-70m-pressure-budget-by-kappa.pdf).
Style reference: [O002](002-pressure-budget-by-kappa.md).
