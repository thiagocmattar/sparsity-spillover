# Observation001: lambda trades quality for sparsity differently in OL1 and L1N

## Question

Across the complete measured 14M T2/Ph and T2/P2 OL1/L1N cohort, how do
validation loss, h/z exact-zero sparsity and h/z K050 MMA bypass vary with lambda?

## Method and coverage

[01_summary.py](../01_summary.py) consolidates the retained Run073-076 checkpoint
and per-layer CSV tables. It verifies all 50 rows against integer counters,
deduplicates exactly matching references and retains 28 recipe/lambda points
plus native Base. Each recipe has lambda={1,1.5,2,5,10,20,50}; all gated models
use kappa_h=kappa_z=0 and712 updates, model/data seeds1234 and matching random
initialization and realized schedule. See the [README](../README.md) for
optimizer/pressure definitions and training comparison limits.

All500 MiniPile validation documents contribute338 complete2048-token blocks:
692224 input tokens and691886 predictions;1444 tail tokens are excluded.
Canonical loss uses FP16. Sparsity and MMA diagnostics use BF16 benchmark
operands/counters. Sum exact-zero hits/elements and bypassed/total MMA atoms
across all six layers, then divide. No mean of layer percentages is used.
Unrounded values and integer counts are in [metrics.csv](../results/metrics.csv);
[provenance](../data/provenance.json) records source/output SHA256 identities.

## Caption and legend

**Figure1. The measured14M pressure sweep at kappa_h=kappa_z=0.** A single
five-panel figure shows (a) FP16 complete-validation cross-entropy (lower is
better), (b,c) BF16 h/z exact-zero sparsity, and (d,e) BF16 h/z K050 MMA bypass.
Every panel uses lambda on a logarithmic X axis with all seven measured values
labeled. Blue denotes T2/Ph, orange T2/P2; solid circles denote OL1, dashed
squares L1N. Dotted gray lines show the lambda-independent native Base.
Percentage panels show the full0-100% range; loss uses the observed-range scale.
Lines guide the eye between measured weights; they are not fitted trajectories.
Open squares at lambda50 in the bypass panels denote T2/P2 L1N's numerically
unqualified K050 diagnostic. All curves are one-seed checkpoint observations;
no seed-level uncertainty interval is available.

## Result

- T2/Ph OL1 loss increases from5.128602 at lambda1 to5.241145 at50, while h
  exact zeros rise93.14% to99.59% and h MMA bypass3.02% to76.48%.
- T2/Ph L1N has its lowest observed loss at lambda1.5 (5.115077). At50 its
  loss is5.862928, h zeros99.96% and h bypass98.37%. Its z zeros fall from
  66.12% at1 to53.85% at50; z bypass stays below0.23% across this grid.
- T2/P2 increases sparsity and bypass at both sites as lambda rises. At50,
  OL1 has loss5.638694, h/z zeros98.64/99.38% and bypass38.73/93.57%; L1N
  has loss5.895886, zeros99.53/99.76% and diagnostic bypass75.74/99.32%.
- Native Base loss is5.208583. Ph OL1 at1/1.5/2/5 and Ph L1N at1/1.5/2
  have lower measured loss; all P2 points have higher loss. Larger scalar
  sparsity alone does not imply a proportionate increase in MMA bypass.

## Caveats and nonclaims

L1N and OL1 differ in clipping, Adam moments, preconditioning, projection and
the OL1 cap; equal lambda is a whole-method comparison, not an isolated test
of projection or equal effective pressure. Ph/P2 also change the objective's
site normalization. This one-seed, fixed-horizon grid does not establish
robustness, causality of spillover or a scaling law. Training hardware/session
differences remain; the reduction does not pool latency across RTX5090 sessions.

T2/P2 L1N lambda50 K050 fails the elementwise-logit gate at zero-based input324
in all three replicates. Its MMA counters remain diagnostic and are explicitly
marked. Native loss remains a valid separate checkpoint measurement. MMA
bypass includes SIMT substitution/padding and establishes no runtime gain.
FP16 and BF16 loss ordering can differ (including Ph OL1 lambda20 versus50);
this figure consistently uses canonical FP16 loss. Rounded0.00% rates need not
be exactly zero. No manuscript edits or finding promotion accompany closeout.

## Outputs and verification

- [Publication PDF](../figures/01-14m-lambda-loss-sparsity-mma.pdf).
- [Requested recipe-by-lambda table](../results/SUMMARY.md).
- [Source script](../01_summary.py).

Count pooling, repeated controls and complete cohort checks run during
generation. The PDF is rendered with Poppler for visual review; the retained
[QA receipt](../data/figure-qa.json) records its hash and panel/point coverage.
