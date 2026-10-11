# Analysis044: T2/Ph versus T2/P2 OL1 geometry at 14M

Status: complete. The user requested a figure like the manuscript's
`18-14m-70m-ol1-geometry.pdf`, showing T2/Ph and T2/P2. This local analysis
uses the same two-panel definitions and visual structure. Seven focused tests
passed, all 7,120 retained optimizer boundaries passed the executed-geometry
audit, and the PDF was rendered with Poppler and visually reviewed.

Start with the [figure](figures/01-t2-ph-p2-ol1-geometry.pdf),
[numerical table](results/REPORT.md), [observation and caption](observations/001-t2-ph-p2-geometry.md),
or [full reduction and provenance](data/geometry.json).

The companion [pressure-budget figure by kappa](figures/02-t2-ph-p2-pressure-budget-by-kappa.pdf)
separates T2/Ph and T2/P2 into two panels, identifying all five unsmoothed
trajectories with the same color, line style and marker key in both panels.
All 7,120 plotted ordinates match the retained traces exactly; shared axes
contain their full range. Rendered visual review passed. Its
[observation and caption](observations/002-pressure-budget-by-kappa.md),
[provenance](data/pressure-budget-provenance.json) and
[visual QA](data/pressure-budget-visual-qa.json) are retained separately.

The [31M/70M T2/Ph companion](figures/03-t2-ph-31m-70m-pressure-budget-by-kappa.pdf)
extends the pressure-budget view to the larger models, with one panel per size
and the same five-kappa key and logarithmic axes. Run054 supplies the completed
31M cohort; Runs043/046 supply 70M. All ten conditions have 712 audited updates,
lambda=b=1 and no overflow/skipped steps. The retired 31M partial attempt is
excluded in favor of its completed replacement. All 7,120 plotted values match
the raw events exactly; rendered visual review passed. See the
[table](results/PRESSURE-BUDGET-SCALES.md),
[observation and caption](observations/003-t2-ph-pressure-budget-scales.md),
[full traces and provenance](data/pressure-budget-scales.json) and
[visual QA](data/pressure-budget-scales-visual-qa.json). This extension uses only
retained evidence, with no new training or cloud work.

The [sparsity and MMA-bypass table](results/SPARSITY-MMA.md) covers T2/Ph at
14M/31M/70M and T2/P2 at 14M, all five kappas. It uses exact-zero BF16 runtime
operands and MMA counters from the same full-validation pass for each checkpoint,
pooling integers across all six layers. The [count/provenance record](data/sparsity-mma.json)
retains per-layer counts and checkpoint identities; [O004](observations/004-sparsity-mma-table.md)
documents precision, kernel differences and the SIMT/padded-MMA denominator.
Two focused tests passed; all 80 displayed percentages and 92 source identities
were verified. See the [verification record](data/sparsity-mma-verification.json).

## Scope and sources

The exact retained scalar T2/Ph cohort used in Run070's latency comparison
supplies Ph: Run041 at kappa 0/.01/.05/.1 and Run044 at .5. Run070 supplies
the five fresh T2/P2 models. Both have one-sided h/z gates, random initial
parameter bytes, seeds 1234, identical realized data schedule, 712 updates,
1,493,172,224 input tokens, and the same recorded optimizer mapping. Lambda and
relative norm budget are 1; projection epsilon is 1e-12.

The analysis verifies completed manifests, source-event transfer hashes,
Run070's frozen Ph manifest identities, pressure captures, executed geometry
code hashes and matched initialization/schedule/optimizer/model identities.
Every accumulated boundary is present, including the first zero-learning-rate
boundary. No training, evaluation, timing or cloud resource was started.

## Definitions and plotting

For the global eligible-parameter Adam task direction u and unweighted
preconditioned pressure direction w, panel (a) uses
`100*max(0,-dot(u,w))/(norm(u)^2+eps)` before the cap and group learning rates.
The normalization is the task-direction norm, rather than the pressure norm.
Markers are medians; bars span the 25th-75th percentiles of all 712 boundaries,
including aligned zero values. These are empirical training-step intervals,
not confidence intervals or uncertainty across seeds.

P2 at kappa .5 has 481/712 aligned zero components, giving an exact zero median
and lower quartile. A pure logarithmic axis cannot display those values.
Panel (a) therefore preserves them at zero on a symmetric-log axis with a
shaded linear region below .001 percent. Other positive values retain the
logarithmic structure of the reference. Threshold positions are categorical.

Panel (b) shows `r/b=lambda*norm(w_safe)/(norm(u)+eps)/b`, after conflicting
component removal and before the norm cap. Faint curves are the five individual
threshold traces; bold curves are their unsmoothed pointwise medians. The dotted
line is the norm cap. All five traces retain all 712 boundaries.

## Interpretation limits

Ph averages six captured h tensors with weight 1/6 each; P2 averages twelve
h/z tensors with weight 1/12 each. The globally eligible parameter pool also
changes from 65 to 69 tensors. This is a comparison of the two implemented
objectives and their different pools, rather than an isolated z contribution.
Historical Ph training sessions differ from Run070. One seed and adaptive
geometry do not establish statistical significance, validation-loss safety,
site-specific sparse susceptibility or a runtime gain. The new figure's
caption and numerical result remain analysis-owned; no manuscript conclusion
or finding is promoted.

## Reproduce

```powershell
.venv/Scripts/python.exe analyses/044-2026-10-11-t2-ph-p2-ol1-geometry/01_geometry.py
.venv/Scripts/python.exe analyses/044-2026-10-11-t2-ph-p2-ol1-geometry/02_pressure_budget.py
.venv/Scripts/python.exe analyses/044-2026-10-11-t2-ph-p2-ol1-geometry/03_pressure_budget_scales.py
.venv/Scripts/python.exe analyses/044-2026-10-11-t2-ph-p2-ol1-geometry/04_sparsity_mma_table.py
.venv/Scripts/python.exe -m pytest -q analyses/044-2026-10-11-t2-ph-p2-ol1-geometry/test_geometry.py analyses/021-2026-09-10-training-results-figures/test_ol1_geometry.py
.venv/Scripts/python.exe -m pytest -q analyses/044-2026-10-11-t2-ph-p2-ol1-geometry/test_sparsity_mma.py
```

The reference PDF and builder, retained source manifests/events, executed-code
identities, complete traces and PDF digest are recorded in `data/geometry.json`.
Visual review is recorded in [data/visual-qa.json](data/visual-qa.json).
