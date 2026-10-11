# O002: Pressure-budget trajectories by kappa

Question: which kappa produces each individual pressure-budget trajectory in
panel (b) of the original Analysis044 geometry figure?

## Method and coverage

This companion reuses the ten audited conditions in [geometry.json](../data/geometry.json):
T2/Ph from Run041 at kappa 0/.01/.05/.1 and Run044 at .5, and T2/P2 from
Run070 at all five thresholds. Each trace contains all 712 optimizer boundaries,
including the first zero-learning-rate boundary, for 7,120 plotted values.
One initialization/data seed (1234) is represented; Ph training sessions are
historical. Lambda=1 and relative norm budget b=1 throughout.

The quantity is unchanged from the original panel:
`r/b=lambda*norm(w_safe)/(norm(u)+eps)/b`, with eps=1e-12, after removing
conflicting pressure components and before norm capping or group learning rates.
Each trace is plotted exactly as retained, with no smoothing, pooling or
pointwise-median overlay. Sources and the original PDF are hash-checked before
plotting; [companion provenance](../data/pressure-budget-provenance.json) records
the input reduction, reference PDF, new script and new PDF identities.

## Caption and legend

**OL1 pressure-budget trajectories by threshold on Pythia-14M.** (a) T2/Ph;
(b) T2/P2. Both panels share the same logarithmic vertical scale and optimizer
step range. The pre-cap ratio r/b compares the projected pressure direction
with the task direction relative to the declared budget. The dotted gray line
at 1 marks the norm cap. All 712 boundaries per trajectory are shown, including
the first zero-learning-rate boundary; lambda=b=1 and one seed are represented.
The common legend identifies kappa 0 (charcoal solid circles), .01 (blue dashed
squares), .05 (orange dash-dot triangles), .1 (green dotted diamonds), and .5
(purple patterned dashes with downward triangles). Markers appear every 100
recorded boundaries as an additional visual key; every boundary is connected.

## Result

| kappa | Ph median r/b | Ph final r/b | P2 median r/b | P2 final r/b |
|---:|---:|---:|---:|---:|
| 0 | 0.357087 | 0.418257 | 0.752072 | 0.910996 |
| 0.01 | 0.354303 | 0.436662 | 0.572948 | 0.613665 |
| 0.05 | 0.236379 | 0.344731 | 0.359860 | 0.440737 |
| 0.1 | 0.170250 | 0.187232 | 0.255482 | 0.324579 |
| 0.5 | 0.030033 | 0.029713 | 0.114584 | 0.130114 |

P2 has larger condition medians and final ratios at every threshold. Within
each family the condition medians decrease as kappa increases. This ordering
of medians does not imply that individual trajectories cannot cross. Ph's
kappa 0 and .01 traces nearly overlap through much of training, while their
distinct line/marker keys preserve their identities. The original numerical
table reports cap activity: 9/3,560 boundaries for Ph and 31/3,560 for P2.

## Caveats and verification

These are global adaptive-direction geometries. Ph averages six captured
tensors with weight 1/6 each; P2 averages twelve h/z tensors with weight 1/12
each. Their eligible parameter pools also differ (65/69 tensors). Comparing
them does not isolate z's contribution, demonstrate quality preservation or
establish a runtime benefit. A cap-active zero-learning-rate boundary does not
move parameters. One seed and different historical sessions limit inference.

All ten Matplotlib trajectories were checked point by point against their
source x/y values, threshold labels, color/marker mappings and common legend.
The shared axes contain every observed value without truncation. Poppler
rendering and full-page visual review passed; see the
[visual QA record](../data/pressure-budget-visual-qa.json). No new training,
measurement, manuscript narrative or finding was introduced.

Source script: [02_pressure_budget.py](../02_pressure_budget.py).
Figure: [PDF](../figures/02-t2-ph-p2-pressure-budget-by-kappa.pdf).
Original companion: [O001](001-t2-ph-p2-geometry.md).
