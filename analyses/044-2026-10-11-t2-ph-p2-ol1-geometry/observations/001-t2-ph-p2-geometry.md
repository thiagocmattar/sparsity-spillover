# O001: T2/Ph versus T2/P2 OL1 geometry

Question: how do the removed opposing component and pressure-budget trajectories
differ between h-only and joint h/z pressure under scalar T2 at 14M?

## Method and coverage

The sources are the same retained Ph models compared with Run070: Run041 at
kappa 0/.01/.05/.1, Run044 at .5, and all five Run070 P2 models. Ten conditions
provide 7,120 audited accumulated optimizer boundaries. Each includes all 712
steps, with one initialization/data seed 1234 and the first zero-learning-rate
boundary. Initial parameter bytes, realized data order, input-token budget,
architecture, gate operator and optimizer mapping are matched; historical
training sessions differ. Lambda=b=1 and eps=1e-12 throughout.

The reducer checks source-event transfer hashes, frozen Ph identities, pressure
capture names/counts, executed geometry-code identities and every logged
projection, stabilized cosine, ratio and trust-scale relationship. The
[full reduction](../data/geometry.json) retains source hashes and all traces.
The [table](../results/REPORT.md) reports medians/IQRs and integer cap counts.

## Caption and legend

**OL1 geometry for T2/Ph and T2/P2 on Pythia-14M.** (a) Median removed opposing
component, `100*rho_opp`, with `rho_opp=max(0,-dot(u,w))/(norm(u)^2+eps)`.
Bars span the 25th-75th percentiles over all 712 optimizer boundaries, including
aligned zeros. These intervals describe variation along training, not seed
uncertainty. The shaded axis region is linear below .001 percent; the remainder
uses a logarithmic scale. The exact zero P2 median at kappa .5 is displayed at
zero. Threshold positions are categorical. (b) Pre-cap pressure/task norm ratio
r/b, after conflict projection: faint curves show individual thresholds and
bold curves their unsmoothed pointwise median. The dotted line marks the norm
cap. Teal dashed circles denote T2/Ph; orange solid diamonds denote T2/P2.

## Result

P2 has a larger median r/b at all five thresholds: .7521/.5729/.3599/.2555/.1146,
versus Ph's .3571/.3543/.2364/.1702/.0300. All these condition medians are below
the norm cap. Cap activity remains uncommon: 31/3,560 boundaries (0.871%) for
P2 versus 9/3,560 (0.253%) for Ph, including each zero-LR first boundary.

P2's median removed/task component is lower at kappa 0/.01/.05, nearly equal
at .1, and zero at .5. At .5, P2 has 481/712 exact zero components versus Ph's
93/712; the P2 IQR is [0, .08915] percent and Ph's is [.00605, .03078]. The
zero median does not mean projection is never applied or all pressure is absent.

## Caveats and manuscript association

These are global adaptive-direction measurements. Ph averages six tensors
(each weighted 1/6); P2 averages twelve (each 1/12), diluting h's objective share
while adding z. The eligible global parameter pool changes from 65 to 69
tensors. The denominator and objective therefore both change. The comparison
does not isolate z's gradient contribution or prove site-specific resistance.
The removed component is normalized by the task direction, not by pressure
norm; it is neither a fraction of pressure energy nor a count of coordinates.

A cap-active zero-LR boundary describes geometry rather than a parameter move.
One seed, different historical sessions and these objective/pool changes limit
causal claims. OL1 geometry does not guarantee validation-loss preservation or
demonstrate a speedup; those separate Run070 results remain in its report.

The user requested the visual style and definitions of manuscript Figure
`fig:ol1-geometry`. This new two-family figure is linked from Run070's report;
no manuscript narrative or finding is promoted.

Source script: [01_geometry.py](../01_geometry.py).
Figure: [PDF](../figures/01-t2-ph-p2-ol1-geometry.pdf).
Reference builder: [Analysis024/29_ol1_appendix.py](../../024-2026-09-17-h-only-kernel-latency/29_ol1_appendix.py).
