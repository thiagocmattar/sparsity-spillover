# Numerical qualification failures

Per-block elementwise logits require atol=0.25, rtol=0.02; relative L2≤0.02 and full-validation |Δ loss|≤0.001 are additional criteria. All 45 checkpoint/process combinations pass the aggregate L2/loss limits but fail the candidate elementwise criterion. Native eager/graph qualify; candidate and no-skip fail. Counts below are candidate failed-block min–max across three full processes. Maximum absolute error is an extremum, not the tolerance itself. The numerical cause remains unresolved.

| Group λ | Recipe | Model λ | Native graph | K050 | K050 failed blocks | Maximum absolute logit error | Maximum relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5 | T2/Ph | 1.5 | passed 3/3 | failed 3/3 | 127–127/338 | 1.1250 | 0.004846 |
| 1.5 | T2/P2 | 1.5 | passed 3/3 | failed 3/3 | 336–336/338 | 4.0000 | 0.007620 |
| 1.5 | T2/Ph | 1 | passed 3/3 | failed 3/3 | 152–152/338 | 1.2500 | 0.004768 |
| 1.5 | T2/P2 | 1 | passed 3/3 | failed 3/3 | 336–336/338 | 4.2500 | 0.008740 |
| 1.5 | Base | 0 | passed 3/3 | failed 3/3 | 48–48/338 | 0.7500 | 0.003400 |
| 2 | T2/Ph | 2 | passed 3/3 | failed 3/3 | 235–235/338 | 1.3750 | 0.005045 |
| 2 | T2/P2 | 2 | passed 3/3 | failed 3/3 | 335–335/338 | 3.8125 | 0.007941 |
| 2 | T2/Ph | 1 | passed 3/3 | failed 3/3 | 152–152/338 | 1.2500 | 0.004768 |
| 2 | T2/P2 | 1 | passed 3/3 | failed 3/3 | 336–336/338 | 4.2500 | 0.008740 |
| 2 | Base | 0 | passed 3/3 | failed 3/3 | 48–48/338 | 0.7500 | 0.003400 |
| 5 | T2/Ph | 5 | passed 3/3 | failed 3/3 | 183–183/338 | 1.8125 | 0.005552 |
| 5 | T2/P2 | 5 | passed 3/3 | failed 3/3 | 326–326/338 | 5.1875 | 0.006482 |
| 5 | T2/Ph | 1 | passed 3/3 | failed 3/3 | 152–152/338 | 1.2500 | 0.004768 |
| 5 | T2/P2 | 1 | passed 3/3 | failed 3/3 | 336–336/338 | 4.2500 | 0.008740 |
| 5 | Base | 0 | passed 3/3 | failed 3/3 | 48–48/338 | 0.7500 | 0.003400 |
