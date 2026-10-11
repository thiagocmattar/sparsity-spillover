# Full-forward latency on RTX PRO 6000 Blackwell

Synchronized-host medians, ms; B=1, T=2048, BF16, all 50,304 logits. Resident input; recurring gates/detection/packing/logits included; equal staging, compile/capture/static preparation excluded. Each row pools 64 inputs×7 randomized paired passes×3 fresh processes = 1,344 samples/mode. Controls remain separate by lambda group; **K050 and h/z no-skip modes FAILED numerical qualification in every process.** Native eager and native CUDA graph qualified on all 338 blocks. The no-skip mode is a same-checkpoint custom-kernel diagnostic, not the native application baseline.

| Benchmark λ group | Recipe | Model λ | Native eager ms | Native graph ms | K050 ms (unqualified) | No-skip ms (unqualified) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5 | T2/Ph | 1.5 | 1.705146 | 0.673593 | 0.624558 | 0.646354 |
| 1.5 | T2/P2 | 1.5 | 1.702816 | 0.672924 | 0.616863 | 0.655594 |
| 1.5 | T2/Ph | 1 | 1.702021 | 0.673163 | 0.631718 | 0.633328 |
| 1.5 | T2/P2 | 1 | 1.702151 | 0.673294 | 0.627964 | 0.641163 |
| 1.5 | Base | 0 | 1.463127 | 0.640849 | 0.667254 | 0.636154 |
| 2 | T2/Ph | 2 | 1.707711 | 0.662758 | 0.610693 | 0.642853 |
| 2 | T2/P2 | 2 | 1.706611 | 0.662123 | 0.597889 | 0.650869 |
| 2 | T2/Ph | 1 | 1.705241 | 0.662634 | 0.622123 | 0.626963 |
| 2 | T2/P2 | 1 | 1.704461 | 0.662108 | 0.616649 | 0.636309 |
| 2 | Base | 0 | 1.459677 | 0.630799 | 0.664713 | 0.630849 |
| 5 | T2/Ph | 5 | 1.695416 | 0.662939 | 0.591858 | 0.642864 |
| 5 | T2/P2 | 5 | 1.694646 | 0.662513 | 0.581378 | 0.651234 |
| 5 | T2/Ph | 1 | 1.694441 | 0.663033 | 0.622768 | 0.627234 |
| 5 | T2/P2 | 1 | 1.693046 | 0.662748 | 0.617574 | 0.636274 |
| 5 | Base | 0 | 1.457001 | 0.631659 | 0.664458 | 0.631754 |

# Qualified native paired latency ratios

Geometric mean of same-input/pass native host ratios (1,344 pairs), plus min–max across three process ratios. Values above 1 mean the new native model is faster than the named control; below 1 mean slower. Base native CUDA graph was the fastest qualified Base mode in every process. These compare checkpoints with different trained gates/quality; they are not an attribution of sparse execution. No sparse speedup is reported.

| Recipe | λ | λ=1 native / new native | Process range | Best qualified Base / new native | Process range |
| --- | ---: | ---: | ---: | ---: | ---: |
| T2/Ph | 1.5 | 0.999088 | 0.997561–1.000331 | 0.951168 | 0.949766–0.952438 |
| T2/P2 | 1.5 | 1.000199 | 1.000151–1.000256 | 0.952425 | 0.951901–0.953166 |
| T2/Ph | 2 | 1.001204 | 1.000353–1.002869 | 0.951778 | 0.950935–0.952457 |
| T2/P2 | 2 | 1.000351 | 0.999948–1.000592 | 0.952453 | 0.952089–0.953170 |
| T2/Ph | 5 | 0.999881 | 0.999681–1.000258 | 0.951781 | 0.951556–0.952161 |
| T2/P2 | 5 | 1.000241 | 0.996689–1.003725 | 0.950705 | 0.947247–0.952887 |

# Timing distributions, CUDA events and excluded setup

P90 uses linear interpolation at p×(n−1), over all 1,344 samples. Process range is the min–max of three host medians, not a confidence interval. Setup is each mode’s recorded graph/static preparation median in seconds and excludes prior environment installation/precompilation. eager means native PyTorch; native means native CUDA graph; candidate means K050 CUDA graph; no_skip means its h/z no-skip diagnostic.

| Group λ | Recipe | Model λ | Mode | Qualification | Host median ms | Host P90 ms | CUDA median ms | Process host median range ms | Excluded setup median s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5 | T2/Ph | 1.5 | eager | passed | 1.705146 | 1.743823 | 1.693504 | 1.696861–1.721741 | 0.000115 |
| 1.5 | T2/Ph | 1.5 | native | passed | 0.673593 | 0.679304 | 0.662896 | 0.657438–0.676739 | 0.202866 |
| 1.5 | T2/Ph | 1.5 | candidate | FAILED | 0.624558 | 0.632890 | 0.613888 | 0.609664–0.628304 | 0.488330 |
| 1.5 | T2/Ph | 1.5 | no_skip | FAILED | 0.646354 | 0.657090 | 0.635440 | 0.636084–0.651593 | 0.319556 |
| 1.5 | T2/P2 | 1.5 | eager | passed | 1.702816 | 1.739920 | 1.691232 | 1.695871–1.719931 | 0.000028 |
| 1.5 | T2/P2 | 1.5 | native | passed | 0.672924 | 0.678713 | 0.662432 | 0.656998–0.676013 | 0.008328 |
| 1.5 | T2/P2 | 1.5 | candidate | FAILED | 0.616863 | 0.624855 | 0.606112 | 0.601253–0.620398 | 0.319720 |
| 1.5 | T2/P2 | 1.5 | no_skip | FAILED | 0.655594 | 0.665553 | 0.644624 | 0.644263–0.660529 | 0.319417 |
| 1.5 | T2/Ph | 1 | eager | passed | 1.702021 | 1.739925 | 1.690592 | 1.695001–1.718701 | 0.000028 |
| 1.5 | T2/Ph | 1 | native | passed | 0.673163 | 0.678729 | 0.662640 | 0.657314–0.676263 | 0.008531 |
| 1.5 | T2/Ph | 1 | candidate | FAILED | 0.631718 | 0.640054 | 0.620960 | 0.616283–0.635853 | 0.314782 |
| 1.5 | T2/Ph | 1 | no_skip | FAILED | 0.633328 | 0.641225 | 0.622656 | 0.620923–0.637184 | 0.317422 |
| 1.5 | T2/P2 | 1 | eager | passed | 1.702151 | 1.739000 | 1.690544 | 1.693636–1.718376 | 0.000037 |
| 1.5 | T2/P2 | 1 | native | passed | 0.673294 | 0.678686 | 0.662656 | 0.656973–0.676144 | 0.008453 |
| 1.5 | T2/P2 | 1 | candidate | FAILED | 0.627964 | 0.636410 | 0.617312 | 0.611434–0.632114 | 0.319632 |
| 1.5 | T2/P2 | 1 | no_skip | FAILED | 0.641163 | 0.650656 | 0.630416 | 0.629519–0.646348 | 0.316354 |
| 1.5 | Base | 0 | eager | passed | 1.463127 | 1.495162 | 1.451488 | 1.455872–1.476526 | 0.000023 |
| 1.5 | Base | 0 | native | passed | 0.640849 | 0.646471 | 0.630144 | 0.625859–0.643328 | 0.009473 |
| 1.5 | Base | 0 | candidate | FAILED | 0.667254 | 0.679750 | 0.656304 | 0.657654–0.672599 | 0.313229 |
| 1.5 | Base | 0 | no_skip | FAILED | 0.636154 | 0.647113 | 0.625184 | 0.625113–0.641413 | 0.314391 |
| 2 | T2/Ph | 2 | eager | passed | 1.707711 | 1.739965 | 1.696448 | 1.702281–1.710461 | 0.000117 |
| 2 | T2/Ph | 2 | native | passed | 0.662758 | 0.677665 | 0.650976 | 0.658793–0.675178 | 0.200811 |
| 2 | T2/Ph | 2 | candidate | FAILED | 0.610693 | 0.626479 | 0.599520 | 0.607389–0.622053 | 0.486306 |
| 2 | T2/Ph | 2 | no_skip | FAILED | 0.642853 | 0.655421 | 0.631824 | 0.639114–0.650144 | 0.322224 |
| 2 | T2/P2 | 2 | eager | passed | 1.706611 | 1.741884 | 1.695040 | 1.699656–1.709351 | 0.000035 |
| 2 | T2/P2 | 2 | native | passed | 0.662123 | 0.677506 | 0.650592 | 0.658273–0.674399 | 0.008453 |
| 2 | T2/P2 | 2 | candidate | FAILED | 0.597889 | 0.613095 | 0.586400 | 0.593988–0.609588 | 0.319329 |
| 2 | T2/P2 | 2 | no_skip | FAILED | 0.650869 | 0.663308 | 0.639712 | 0.647343–0.658653 | 0.318808 |
| 2 | T2/Ph | 1 | eager | passed | 1.705241 | 1.741662 | 1.693600 | 1.700046–1.710161 | 0.000029 |
| 2 | T2/Ph | 1 | native | passed | 0.662634 | 0.677706 | 0.650992 | 0.658863–0.675143 | 0.008380 |
| 2 | T2/Ph | 1 | candidate | FAILED | 0.622123 | 0.637483 | 0.610688 | 0.618628–0.633464 | 0.315733 |
| 2 | T2/Ph | 1 | no_skip | FAILED | 0.626963 | 0.639589 | 0.615840 | 0.624413–0.636448 | 0.316458 |
| 2 | T2/P2 | 1 | eager | passed | 1.704461 | 1.738664 | 1.692864 | 1.700261–1.708631 | 0.000029 |
| 2 | T2/P2 | 1 | native | passed | 0.662108 | 0.677642 | 0.650576 | 0.658588–0.674688 | 0.008354 |
| 2 | T2/P2 | 1 | candidate | FAILED | 0.616649 | 0.633728 | 0.605632 | 0.613663–0.629654 | 0.318533 |
| 2 | T2/P2 | 1 | no_skip | FAILED | 0.636309 | 0.648361 | 0.624992 | 0.632618–0.644029 | 0.320820 |
| 2 | Base | 0 | eager | passed | 1.459677 | 1.490181 | 1.448448 | 1.456027–1.463497 | 0.000027 |
| 2 | Base | 0 | native | passed | 0.630799 | 0.644960 | 0.618960 | 0.627163–0.642003 | 0.009987 |
| 2 | Base | 0 | candidate | FAILED | 0.664713 | 0.677108 | 0.653728 | 0.661738–0.670823 | 0.321679 |
| 2 | Base | 0 | no_skip | FAILED | 0.630849 | 0.644155 | 0.619920 | 0.627389–0.638918 | 0.321069 |
| 5 | T2/Ph | 5 | eager | passed | 1.695416 | 1.737735 | 1.684080 | 1.686566–1.710391 | 0.000118 |
| 5 | T2/Ph | 5 | native | passed | 0.662939 | 0.678120 | 0.651408 | 0.658543–0.674828 | 0.205867 |
| 5 | T2/Ph | 5 | candidate | FAILED | 0.591858 | 0.608579 | 0.580944 | 0.587689–0.604004 | 0.483001 |
| 5 | T2/Ph | 5 | no_skip | FAILED | 0.642864 | 0.654629 | 0.632144 | 0.638143–0.648784 | 0.320214 |
| 5 | T2/P2 | 5 | eager | passed | 1.694646 | 1.734433 | 1.683296 | 1.684886–1.707121 | 0.000028 |
| 5 | T2/P2 | 5 | native | passed | 0.662513 | 0.677699 | 0.650896 | 0.657673–0.674558 | 0.008383 |
| 5 | T2/P2 | 5 | candidate | FAILED | 0.581378 | 0.596899 | 0.569952 | 0.576859–0.593064 | 0.318550 |
| 5 | T2/P2 | 5 | no_skip | FAILED | 0.651234 | 0.663576 | 0.640384 | 0.646753–0.658413 | 0.315692 |
| 5 | T2/Ph | 1 | eager | passed | 1.694441 | 1.732848 | 1.682832 | 1.683356–1.705521 | 0.000028 |
| 5 | T2/Ph | 1 | native | passed | 0.663033 | 0.677886 | 0.651328 | 0.658534–0.674814 | 0.008316 |
| 5 | T2/Ph | 1 | candidate | FAILED | 0.622768 | 0.638266 | 0.611280 | 0.617978–0.633204 | 0.314146 |
| 5 | T2/Ph | 1 | no_skip | FAILED | 0.627234 | 0.639646 | 0.615952 | 0.624038–0.635203 | 0.313246 |
| 5 | T2/P2 | 1 | eager | passed | 1.693046 | 1.732344 | 1.681392 | 1.683816–1.707891 | 0.000022 |
| 5 | T2/P2 | 1 | native | passed | 0.662748 | 0.677923 | 0.651136 | 0.658049–0.674078 | 0.008361 |
| 5 | T2/P2 | 1 | candidate | FAILED | 0.617574 | 0.633930 | 0.606464 | 0.613174–0.629093 | 0.314079 |
| 5 | T2/P2 | 1 | no_skip | FAILED | 0.636274 | 0.648762 | 0.625248 | 0.632339–0.644369 | 0.312571 |
| 5 | Base | 0 | eager | passed | 1.457001 | 1.490178 | 1.445744 | 1.444736–1.467422 | 0.000023 |
| 5 | Base | 0 | native | passed | 0.631659 | 0.645083 | 0.620080 | 0.626588–0.641933 | 0.009284 |
| 5 | Base | 0 | candidate | FAILED | 0.664458 | 0.676476 | 0.653632 | 0.660869–0.669464 | 0.311075 |
| 5 | Base | 0 | no_skip | FAILED | 0.631754 | 0.645614 | 0.620928 | 0.626683–0.638773 | 0.312273 |
