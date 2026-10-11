# T2/P0 versus T2/P2, 14M

All 500 validation documents; 338 complete blocks, 692,224 inputs; excluded tail 1,444. Training seed 1234. Latency is RTX5090 BF16, B1/T2048, all logits, resident-input full forward.

| κ | Recipe | Canonical FP16 loss | BF16 eager loss | R_model (%) | Native graph (ms) | K050 (ms) | Native/K050 paired ratio | h/z no-skip/K050 ratio |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | P0 | 5.303317 | 5.305084 | 3.5019 | 0.675112 | 0.627426 | 1.076427 | 1.010795 |
| 0 | P2 | 5.276822 | 5.281417 | 4.8304 | 0.675360 | 0.596748 | 1.132024 | 1.066925 |
| 0 | PH | 5.128602 | 5.129925 | reference | 0.676101 | 0.587367 | 1.150671 | 1.065240 |
| 0.01 | P0 | 5.306232 | 5.308323 | 3.6176 | 0.675311 | 0.627222 | 1.077152 | 1.011312 |
| 0.01 | P2 | 5.266845 | 5.271609 | 4.9158 | 0.675580 | 0.582337 | 1.160772 | 1.092458 |
| 0.01 | PH | 5.130649 | 5.131853 | reference | 0.676261 | 0.582653 | 1.160950 | 1.074116 |
| 0.05 | P0 | 5.296034 | 5.297619 | 4.0147 | 0.675386 | 0.625781 | 1.079772 | 1.013055 |
| 0.05 | P2 | 5.287717 | 5.290131 | 5.0843 | 0.675576 | 0.556657 | 1.214056 | 1.142602 |
| 0.05 | PH | 5.134379 | 5.135511 | reference | 0.676185 | 0.565398 | 1.195963 | 1.106971 |
| 0.1 | P0 | 5.287676 | 5.289766 | 4.4310 | 0.675511 | 0.620211 | 1.089600 | 1.022966 |
| 0.1 | P2 | 5.341188 | 5.342645 | 5.1954 | 0.675616 | 0.541792 | 1.246878 | 1.173452 |
| 0.1 | PH | 5.151098 | 5.152327 | reference | 0.676466 | 0.550807 | 1.228602 | 1.136936 |
| 0.5 | P0 | 5.408865 | 5.410099 | 5.2836 | 0.675366 | 0.524562 | 1.289539 | 1.211026 |
| 0.5 | P2 | 5.591691 | 5.594404 | 5.3347 | 0.675126 | 0.486479 | 1.391259 | 1.310623 |
| 0.5 | PH | 5.536255 | 5.538456 | reference | 0.675761 | 0.480798 | 1.405714 | 1.301604 |

Raw eager/graph/CUDA timings, all three process values, matched Base execution and numerical bounds remain in results.json and inference artifacts. K050 no-skip is a diagnostic control; practical comparisons include native and the retained Base/Ph references. No finding or manuscript claim is promoted automatically.

## Signed within-threshold results

Negative loss or latency changes favor P2. Latency changes are 100*(1/paired P0/P2 ratio - 1), pooled over 1,344 matched pairs per comparison. Logical changes are percentage points from pooled integer counts, not runtime gains.

| kappa | P2-P0 FP16 loss | P2 latency change (%) | P2-P0 R_model (pp) | P2-Ph FP16 loss | Ph/P2 paired latency ratio |
|---:|---:|---:|---:|---:|---:|
| 0 | -0.026496 | -4.873 | +1.3285 | +0.148220 | 0.984963 |
| 0.01 | -0.039386 | -7.158 | +1.2983 | +0.136196 | 1.000814 |
| 0.05 | -0.008317 | -11.039 | +1.0695 | +0.153338 | 1.015930 |
| 0.1 | +0.053512 | -12.592 | +0.7644 | +0.190090 | 1.015977 |
| 0.5 | +0.182827 | -7.337 | +0.0511 | +0.055437 | 0.990743 |

P2 improves loss and measured latency over P0 at kappa 0/.01/.05. At .1/.5 it remains faster but worsens loss by .053512/.182827; at .5 logical opportunity increases only .0511 percentage points. This refutes a uniform quality improvement from joint h/z pressure in this recipe. One training seed does not establish variability across initialization.

## Application and retained implementation baselines

All measurements use one physical RTX5090, BF16 B1/T2048 uncached causal full forwards, all 50,304 logits and resident inputs. Each checkpoint has its own native eager anchor; native CUDA graph is the strongest native PyTorch mode measured here. Recurring gating/detection/packing and logits are inside the synchronized-host timing boundary; preparation, capture, compilation and equal input staging are outside.

| Base mode | Median synchronized-host latency (ms) |
|---|---:|
| eager | 3.443938 |
| native | 0.638192 |
| candidate | 0.652691 |
| no_skip | 0.638361 |

Base loss is 5.208583 in the canonical FP16 evaluation and 5.209999 in this BF16 inference session. Its best measured qualified mode is native graph (0.638192 ms). Every new P0/P2 model has higher loss than Base; a runtime gain against Base therefore does not establish a gain at matched quality.

P2 K050 is 1.132-1.391 times faster than native graph on its own gated checkpoint, by paired geometric ratios. These are measured full-model runtime gains against an application baseline. The h/z no-skip ratios isolate only that diagnostic bypass; they retain attention/input-projection skipping and are not a strongest-existing-implementation comparison. Native eager remains explicitly reported in results.json.

The retained scalar T2/Ph checkpoints execute in the same fresh process as each P0/P2 pair. P2 has higher canonical and BF16 loss than Ph at every matched threshold. At .01/.05/.1 its paired runtime is slightly lower than same-threshold Ph; at 0/.5 it is higher. At .5, Ph has both lower loss and lower latency than P2. Thus the fastest P2 point is dominated by a qualified retained implementation. Across thresholds, P2 at .1 and P0 at .5 provide intermediate quality/latency tradeoffs within this measured scalar cohort; they are not a proof of a global improvement.

Ph/Base share the initial parameter bytes, realized data schedule and 712-update budget, but their training sessions are historical. Run070 varies P0/P2 pressure within its new cohort; historical differences limit causal attribution to pressure versus Ph. This session does not retime every qualified tiled/T7/head implementation in [Analysis043](../../../analyses/043-2026-10-09-global-tile-head-frontier/README.md), whose global envelope spans different execution sessions, precision and kernels. No strongest-global or matched-quality improvement is claimed.

## Qualification, retention and closeout

All fifteen scientific processes qualified every mode on all 338 blocks. Every recorded per-block maximum logit error, relative L2 error and pooled loss delta is exactly zero. All five 8-block smokes passed and are excluded from accepted timing. Three fresh processes and one GPU UUID were verified, with 1,344 paired measurements per comparison per threshold.

Ten training conditions completed 712 real updates with no skips. All 120 model checkpoints and 30 optimizer/scaler/RNG recovery states, full validation, activations/weight norms/logical counters and training-time gradient/OL1 geometry are retained locally. Sealed training/control/latency inventories were hash-verified before each owned Pod was deleted. Provider inventory confirms no experiment Pod or new volume remains. See [compute closeout](compute-closeout.json) and [deployment evidence](../prelaunch/DEPLOYMENT-001.md).

The PDF was rendered with Poppler and visually reviewed: both panels, legends, symbols and axis labels are legible without clipping or overlap. No manuscript or research finding was promoted.

## OL1 geometry: T2/Ph and T2/P2

The requested companion [figure](../../../analyses/044-2026-10-11-t2-ph-p2-ol1-geometry/figures/01-t2-ph-p2-ol1-geometry.pdf) follows the manuscript two-panel style: median/IQR removed component across thresholds, and individual/pointwise-median pressure-budget trajectories. [Analysis044](../../../analyses/044-2026-10-11-t2-ph-p2-ol1-geometry/README.md) owns the [numerical table](../../../analyses/044-2026-10-11-t2-ph-p2-ol1-geometry/results/REPORT.md), full traces, provenance and caption.

P2 has larger median pre-cap ratios at all thresholds, but lower median removed components at 0/.01/.05 and an exact zero median at .5 (481/712 aligned boundaries). The left axis retains that zero in a small linear region rather than imposing a positive floor. Ph and P2 average 6/12 captured tensors and use global pools of 65/69 eligible parameter tensors; this does not isolate z. All 7,120 boundaries passed the geometry audit. Seven tests and PDF visual QA passed; no new cloud work was needed.
