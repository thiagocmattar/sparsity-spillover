# 14M lambda sweep overview

All six new conditions: κ=0, OL1 budget b=1, 712 updates. Loss is canonical FP16. Zeros and MMA counters are from the full-validation BF16 K050 candidate path. **Every sparse timing and counter row is numerically unqualified; no sparse speedup is established.** Native graph timings qualify. Latency is synchronized-host full forward in milliseconds on one RTX PRO 6000 Blackwell GPU, B=1/T=2048, all 50,304 logits, resident inputs. Δ loss uses the recipe-matched λ=1 control.

| Recipe | λ | FP16 loss | Δ loss vs λ=1 | h zero % | z zero % | h MMA bypass % | z MMA bypass % | Native graph ms | K050 ms (unqualified) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T2/Ph | 1.5 | 5.133361 | 0.004759 | 94.94 | 60.90 | 5.92 | 0.00 | 0.673593 | 0.624558 |
| T2/Ph | 2 | 5.146347 | 0.017745 | 96.01 | 61.44 | 8.97 | 1.11 | 0.662758 | 0.610693 |
| T2/Ph | 5 | 5.192614 | 0.064012 | 98.09 | 65.63 | 24.32 | 0.45 | 0.662939 | 0.591858 |
| T2/P2 | 1.5 | 5.284990 | 0.008168 | 90.95 | 94.90 | 0.69 | 41.22 | 0.672924 | 0.616863 |
| T2/P2 | 2 | 5.290441 | 0.013619 | 92.50 | 96.27 | 1.41 | 58.69 | 0.662123 | 0.597889 |
| T2/P2 | 5 | 5.372015 | 0.095193 | 95.76 | 98.06 | 7.37 | 78.16 | 0.662513 | 0.581378 |

See [quality](QUALITY.md), [per-layer sparsity/MMA](PER-LAYER-BF16.md), [canonical activation statistics](ACTIVATIONS-FP16.md), [latency](LATENCY.md), [OL1 budget](OL1.md), [logical products](LOGICAL-PRODUCTS.md), [weight norms](WEIGHTS.md), and [training](TRAINING.md).
