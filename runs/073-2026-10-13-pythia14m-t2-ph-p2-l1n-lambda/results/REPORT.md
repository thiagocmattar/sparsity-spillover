# Run073: L1N and same-lambda OL1 references on RTX5090

Complete matched evidence: twelve fresh processes on one physical RTX5090. Eight fresh L1N models; retained OL1/Base references; no kernel retuning or tolerance changes. Canonical FP16 quality is retained; BF16 complete-validation losses and qualification are reported separately.

BF16 B1/T2048 uncached full causal forward with all50304 logits and resident inputs. Host timing includes recurring gates/detection/packing; equal input staging and setup/capture are excluded. Qualification covers all500 documents/338 blocks/691886 predictions, with 1444 tail tokens excluded. Each comparison retains1344 paired observations.

| Lambda timing group | Checkpoint | FP16 loss | Qualified mode | Host ms | K050 passes all processes | Base time / model time |
|---:|---|---:|---|---:|---|---:|
| 1 | T2/Ph L1N | 5.117598 | ph_candidate | 0.643818 | True | 1.111893 |
| 1 | T2/P2 L1N | 5.295485 | p2_candidate | 0.650153 | True | 1.102231 |
| 1 | T2/Ph OL1 | 5.128602 | ph_ol1_candidate | 0.649058 | True | 1.105027 |
| 1 | T2/P2 OL1 | 5.276822 | p2_ol1_candidate | 0.654847 | True | 1.095119 |
| 1 | Base | 5.208583 | base_native | 0.717058 | True | 1.000000 |
| 1.5 | T2/Ph L1N | 5.115077 | ph_candidate | 0.635748 | True | 1.128338 |
| 1.5 | T2/P2 L1N | 5.283594 | p2_candidate | 0.636243 | True | 1.126678 |
| 1.5 | T2/Ph OL1 | 5.133361 | ph_ol1_candidate | 0.639403 | True | 1.120148 |
| 1.5 | T2/P2 OL1 | 5.284990 | p2_ol1_candidate | 0.637933 | True | 1.123514 |
| 1.5 | Base | 5.208583 | base_candidate | 0.714853 | True | 1.000000 |
| 2 | T2/Ph L1N | 5.134059 | ph_candidate | 0.632803 | True | 1.134740 |
| 2 | T2/P2 L1N | 5.288381 | p2_candidate | 0.630892 | True | 1.136330 |
| 2 | T2/Ph OL1 | 5.146347 | ph_ol1_candidate | 0.636723 | True | 1.127426 |
| 2 | T2/P2 OL1 | 5.290441 | p2_ol1_candidate | 0.630108 | True | 1.140051 |
| 2 | Base | 5.208583 | base_native | 0.717358 | True | 1.000000 |
| 5 | T2/Ph L1N | 5.211214 | ph_candidate | 0.617233 | True | 1.161331 |
| 5 | T2/P2 L1N | 5.333953 | p2_candidate | 0.615973 | True | 1.162734 |
| 5 | T2/Ph OL1 | 5.192614 | ph_ol1_candidate | 0.616668 | True | 1.161456 |
| 5 | T2/P2 OL1 | 5.372015 | p2_ol1_candidate | 0.611517 | True | 1.172112 |
| 5 | Base | 5.208583 | base_native | 0.716778 | True | 1.000000 |

Base/control repetitions identify timing groups, not retrained models. A ratio above1 means lower latency than the same-session fastest qualified Base; quality must also be considered. No-skip is a diagnostic and excluded from practical mode selection. Failed candidate timings remain in raw evidence and establish no speedup.

Per-process numerical failures, BF16 losses, timings and peak memory, plus full per-layer activation/RMS/MMA/SIMT and native weight counters, are linked from [latency-evidence.json](../inference/results/latency-evidence.json). MMA bypass is arithmetic accounting, not a runtime gain. A different physical RTX5090 host/driver/compiler prevents attributing a cross-device difference to hardware alone.

Source: [21_report.py](../inference/21_report.py). No manuscript edit or promoted finding.

## Diagnostics tables

[Checkpoint metrics](checkpoint-metrics.csv) include separate FP16/BF16 losses, qualified host/CUDA latency, native eager/graph and K050 absolute timings, paired strongest-Base and same-lambda OL1 comparisons, process ranges, peak process memory and pooled h/z sparsity/MMA bypass. [Per-layer metrics](per-layer-metrics.csv) retain all six layers, integer exact/near-zero counts, RMS/L2, issued/bypassed MMA atoms and SIMT products. [Weight statistics](weight-statistics.csv) retain every native parameter norm. [Table provenance](table-provenance.json) records verified source/output identities and [22_tables.py](../22_tables.py).

Four timing groups use their same-lambda OL1 references and repeat Base; rows are identified by group and checkpoint. Fractions pool integer counts before division. Near-zero counts include exact zeros. MMA bypass is bypassed/(issued+bypassed), including padding/SIMT substitution; it is arithmetic accounting. Peak reserved memory is the process peak across all five checkpoints, not a checkpoint-specific measurement.
Native eager is the PyTorch application baseline. Native graph and frozen K050 are retained qualified implementations; the primary Base comparator is the fastest qualified same-session mode. Raw K050 latency is reported with its qualification flag and is eligible for mode selection only when qualified. MMA/SIMT counters describe frozen K050; the selected latency mode may differ.

[Qualification summary](qualification-summary.json) pools the 60 checkpoint/process checks per implementation across all338 blocks each.
