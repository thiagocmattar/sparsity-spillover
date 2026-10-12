# Run072: retained lambda models on RTX5090

Complete matched evidence: nine fresh processes on one physical RTX5090. No retraining, source retuning or numerical tolerance changes. Canonical FP16 quality is retained; BF16 complete-validation losses and qualification are reported separately.

BF16 B1/T2048 uncached full causal forward with all50304 logits and resident inputs. Host timing includes recurring gates/detection/packing; equal input staging and setup/capture are excluded. Qualification covers all500 documents/338 blocks/691886 predictions, with 1444 tail tokens excluded. Each comparison retains1344 paired observations.

| Lambda timing group | Checkpoint | FP16 loss | Qualified mode | Host ms | K050 passes all processes | Base time / model time |
|---:|---|---:|---|---:|---|---:|
| 1.5 | T2/Ph | 5.133361 | ph_candidate | 0.583028 | True | 1.098978 |
| 1.5 | T2/P2 | 5.284990 | p2_candidate | 0.582468 | True | 1.099427 |
| 1.5 | T2/Ph lambda1 | 5.128602 | ph_l1_candidate | 0.589388 | True | 1.087248 |
| 1.5 | T2/P2 lambda1 | 5.276822 | p2_l1_candidate | 0.597408 | True | 1.073946 |
| 1.5 | Base | 5.208583 | base_native | 0.640628 | True | 1.000000 |
| 2 | T2/Ph | 5.146347 | ph_candidate | 0.579698 | True | 1.107827 |
| 2 | T2/P2 | 5.290441 | p2_candidate | 0.572938 | True | 1.120966 |
| 2 | T2/Ph lambda1 | 5.128602 | ph_l1_candidate | 0.590923 | True | 1.086115 |
| 2 | T2/P2 lambda1 | 5.276822 | p2_l1_candidate | 0.598588 | True | 1.073105 |
| 2 | Base | 5.208583 | base_native | 0.641468 | True | 1.000000 |
| 5 | T2/Ph | 5.192614 | ph_candidate | 0.560768 | True | 1.145540 |
| 5 | T2/P2 | 5.372015 | p2_candidate | 0.555323 | True | 1.157848 |
| 5 | T2/Ph lambda1 | 5.128602 | ph_l1_candidate | 0.590663 | True | 1.088200 |
| 5 | T2/P2 lambda1 | 5.276822 | p2_l1_candidate | 0.598138 | True | 1.074986 |
| 5 | Base | 5.208583 | base_native | 0.641378 | True | 1.000000 |

Base/control repetitions identify timing groups, not retrained models. A ratio above1 means lower latency than the same-session fastest qualified Base; quality must also be considered. No-skip is a diagnostic and excluded from practical mode selection. Failed candidate timings remain in raw evidence and establish no speedup.

Per-process numerical failures, BF16 losses, timings and peak memory, plus full per-layer activation/RMS/MMA/SIMT and native weight counters, are linked from [latency-evidence.json](../inference/results/latency-evidence.json). MMA bypass is arithmetic accounting, not a runtime gain. A different physical RTX5090 host/driver/compiler prevents attributing a cross-device difference to hardware alone.

Source: [21_report.py](../inference/21_report.py). No manuscript edit or promoted finding.

## Diagnostics tables

[Checkpoint metrics](checkpoint-metrics.csv) include separate FP16/BF16 losses, qualified host/CUDA latency, paired Base comparisons, peak process memory and pooled h/z sparsity/MMA bypass. [Per-layer metrics](per-layer-metrics.csv) retain all six layers, integer exact/near-zero counts, RMS/L2, issued/bypassed MMA atoms and SIMT products. [Weight statistics](weight-statistics.csv) retain every native parameter norm. [Table provenance](table-provenance.json) records verified source/output identities and [22_tables.py](../22_tables.py).

Three timing groups repeat the same lambda1 controls and Base; rows are identified by group and checkpoint. Fractions pool integer counts before division. Near-zero counts include exact zeros. MMA bypass is bypassed/(issued+bypassed), including padding/SIMT substitution; it is arithmetic accounting. Peak reserved memory is the process peak across all five checkpoints, not a checkpoint-specific measurement.

[Qualification summary](qualification-summary.json) pools the 45 checkpoint/process checks per implementation across all338 blocks each.
