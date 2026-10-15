# Run075: L1N and same-lambda OL1 references on RTX5090

Complete matched evidence: six fresh processes on one physical RTX5090. Four fresh lambda20 OL1/L1N models; retained lambda10/Base references; no kernel retuning or tolerance changes. Canonical FP16 quality is retained; BF16 complete-validation losses and qualification are reported separately.

BF16 B1/T2048 uncached full causal forward with all50304 logits and resident inputs. Host timing includes recurring gates/detection/packing; equal input staging and setup/capture are excluded. Qualification covers all500 documents/338 blocks/691886 predictions, with 1444 tail tokens excluded. Each comparison retains1344 paired observations.

| Lambda timing group | Checkpoint | FP16 loss | Qualified mode | Host ms | K050 passes all processes | Base time / model time |
|---:|---|---:|---|---:|---|---:|
| 10 | T2/Ph L1N | 5.392093 | ph_candidate | 0.575556 | True | 1.184769 |
| 10 | T2/P2 L1N | 5.493936 | p2_candidate | 0.577821 | True | 1.182915 |
| 10 | T2/Ph OL1 | 5.222345 | ph_ol1_candidate | 0.582542 | True | 1.172763 |
| 10 | T2/P2 OL1 | 5.491660 | p2_ol1_candidate | 0.571752 | True | 1.194380 |
| 10 | Base | 5.208583 | base_native | 0.682367 | True | 1.000000 |
| 20 | T2/Ph L1N | 5.639795 | ph_candidate | 0.564896 | True | 1.212476 |
| 20 | T2/P2 L1N | 5.670575 | p2_candidate | 0.556136 | True | 1.230593 |
| 20 | T2/Ph OL1 | 5.235405 | ph_ol1_candidate | 0.577506 | True | 1.185755 |
| 20 | T2/P2 OL1 | 5.569263 | p2_ol1_candidate | 0.562917 | True | 1.214043 |
| 20 | Base | 5.208583 | base_native | 0.683408 | True | 1.000000 |

Base/control repetitions identify timing groups, not retrained models. A ratio above1 means lower latency than the same-session fastest qualified Base; quality must also be considered. No-skip is a diagnostic and excluded from practical mode selection. Failed candidate timings remain in raw evidence and establish no speedup.

Per-process numerical failures, BF16 losses, timings and peak memory, plus full per-layer activation/RMS/MMA/SIMT and native weight counters, are linked from [latency-evidence.json](../inference/results/latency-evidence.json). MMA bypass is arithmetic accounting, not a runtime gain. A different physical RTX5090 host/driver/compiler prevents attributing a cross-device difference to hardware alone.

Source: [21_report.py](../inference/21_report.py). No manuscript edit or promoted finding.

## Diagnostics tables

[Checkpoint metrics](checkpoint-metrics.csv) include separate FP16/BF16 losses, qualified host/CUDA latency, native eager/graph and K050 absolute timings, paired strongest-Base and same-lambda OL1 comparisons, process ranges, peak process memory and pooled h/z sparsity/MMA bypass. [Per-layer metrics](per-layer-metrics.csv) retain all six layers, integer exact/near-zero counts, RMS/L2, issued/bypassed MMA atoms and SIMT products. [Weight statistics](weight-statistics.csv) retain every native parameter norm. [Table provenance](table-provenance.json) records verified source/output identities and [22_tables.py](../22_tables.py).

Two timing groups use their same-lambda OL1 references and repeat Base; rows are identified by group and checkpoint. Fractions pool integer counts before division. Near-zero counts include exact zeros. MMA bypass is bypassed/(issued+bypassed), including padding/SIMT substitution; it is arithmetic accounting. Peak reserved memory is the process peak across all five checkpoints, not a checkpoint-specific measurement.
Native eager is the PyTorch application baseline. Native graph and frozen K050 are retained qualified implementations; the primary Base comparator is the fastest qualified same-session mode. Raw K050 latency is reported with its qualification flag and is eligible for mode selection only when qualified. MMA/SIMT counters describe frozen K050; the selected latency mode may differ.

[Qualification summary](qualification-summary.json) pools the 30 checkpoint/process checks per implementation across all338 blocks each.
