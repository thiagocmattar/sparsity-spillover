# Training diagnostics and resource use

All conditions completed 712 updates / 1,493,172,224 input tokens. Final train loss is the last training minibatch aggregate, distinct from validation loss. Time is worker total (includes its setup/evaluation/diagnostics), not billed Pod lifetime. Peak memory is allocated GiB, not reservation or device capacity. Historical controls have different training sessions/hardware; their throughput is not a causal comparison. Run071 cost was estimated at USD21.13, with posted billing incomplete; this analysis used no cloud compute.

| Recipe | λ | Training GPU | Final train loss | Median step s | Median input tokens/s | Worker total min | Peak allocated GiB | Skipped updates | Overflows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T2/Ph | 1 | NVIDIA H100 80GB HBM3 | 5.168479 | 3.381 | 620270 | 40.44 | 51.48 | 0 | 0 |
| T2/Ph | 1.5 | NVIDIA A100-SXM4-80GB | 5.175020 | 5.738 | 365475 | 68.53 | 51.43 | 0 | 0 |
| T2/Ph | 2 | NVIDIA A100-SXM4-80GB | 5.191700 | 5.730 | 365977 | 68.46 | 51.43 | 0 | 0 |
| T2/Ph | 5 | NVIDIA A100-SXM4-80GB | 5.243856 | 5.740 | 365347 | 68.57 | 51.43 | 0 | 0 |
| T2/P2 | 1 | NVIDIA A100-SXM4-80GB | 5.325680 | 5.896 | 355691 | 70.44 | 51.28 | 0 | 0 |
| T2/P2 | 1.5 | NVIDIA A100-SXM4-80GB | 5.334945 | 5.876 | 356908 | 70.18 | 51.28 | 0 | 0 |
| T2/P2 | 2 | NVIDIA A100-SXM4-80GB | 5.344747 | 5.878 | 356805 | 70.22 | 51.28 | 0 | 0 |
| T2/P2 | 5 | NVIDIA A100-SXM4-80GB | 5.433146 | 5.873 | 357093 | 70.15 | 51.28 | 0 | 0 |
| Base | 0 | NVIDIA A100-SXM4-80GB | 5.243930 | 4.768 | 439835 | 62.95 | 45.08 | 0 | 0 |
