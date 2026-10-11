# Run071: kappa=0, lambda=1.5/2/5, b=1

All six 14M training conditions completed712 updates with zero skipped updates or overflows. All training/checkpoint and benchmark archives are hash verified locally. Nine full benchmark processes were collected on one RTX PRO6000 Blackwell GPU.

**Sparse numerical qualification failed.** Frozen K050 and its h/z no-skip diagnostic exceeded the unchanged logit bound. Native eager and native CUDA graph qualified on every checkpoint and all338 validation blocks in every process. Sparse timings below are retained as unqualified diagnostics and establish no sparse speedup.

Canonical quality: FP16, all500 MiniPile documents,338 complete2048-token blocks,1444-token excluded tail. Timing: BF16,B1/T2048, all50304 logits, resident inputs; synchronized-host full forward includes recurring gates/detection/packing.64 inputs x7 randomized paired passes x3 fresh processes per lambda (1344 pairs). Setup/capture and equal input staging excluded.

| Recipe | Lambda | FP16 loss | Native graph ms | Sparse ms (unqualified) | h zero % | z zero % | h MMA bypass % | z MMA bypass % | Capped updates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T2/Ph | 1.5 | 5.133361 | 0.673593 | 0.624558 | 94.94 | 60.90 | 5.92 | 0.00 | 2/712 |
| T2/Ph | 2 | 5.146347 | 0.662758 | 0.610693 | 96.01 | 61.44 | 8.97 | 1.11 | 14/712 |
| T2/Ph | 5 | 5.192614 | 0.662939 | 0.591858 | 98.09 | 65.63 | 24.32 | 0.45 | 313/712 |
| T2/P2 | 1.5 | 5.284990 | 0.672924 | 0.616863 | 90.95 | 94.90 | 0.69 | 41.22 | 60/712 |
| T2/P2 | 2 | 5.290441 | 0.662123 | 0.597889 | 92.50 | 96.27 | 1.41 | 58.69 | 5/712 |
| T2/P2 | 5 | 5.372015 | 0.662513 | 0.581378 | 95.76 | 98.06 | 7.37 | 78.16 | 11/712 |

Increasing lambda worsened canonical validation loss in both recipes in this seed. Retained lambda1 references have FP16 loss Ph5.128602 and P2 5.276822; Base5.208583. Thus all six higher-lambda points have worse quality than their recipe-matched lambda1 reference. Ph/P2 differ in tensor averaging and eligible global parameter pools, so the cross-recipe difference does not isolate adding z pressure.

The zero and MMA columns are BF16 full-coverage counters from the executed candidate path. MMA bypass pools integer bypassed/(issued+bypassed) counts across six layers; it includes SIMT substitution and kernel padding. It is arithmetic accounting, not latency gain. Because that path is numerically unqualified, these counters are descriptive and do not establish a deployable implementation. Native BF16 losses and every numerical gate remain in the raw evidence; canonical FP16 losses are separate.

Paired qualified native ratios, per-process ranges/modes, all checkpoint losses, logit failure counts/extrema and hardware/source identities are in [latency-evidence.json](../inference/results/latency-evidence.json). Frozen kernels were neither retuned nor given relaxed tolerances. The identical candidate/no-skip behavior in the preliminary smoke does not isolate the numerical cause. One training seed, one device and one workload limit inference.

Source: [23_report_latency_evidence.py](../23_report_latency_evidence.py); [results.json](results.json); [training verification](../artifacts/verification.json); [benchmark transfer inventory](../inference/transfer/inventory-001.json).

Both owned Pods are deleted after verified retrieval. Estimated total cost USD21.13, within USD30; posted billing is incomplete. [Cost assumptions and receipts](COST.md). All72 model snapshots and18 recovery states are retained locally outside Git.

Candidate qualification failures occur in 48--336 of338 blocks per checkpoint/process. Maximum relativeL2 is 0.008740 (bound.02) and maximum pooled loss delta is 0.000120337 (bound.001). Those small aggregate errors do not override the failed elementwise logit criterion (atol.25/rtol.02).

Lambda1 Ph/P2 and Base were trained in historical sessions (Runs041/070/004); the six new conditions ran concurrently on separate A100s. Matching initialization/data/order/budget does not remove training-session nondeterminism. These are one-seed descriptive comparisons; all latency controls were retimed on the same physical benchmark GPU.
