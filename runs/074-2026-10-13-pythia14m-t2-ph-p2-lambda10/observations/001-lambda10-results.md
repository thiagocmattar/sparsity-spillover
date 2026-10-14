# Lambda10 pressure: completed training and matched RTX5090 measurement

Question: does raising lambda5 to10 improve the quality/latency trade-off for
14M T2/Ph and T2/P2 under OL1 and ordinary L1N at kappa0?

Method: four fresh random-pretraining conditions,712 successful updates each,
matched architecture, initialization, data order, seeds and optimizer schedule.
Ph pressure averages six post-gate h means; P2 averages twelve h/z means.
Gate sites h/z and one-sided threshold0 are fixed in both recipes. OL1 uses
task clipping/moments and its conflict projection plus relative budget1; L1N
clips the joint gradient and uses joint moments. Equal lambda does not equate
effective pressure or isolate orthogonalization alone.

Coverage: all500 validation documents/338 complete2048-token blocks,
691886 predictions,1444 excluded tail tokens. Four complete training traces,
48 model snapshots/12 full resume states and all diagnostics are locally verified.
Retained lambda5 counterparts and Base were retimed in two five-checkpoint
groups on one physical RTX5090, three fresh full processes each, two excluded
smokes. Frozen K050/software/tolerances were unchanged. Every implementation
passed30 checkpoint/process checks,338 blocks each, zero failures.

Table caption/legend: canonical task loss uses FP16 validation. Latency uses
BF16 B1/T2048 uncached causal forward, all50304 logits, resident inputs and
synchronized host measurement including recurring gates/detection/packing.
Staging/setup/capture are excluded and retained separately. Primary reference
is the fastest qualified same-session Base (native graph), not native eager
or gated no-skip diagnostic. Sparsity/MMA tables pool integer BF16 counters;
near-zero includes exact zero. MMA bypass is arithmetic accounting, not speedup.

| Lambda | Recipe/method | FP16 loss | Qualified host ms |
|---:|---|---:|---:|
|5|Ph OL1|5.192614|.565241|
|10|Ph OL1|5.222345|.559857|
|5|Ph L1N|5.211214|.566751|
|10|Ph L1N|5.392093|.553365|
|5|P2 OL1|5.372015|.561289|
|10|P2 OL1|5.491660|.548658|
|5|P2 L1N|5.333953|.564383|
|10|P2 L1N|5.493936|.554084|
|5 timing group|Base|5.208583|.619830|
|10 timing group|Base|5.208583|.620029|

Result: all lambda10 models measured lower qualified latency than strongest
Base, with worse canonical loss. All four have worse loss and modestly lower
observed latency than their lambda5 counterparts. Ph OL1 lambda5 improves both
measured loss and latency over Base in its group. Higher h zero mass and P2 z
zero mass do not establish a combined quality/latency improvement at lambda10.
The model did not collapse; quality degradation is still a negative outcome
when assessing the marginal value of increasing pressure.

Caveats: one seed, fixed training horizon/workload/precision/RTX5090. Different
lambda groups use different processes on the same GPU; cross-lambda differences
are not within-process paired effects and small timing changes need restraint.
Within-group references retain1344 paired observations. This new physical GPU/
host driver differs from earlier runs, so earlier-device timings are not used
as the comparator. Peak7.347656GiB is per process across five checkpoints,
not checkpoint-specific. No general hardware or deployment gain is established.

Operational closeout: local provider guard disappeared and originalUSD25 cap
was exceeded. The user approvedUSD4 additional; scheduled stops and verified
CPU retrieval succeeded. Both owned Pods/volumes were deleted and tasks retired.
The incident remains explicit in prelaunch/recovery-002 and closeout-001.json.
No manuscript change or upward finding promotion is included.

Sources:02_train.py/03_verify.py,23_training_tables.py, frozen inference/
02b_benchmark_hz.py,21_report.py and22_tables.py. Complete checkpoint/layer/
weight/SIMT/latency tables and provenance: [results report](../results/REPORT.md),
[qualification](../results/qualification-summary.json),
[canonical training](../results/training-checkpoints-complete.csv),
[evidence](../inference/results/latency-evidence.json).
