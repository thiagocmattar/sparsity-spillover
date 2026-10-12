# Run072: retained 14M lambda checkpoints on RTX5090

Status: completed and evidence verified on12 October2026; owned Pod deleted.
All nine full processes passed K050/native/no-skip qualification. See the
[result report](results/REPORT.md), [observation](observations/01-matched-rtx5090.md),
[approval receipt](prelaunch/launch-approval.json), [launch proposal](LAUNCH.md)
and [checks](prelaunch/TESTS.md).

## Approved question

Does frozen K050's qualification failure on RTX PRO6000 Blackwell depend on
the benchmark device/environment? Requalify the retained lambda family on
the RTX5090 model used by Run070. Retest the unchanged lambda1 Ph/P2 and Base
checkpoints in every group on the same physical card. Passing there supports
device/environment dependence; it does not identify a faulty operation or
isolate hardware from driver/compiler/runtime differences. The original
Run070 physical card is not promised; record this run's UUID.

Nine retained14M checkpoints: T2/Ph and T2/P2 at kappa0, lambda1/1.5/2/5,
relative OL1 budget b1, plus ungated Base. No retraining, kernel search,
retuning, tolerance relaxation, clipping sweep or new scientific intervention.
Kernel correctness and full-model quality/latency are the primary outcomes.
The manuscript connection is `manuscript/draft/12-appendix-kernel-validation.tex`;
the operational qualification/full-forward boundary executes. No manuscript
edit or finding promotion is authorized.

## Retained training identities

The source jobs remain byte-identical to Run071. Lambda1 Ph is from Run041,
lambda1 P2 from Run070, Base from Run004 and the six larger-lambda checkpoints
from Run071. Their historical training sessions remain explicit. Canonical
FP16 validation losses and training OL1/weight/logical diagnostics are reused,
not reconstructed or reinterpreted as BF16 benchmark measurements.

Pythia14M has14,067,712 parameters, six layers, D128, FFN512, four heads,
vocabulary50304. Random step-zero initialization, never released weights;
initial SHA256 ece58512e94ee2f97d17278fe8af4c1abef9c5f7f9dbdd4087e36d7f67d7af57.
Initialization/data seeds1234; realized order SHA256
f1755812b4f70806bd137ee900c9338f64c4c2074b6dd8b7661e6bde9b141faa.
712 updates, global1024 sequences/T2048,1,493,172,224 input tokens.
Dynamic FP16 training with FP32 parameters/moments; fused AdamW(.9,.95),
epsilon1e-8, decay.1 excluding bias/norm, task clipping1, peakLR.001,
minimum.0001, warmup.01 and GPT-NeoX v1 pre-step schedule.

T2 gates h/z elementwise in all six layers: retain x>=0, otherwise zero;
h replaces GELU and z is concatenated PV immediately before Wo. Ph pressure
averages six h tensor means; P2 averages twelve h/z means. Their eligible
parameter pools differ. OL1 uses task-only moments, global conflict removal,
lambda-weighted pressure correction after AdamW, relative cap b1/epsilon1e-12.
All checkpoints and original training traces stay retained locally.

## Inputs, precision and execution boundary

MiniPile revision18ad1b0c701eaa0de03d3cecfdd769cbc70ffbd0; tokenizer/config
revision7386d9a4ae45aef494a6e704910394def3037fc5. Append EOS per document;
no added encode special tokens. The validation int32 cache covers all500
documents/693668 tokens/2774672 bytes, SHA256
51cd758fda72f14383da30c358a895d0223c0d1d80b31455d2d842c3656d0451.
Evaluate all338 complete blocks/692224 input tokens/691886 predictions;
excluded tail1444 tokens. No training cache is uploaded.

Pinned Python3.12, Torch2.11.0+cu128, Transformers5.12.1, NumPy2.5.0,
CUDA12.8 and the exact58-package freeze. BF16 weights/activations with FP32
accumulation; TF32 and reduced BF16 reductions disabled. B1/T2048 uncached
causal full forward with all50304 logits and resident inputs. Primary timer
is synchronized host full forward; retain CUDA-event timing. Recurring gates,
detection, packing and logits count. Equal input staging, weight preparation,
compilation and graph capture are excluded and recorded as setup.

Three lambda jobs, each containing new Ph/P2, unchanged lambda1 Ph/P2 and
Base. Sequentially execute three fresh full processes per job: nine total.
Each measures native eager, native CUDA graph, frozen K050 and its h/z-only
no-skip diagnostic. No-skip leaves gates and other custom operations active.
K050 settings remain `round_p=false`, `shortcut=false`.

64 fixed validation inputs x7 randomized paired passes x3 fresh processes:
1344 observations per mode/comparison/group. Timing seed2504; runtime seed2801.
Three excluded4-input/8-block smokes check setup. Every full process qualifies
every implementation against its own native eager checkpoint anchor on all338
blocks. Unchanged bounds: logit atol.25/rtol.02, relativeL2<=.02, pooled loss
delta<=.001. Require at least10% physical GPU memory headroom.

Complete numerical failures are retained as valid negative evidence; the queue
continues only when native modes qualify and evidence/timing coverage is complete.
Failed native execution, incomplete inputs/results, unexpected leaf exit,
nonfinite timing, insufficient memory or insufficient lease reserve stops it.
No tolerance adjustment follows a failed smoke.

## Diagnostics and interpretation

Retain every block's numerical gates/loss/finite results and top-error logits
from the first failed block, raw paired host/CUDA timings, setup costs, runtime/GPU UUID and peak
memory. First full process in each group collects full BF16 per-site/layer
exact/near-zero counts, moments/RMS/L2, h/z occupancy and MMA/SIMT counters,
plus native weight statistics. Pool integer counts before division. MMA bypass
is bypassed/(issued+bypassed), including padding and SIMT substitution;
it is not latency saved. Unqualified-path counters remain descriptive.

The post-hoc checklist was presented before launch. The user explicitly chose
to keep the confirmed measurements; checkpoints/cache/source identities remain retained.
Existing training OL1 boundary traces and weight norms are preserved; new
gradient interaction cannot be reconstructed from checkpoint-only evaluation.

Report same-session paired comparisons with Base and lambda1. Practical mode
selection uses fastest qualified native eager/graph or K050, with no-skip
excluded as a diagnostic. Sparse failure flags remain explicit in raw evidence;
only qualified timings may support speedup claims or subsequent figures.
The historical RTX5090/Blackwell results are comparison evidence, not denominators
for this card's runtime. One training seed/device/workload limits generalization.

If unchanged controls and new checkpoints pass here, the device/environment
hypothesis gains support. If controls also fail on RTX5090, GPU model alone
does not explain the failure. If controls pass but only new lambda models fail,
the failure depends on the checkpoint. Identifying the first faulty operation
would require a separately approved diagnostic.

## Files and verification

- `inference/01_prepare.py`: copy hash-verified Run071 input records, freeze
  the five unchanged implementation files, verify and seal one input archive.
- `inference/02b_benchmark_hz.py`, `replay_hz.py`, `hz_adapter.py`,
  `00_precompile_hz.py`, `20_analyze.py`: byte-identical Run071 copies;
  internal historical module names are retained. Archived sources are unchanged.
- `inference/03_execute.py`, `evidence.py`, `06_seal.py`, `21_report.py`:
  fixed queue, coverage/negative-evidence checks, hash inventory and qualified
  comparisons. No change to the measured leaf or its mathematical operations.
- `inference/04_setup.sh`, `05_local_sources.py`, `io_utils.py`:
  infrastructure paths change to Run072; software/source bytes remain pinned.
- `10_remote.py`, `12_deadline_guard.py`, `13_local_stop_guard.ps1`:
  run-scoped SSH transfer, detached execution, credential-free process guard
  and hidden workstation provider-stop guard. Credentials stay local.
- `inference/11_cpu_install.py`, `test_latency.py`:
  retained-model native CPU/adapter checks and evidence/transfer tests.

1455 input identities and five frozen implementation files verified;
all13 focused tests passed, all242 bootstrap tests passed, all nine retained
CPU native forwards/BF16 adapter installations passed, and Python/Bash/PowerShell
syntax checks passed. These establish local mechanics/source identity only.
GPU compilation, full validation and CUDA qualification subsequently passed;
the execution record below distinguishes them from the local pre-launch checks.

## Launch, monitoring and closeout

One RTX5090 Pod, first available Community/Secure card within the reviewed
rate ceiling (Community preferred if both available), fixed image digest,
50GB container disk plus40GB
persistent `/workspace`, no new network volume. Expected ETC30--60min including
upload/setup/compilation, three smokes, nine processes and verified retrieval.
Creation-to-stop ceiling90min, total run budgetUSD3. Historical Run071 full queue
was833.75s; maximum reserved memory7.35GiB. Current RTX5090 capacity is refreshed
in [LAUNCH.md](LAUNCH.md); no GPU substitution is authorized.

Monitor every60s with idle waits: active group/process/stage, latest available
BF16 loss, completion rate, refreshed ETC, GPU/disk/transfer health. Check sooner
for failure, stale progress, native qualification failure, memory>90%, or an ETC
that threatens the five-minute retrieval reserve. During loading/timing, loss is
not yet measured and must be reported as pending. Warn on slow upload/setup.

Copy all artifacts, raw timings/quality, diagnostics, failed-block captures and logs;
verify archive/member SHA256 values and full report identity before Pod deletion.
Stop guards preserve workspace at the deadline; stopping is not deletion and
disk bills until retrieval/deletion. Terminate after verified retrieval and confirm
absence by provider read. Preserve the three foreign EXITED Pods and two foreign
volumes. Commit coherent closeout evidence; no push.

## Execution and verified closeout

Explicit launch approval received12 October2026. Both cloud tiers initially
reportedNONE; read-only waits created no resource. The11:57:41UTC refresh found
Secure RTX5090 LOW inEUR-IS-2 atUSD1.19/hour; Community remainedNONE.
Selected the reviewed Secure config and archive001; scientific input/source
bytes stayed unchanged. Deployment commit `fe9d51e3`.

Pod `hfm3zd8xzd4gx6`, created11:58:30.624UTC, used oneRTX5090,
UUID `d88ce4fd-739b-2c64-25cc-7157aabc257b`. Driver580.126.16,
nvcc12.8.93; exact pinned Python/Torch/Transformers/NumPy/package freeze.
The input archive uploaded at6.30MiB/s, passed its SHA256, and verified all1455
input/five frozen implementation identities. Detached setup/precompile completed;
five dependencies compiled in237.76s. Both scoped guards were armed.

Three excluded smokes and all nine full processes passed. The fixed queue
took936.52s including smokes/verification; maximum reserved memory7.34765625GiB.
K050/native-graph/no-skip each had45 checkpoint/process checks covering338
blocks each and zero failed blocks. K050 maximum logit absolute error.25,
maximum relativeL2 0.0000196582; native-graph/no-skip were numerically equal to
their native anchors on this device. No tolerance/kernel/source retuning.
These positive RTX5090 results support device/environment dependence of the
previous failure; they do not isolate hardware from the changed driver/host.

[Retrieval receipt](prelaunch/retrieved-latency-001.json):113 files verified,
archive3,639,553 bytes/SHA256
`916b999bb544c1c8e3961642dca39597c6a8c60e7f88e8d4e48d34fe1ad296cb`.
The frozen report audit verified complete inputs, source/runtime/checkpoint
identities, one physical GPU, full validation, paired timing and diagnostics
before deletion. [22_tables.py](22_tables.py) exports the measured tables,
checks integer pooling/RMS/per-layer coverage and corrects generated report links.
Its code executes locally after retrieval and is outside the frozen benchmark.

Pod deletion returned204; fresh inventory confirmed absence at12:22:22UTC.
The scoped workstation guard was then disarmed. Three foreign EXITED Pods and
two foreign network volumes remain untouched; no new billable resource remains.
The creation-to-absence upper duration is23.8563min, within90min.
Estimated GPUUSD.47315 plus running storageUSD.00490 =USD.47805,
withinUSD3. [Cost estimate](results/cost-estimate.json) remains provisional:
the immediate filtered billing read returned no posted records, not a free run.

An initial Windows status print encountered a CP1252 Unicode display error;
repeating that read with PythonUTF8 succeeded. The remote job continued
unchanged; there was no infrastructure execution retry or scientific input fix.
All logs/environment captures are retained locally through the verified transfer
inventory; runtime/cache/model/archive binaries remain excluded from Git.
