# Run077: lower-threshold T2/Ph execution at 31M and 70M

Status: complete; all artifacts verified locally and the owned Pod deleted on
6 November 2026. See [the observation](observations/001-low-threshold-execution.md)
and [complete figure](figures/01-complete-quality-latency.pdf).
Design approved 6 November 2026. The user clarified that comparable loss means preserving the existing
lower-threshold checkpoint loss, not repairing the training penalty versus Base.
The user approved the concrete eight GPU-hour / USD12 launch envelope and
subsequently reaffirmed the RTX5090 requirement. The absolute backstop remains
7 November 2026 at01:52UTC (6 November22:52Sao Paulo), including infrastructure
retries. See `prelaunch/infrastructure-notes.md` for the actual launch history.

## Question and retained inputs

Can a loss-preserving sparse projection implementation improve complete-forward
latency over native PyTorch and the strongest retained implementation at low
thresholds? Prioritize kappa0/.01/.05. Evaluate all five existing thresholds
0/.01/.05/.1/.5 plus Base at both sizes; retain negative and unqualified results.

31M comes from Run054 (D256,FFN1024,L6,H8,head32). 70M comes from Run043/046
(D512,FFN2048,L6,H8,head64), with verified Run045/047 benchmark copies and Run018
Base. Pinned architecture revisions, random initialization/seed1234, training
order/seed1234 and checkpoint metadata are retained. These are random-pretrained
step712 models, not released pretrained weights. The original budget was
1,493,172,224 input tokens, 1024 sequences/update, T2048. Fused task-only AdamW,
betas(.9,.95),epsilon1e-8,decay.1 excluding bias/LN,gradient clipping1,
peak/minimum LR .001/.0001 and 1% warmup/cosine are unchanged historical inputs.
Dynamic FP16 training used FP32 parameters/moments. No new optimizer updates.

T2 is HZ, not historical A2. One-sided h/z gates keep equality; h replaces GELU;
post-gate h-only OL1 has lambda1/trust budget1. Base retains GELU and no gates or
pressure. No extra clipping, new thresholds, retraining, or approximate pruning.

`01_prepare.py` checks all12 model-file hashes against retained timing manifests,
retains checkpoint metadata, verifies the full MiniPile train/validation cache
hashes and saves training blocks0:128 for kernel development. Validation retains
all500 documents:338 complete blocks,692224 input tokens,691886 predictions,
1444 excluded tail tokens. Data/tokenizer revisions remain those in research/DATA.

## Why this run is needed

The final paper's scale frontier uses opt073 at70M, not the later qualified
Run051 sparse_c. Run051 already beats native Base at low thresholds; most of
its gain comes from dense optimization. This run must beat that stronger result,
not present it as new. At31M, Run065 shows the joint output stage is slower than
native and its kappa0 short-row prepass completes no rows. These motivate
independent h/z policies and efficient dense fallbacks, not a promised speedup.

The affected paper claim is size-dependent kernel efficiency in the cross-scale
quality/latency figure and kernel appendix. Operational comparisons keep the
trained scalar gates; this is not the later14M corner-tile intervention. No
manuscript edits or finding promotion are authorized automatically.

## Implemented search and measurements

`kernels.py` implements two exact sparse representations. Packed union stores
active feature indices and gated row values together; its consumer avoids
re-reading and re-gating the original activation. Block lists retain contiguous
16-feature chunks and skip wholly empty chunks. Both rebuild conversion buffers
on every forward. Neither truncates a support list. Row groups4/8/16 and output
tiles64/128 yield12 new candidates, alongside3 dense and3 historical union
controls. The 18-candidate list is fixed; further scientific search changes
after execution need a new numbered run.

`03_screen.py` observes actual joint inputs on training blocks0:16 (development)
and64:80 (confirmation), across kappa0/.01/.05. Per size/site/layer, minimax
development performance proposes one sparse choice. It must be at least5%
faster than the fixed efficient dense choice at every threshold/split, with
component qualification. Confirmation can veto, not select a new sparse winner.
One policy is frozen across the complete threshold cohort. A dense fallback is
an acceptable negative sparse result. No validation-based tuning.

`04_benchmark.py` retains native eager as the numerical anchor and seven paired
graph modes: native, previous, efficient dense, new, conversion-preserving
no-skip, h-dense, z-dense. Base receives the same efficient dense policies with
gates disabled.31M keeps Run054's other components;70M keeps Run051's scaffold.
Dense optimization, sparse benefit and implementation-transfer benefit are
separately attributable. Whole-forward host timing is primary; CUPTI traces are
separate diagnostics and never rescaled into host totals.

BF16,FP32 accumulation,TF32/reduced BF16 reductions disabled,B1/T2048,uncached
full50304-vocabulary logits. Timing includes gates, scans, packing, indices,
projections and output writes; compilation/static weight layout preparation,
capture and equal input staging are excluded. Three fresh processes,64 fixed
inputs,7 paired passes give1344 samples/mode/checkpoint. Replicate order reverses
between rounds. One physical RTX5090 for the full final cohort.

Every mode is checked on all338 blocks against its own native eager checkpoint:
per-logit .25+.02*abs(reference),relativeL2<=.02,absolute pooled loss delta<=.001,
finite outputs. Canonical FP16 loss stays distinct from BF16 inference loss.
Failure remains recorded and cannot produce a usable speedup claim.

`diagnostics.py` collects complete-validation h/z exact/near-zero counts at
.001/.01,RMS/L2,row/union/tile occupancy, per-parameter weight norms, logical
h/z products and padded tensor-core positions. Actual metadata lists are checked
against independent support masks. Counters are pooled before division. PTX,
LLVM and register/compiler metadata are retained. Work bypass is not a direct
hardware instruction sample or memory-traffic measurement; mapping it to MMA
instructions requires inspection of the retained compiled path. Canonical
model-wide R_model and training gradient/OL1 histories remain in source runs;
they are not inferred anew from checkpoint inference.

Success target: >=5% full-forward improvement over the strongest prior qualified
implementation, also faster than native Base, at a low threshold and unchanged
checkpoint loss. All raw deltas and process variation will be reported even
below the target. A sparse-execution claim additionally requires improvement
over the efficient matched dense control. Stop after the bounded search or
the cost/time cutoff if gains fail qualification or disappear end-to-end.
An unsuccessful search does not prove all possible kernels uncompetitive.

## Execution and retention

`05_execute.py` runs one detached sequential pipeline with an exclusive GPU
lock and a20-minute retrieval reserve. `06_setup.sh` pins the retained runtime
under /workspace. `07_cloud.py` scopes upload/status/retrieval to one owned Pod,
verifies the archive and every member, and never creates or deletes resources.
`08_reduce.py` requires the complete12x3 final cohort, oneGPU UUID, stable
selection identities and full quality coverage. It preserves all thresholds,
qualification failures and strong Base references.

Retain checkpoints locally unchanged; transfer12 final models/configs (about
2.42GB) plus validation/training sample and frozen sources (about2.49GB total).
Return logs, raw timing pairs, selections, failures, full-validation numerical
checks/counters, profiles, compiler artifacts, source/runtime identities and
hash inventory. No training cache, optimizer states or new checkpoints are
needed remotely. Hash-verify all agreed artifacts before Pod deletion. Existing
Pods and network volumes are unrelated and untouched.

Run-local PDF figures/observations and rebuttal interpretation follow verified
execution. Plot quality on X, latency on Y, one panel with all requested
thresholds and references. No result or improvement is claimed by preparation.

See `prelaunch/launch-proposal.md` and `prelaunch/verification.json` for actual
test results, representative fit, ETC and proposed spend before launch.

Prelaunch integration repair: `local-benchmark70-001` passed its numerical
checks but failed when Python resolved `diagnostics` to Run049's historical
module. The benchmark now loads the run-local diagnostic module by explicit
path and unique name. A fresh training-only selection and smoke verify the
repair; the original failed attempt remains retained. This changes diagnostic
module resolution only. Projection kernels, thresholds and arithmetic are
unchanged. The earlier 31M smoke predates this import repair. The original
unused bundle is retained locally as `input-001-pre-import-fix.tar`; the
current bundle receipt identifies the rebuilt launch package.

## Post-hoc explanation of rejected candidates

After the 31M screen selected dense at all twelve sites, an additional diagnostic
was prepared in `report/12_candidate_diagnostics.py`. It examines each site's
already frozen development winner, its conversion-preserving no-skip control,
and its already fixed dense comparator. The identical rule applies to 70M.
It reuses all original 32 training blocks at each of kappa0/.01/.05; it does not
select a replacement, change thresholds, or use validation for tuning.
Actual conversion buffers are checked against the independent support oracle,
with paired component timing and separate CUPTI conversion/consumer traces.
This is a post-hoc explanation within the approved work/bypass diagnostics,
not part of the original selection evidence. It runs sequentially only after
the complete main cohort, on the same GPU and within the existing deadline
and cost cap. No-skip consumes original gated X at full K while retaining
conversion, so its contrast is not an isolated change in MMA instructions.

`report/11_structure.py` separately derives counterfactual packed work from
the retained complete support histograms, including rejected candidates.
These estimates are labeled as such and are distinct from checked runtime
buffers or hardware counters. Its work arithmetic passed45 synthetic checks
against the independent operand oracle, including dense and all-zero inputs.

## Verified result and closeout

The fixed search selected dense at all31M sites and existing union kernels at
four70M h sites. Neither new packed/block family was selected. At31M kappa0,
complete-forward latency is0.639938ms versus0.950997ms native PyTorch, with
exact numerical output/loss equality; this is efficient dense fallback, not a
sparse-execution gain. At70M kappa0 the revised policy is1.193360ms versus
1.198821ms previous and1.653125ms native. Its0.456% gain versus previous falls
below the5% target; kappa.01 gains0.246%, while.05/.1/.5 regress. Strong Base
comparisons and every measured threshold remain in the observation.

All792 cloud operator checks,2592 screen candidate cells,84 final cells across
36 processes, and144 post-hoc component comparisons qualified. The full cohort
contains112896 host timing observations and complete338-block qualification
per mode/process.47 post-hoc analysis tests pass, including rejection of
incomplete profiler launch counts. The prelaunch257-test bootstrap result
remains in the verification records.

All1915 returned files and the20,724,429-byte archive passed SHA256 verification.
The main pipeline and both96-block post-hoc runs exited0. Post-hoc CUPTI traces
at kappa.05 omit events (24/72 site sets); their time breakdowns are unavailable,
not normalized from incomplete totals. The kappa0/.01 traces, primary host
timing, numerical checks and work counters remain available. Hardware MMA
counters were inaccessible; padded-work evidence is explicitly derived.

Pod`h4rfgwde1n8767` was deleted and absence verified at21:16:43UTC. Its stop task
was removed. The failed first Pod is also absent. No task-owned compute or
independent network volume remains; unrelated stopped Pods/shared volumes were
untouched. Provisional new-resource cost isUSD4.07, withinUSD12; theUSD2.85
provider ledger at closeout is incomplete. See`prelaunch/billing-closeout.json`.

Reproduce analysis from the retained local artifact tree:

```powershell
$run = 'runs/077-2026-11-06-low-threshold-kernels'
$artifacts = "$run/transfer/verified-001/artifacts"
.venv/Scripts/python.exe "$run/report/09_evidence.py" --artifacts $artifacts
.venv/Scripts/python.exe "$run/report/11_structure.py" --artifacts $artifacts --output "$run/results/structure-evidence.json"
.venv/Scripts/python.exe "$run/report/14_mechanism.py" --artifacts $artifacts
.venv/Scripts/python.exe "$run/report/15_profile31.py" --artifacts $artifacts
.venv/Scripts/python.exe "$run/report/10_plot.py"
```

These scripts never select a replacement policy. The PDF was rendered with
Poppler and visually checked; all84 cells occupy one quality-X/latency-Y panel.
The manuscript and promoted research findings remain unchanged.
