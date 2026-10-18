# Research Index

Compact current state; full history belongs to numbered runs and analyses.
[Historical navigation](ARCHIVE-INDEX-2026-10-04.md) preserves the earlier index.

## Current status

[Analysis046](../analyses/046-2026-10-18-t2-ph-p2-lambda-closeout/README.md)
closes the measured14M Ph/P2 OL1/L1N lambda1/1.5/2/5/10/20/50 step:28 points
plus Base, the requested loss/sparsity/MMA table and one five-panel PDF. Uses
FP16 loss/BF16 counters and marks lambda50 P2 L1N's unqualified K050 diagnostic.

[Run076](../runs/076-2026-10-15-pythia14m-t2-ph-p2-lambda50/results/REPORT.md)
completed four 14M lambda50/kappa0 conditions and six matched RTX5090 processes
with retimed lambda20/Base. K050 qualifies three new checkpoints; P2 L1N fails
input324 in each replicate and uses qualified native graph. FP16 loss5.241145–
5.895886, qualified latency.541990–.722486ms; Ph OL1 loss ordering depends on
FP16/BF16. All48 models/12 resume states verified; both Pods deleted. Estimated
USD12.33 withinUSD22, posted billing incomplete. Single seed; no manuscript edit.

[Run075](../runs/075-2026-10-14-pythia14m-t2-ph-p2-lambda20/results/REPORT.md)
completed four 14M lambda=20/kappa=0 OL1/L1N Ph/P2 conditions and six matched
RTX5090 processes with retimed lambda=10/Base. All K050 checks pass; all 48 models/
12 resume states locally verified; both Pods deleted. Loss 5.235405–5.670575 and
latency 0.556136–0.577506ms: higher loss/lower latency than lambda=10. Provisional
USD11.28 within USD22; posted billing incomplete. Single seed; no manuscript edit.

[Run074](../runs/074-2026-10-13-pythia14m-t2-ph-p2-lambda10/results/REPORT.md)
completed four14M lambda10/kappa0 OL1/L1N Ph/P2 conditions and six matched
RTX5090 processes with retimed lambda5/Base. All K050 checks pass; all48 models/
12 resume states and diagnostics locally verified; both owned Pods deleted.
Lambda10 loss5.222345-5.493936, latency.548658-.559857ms versus qualified Base
.620029ms/loss5.208583: lower latency with worse quality. OriginalUSD25 cap
exceeded after local guard disappearance; user approvedUSD4 recovery, successful
scheduled stops. ProvisionalUSD41.90 total; postedUSD41.043182 is incomplete.
Single-seed/frozen workload; no manuscript edit or promoted finding.

[Run073](../runs/073-2026-10-13-pythia14m-t2-ph-p2-l1n-lambda/results/REPORT.md)
completed eight14M L1N Ph/P2 lambda1/1.5/2/5 conditions and twelve matched
RTX5090 processes with same-lambda OL1/Base. All K050 checks qualify; artifacts
verified locally; all three owned Pods deleted. Ph lambda1.5 loss5.115077,
latency0.635748ms versus strongest qualified Base0.714853ms in that group.
Ph lambda1/1.5/2 improve measured quality/latency over Base; P2 trades worse
quality for lower latency. Canonical training and full layer/MMA tables retained.
EstimatedUSD25.78 withinUSD30; posted billing incomplete. Single-seed/frozen
workload evidence; no manuscript edit or promoted finding.

[Run072](../runs/072-2026-10-12-pythia14m-lambda-rtx5090/results/REPORT.md) completed
the retained-lambda RTX5090 diagnostic: all nine full processes qualify frozen
K050, including lambda1 controls and Base. Evidence verified; Pod deleted.
GPU/driver environment changed together, so hardware alone is not isolated.

[Run071](../runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda/results/REPORT.md) completed
the confirmed 14M T2/Ph-P2 lambda1.5/2/5 sweep at kappa0/b1. Higher lambda worsens
canonical FP16 loss in both recipes. Nine Blackwell benchmark processes qualify
native modes; frozen K050 fails the unchanged logit bound, so sparse speedup is
unestablished. All artifacts are locally verified; both Pods deleted. Estimated
cost USD21.13 within USD30; posted billing remains partial.
[Analysis045](../analyses/045-2026-10-11-t2-ph-p2-lambda-sweep/README.md) provides
loss, per-layer sparsity/MMA and OL1 tables, plus the complete measured 14M
Ph/P2 single-panel quality-X/latency-Y grid, quality/latency versus lambda,
and OL1 geometry PDFs. [Plotting](PLOTTING.md) records the user's axis convention.

[Run070](../runs/070-2026-10-10-pythia14m-t2-p0-p2-rebuttal/results/REPORT.md)
completed ten 14M T2/P0-P2 conditions and fifteen qualified RTX5090 latency
processes. P2 improves quality/latency over P0 at kappa 0/.01/.05 but worsens
quality at .1/.5; matched Ph has lower loss at every threshold. All artifacts
are locally verified, the PDF passed visual QA, and all three owned Pods are
deleted. GPU cost is estimated USD31.75; final billing is still pending.
[Analysis044](../analyses/044-2026-10-11-t2-ph-p2-ol1-geometry/README.md) adds the requested Ph/P2 OL1 geometry figure.

[Analysis043](../analyses/043-2026-10-09-global-tile-head-frontier/README.md)
consolidates 87 retained 14M execution points, common latency decomposition and
Ph versus Ph+head global OL1 geometry. No head point extends the observed
14M envelope; T2 tile kappa=.1 does. The frontier follows Analysis041 panel (b).
Six verified PDFs and tables distinguish trained
body/head gates, precision and timing coverage. Local descriptive analysis;
no new GPU run, manuscript change or finding promotion.

[Run068](../runs/068-2026-10-08-pythia14m-aligned-vocabulary-tiles/results/REPORT.md)
completed fresh 14M Ph+head models: head16x16 kappa=.1/.5, h/z8x16 kappa=0. Loss is
5.560725/5.882600; empty head tiles 39.878%/70.763%. Sparse full-forward changes
+1.03%/-3.10% versus native dense. All six processes match native logits/loss
exactly; artifacts are hash-verified locally and both owned Pods are deleted.

[Run066 training](../runs/066-2026-10-08-pythia14m-vocabulary-tile-gates/results/REPORT.md)
and [Run067 timing](../runs/067-2026-10-08-pythia14m-sparse-vocabulary-kernel/results/DIAGNOSTICS.md)
retain the four head8 Ph/Ph+head models. Sparse full forward is 7.19-8.86% slower
than dense despite bypass savings; h/z arithmetic remains native dense.

[Analysis042](../analyses/042-2026-10-08-model-latency-decomposition/README.md)
retains full profiles from Runs064/065: tiled h/z at 14M, scalar at 31M/70M,
with common categories/colors. [Analysis041](../analyses/041-2026-10-04-corner-tile-versus-elementwise/README.md)
retains matched T2/T7 tile/scalar quality and latency comparisons.

## Working contracts and approved findings

- [Definitions](DEFINITIONS.md), [data](DATA.md), [methods](METHODS.md), [metrics](METRICS.md).
- [Workflow](WORKFLOW.md), [compute](COMPUTE.md), [RunPod](RUNPOD.md), [plotting](PLOTTING.md).
- [Manuscript crosswalk](MANUSCRIPT.md), [paper source](../manuscript/README.md), [backlog](BACKLOG.md).
- [F003: 70M h benefit and z limitation](findings/F003-70m-sparse-h-gain-does-not-establish-broad-hz-exploitation.md).
- [F004: closed P2 versus Ph comparison](findings/F004-14m-p2-ph-quality-and-latency.md).

The human selects direction and approves designs/launches. Verified artifacts
provide evidence. Existing foreign resources remain outside experiment ownership.
