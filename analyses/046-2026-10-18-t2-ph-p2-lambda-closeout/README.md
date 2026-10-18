# Analysis046: closeout of the 14M OL1/L1N lambda sweep

Status: complete local consolidation, 18 October 2026. This closes the measured
research step at lambda={1,1.5,2,5,10,20,50}: T2/Ph and T2/P2 with OL1 and L1N,
28 recipe/weight points plus the native Base reference. No new training or
benchmark was needed.

- [Requested recipe-by-lambda table](results/SUMMARY.md): each cell is
  [validation loss, h/z exact-zero sparsity (%), h/z MMA bypass (%)].
- [Single five-panel PDF](figures/01-14m-lambda-loss-sparsity-mma.pdf): lambda
  versus loss, h sparsity, z sparsity, h MMA bypass and z MMA bypass. All four
  recipe/method curves, all seven weights and Base are included.
- [Unrounded values and pooled integer counts](results/metrics.csv).
- [Caption, results and caveats](observations/001-lambda-closeout.md).
- [Input/output hashes and numerical checks](data/provenance.json).
- [Rendered-figure QA receipt](data/figure-qa.json).

Canonical FP16 validation loss is retained exactly as in the requested table.
Sparsity and bypass come from the BF16 RTX5090 benchmark diagnostics. These
precisions are explicit; no FP16/BF16 loss values are mixed. K050 counters at
T2/P2 L1N lambda50 remain diagnostic because that implementation failed its
elementwise-logit qualification. The point is marked with an open square in
both bypass panels and an asterisk in the table. This does not invalidate the
native checkpoint's validation loss or imply a measured speedup.

## Sources and comparison boundary

The reduction reads checkpoint/per-layer tables from [Run073](../../runs/073-2026-10-13-pythia14m-t2-ph-p2-l1n-lambda/results/REPORT.md),
[Run074](../../runs/074-2026-10-13-pythia14m-t2-ph-p2-lambda10/results/REPORT.md),
[Run075](../../runs/075-2026-10-14-pythia14m-t2-ph-p2-lambda20/results/REPORT.md)
and [Run076](../../runs/076-2026-10-15-pythia14m-t2-ph-p2-lambda50/results/REPORT.md).
Retained same-lambda OL1 controls cover the lower weights in Run073. Repeated
references are checked for exact agreement and shown once; their timings are
not pooled. Earlier Run071 Blackwell counters are not used.

All models have 14,067,712 parameters, six layers, hidden128/FFN512. Each
gated condition uses kappa_h=kappa_z=0, matching random initial parameter bytes,
model/data seeds1234, the same realized block schedule and 712 successful
updates (1,493,172,224 input tokens). T2 gates h (replacing GELU) and z
(concatenated post-PV context before W_o). Ph pressures six h tensors; P2
pressures twelve h/z tensors, averaging within each tensor and then across
tensors. L1N jointly clips task+lambdaL1 before AdamW; OL1 uses task-only
moments, a conflict-projected correction and relative norm budget1. Equal lambda
does not imply equal effective pressure or isolate orthogonalization alone.
Historical training devices/sessions differ and only one seed/horizon is observed.

Validation covers all500 MiniPile documents: 338 complete2048-token blocks,
692224 input/691886 predicted tokens, with1444 tail tokens excluded. Exact
zeros and MMA atoms pool integer counts across six layers before division.
MMA bypass is bypassed/(issued+bypassed), including padding and SIMT
substitution. It differs from scalar sparsity, logical opportunity and latency.

The manuscript connection is the activation-pressure objective and OL1 update
in `manuscript/draft/08-appendix-interventions.tex`, and the quality/execution
boundary in `12-appendix-kernel-validation.tex`. This closeout preserves
descriptive observations; it does not alter manuscript TeX or promote a new finding.

## Reproduce

```powershell
.venv/Scripts/python.exe -X utf8 analyses/046-2026-10-18-t2-ph-p2-lambda-closeout/01_summary.py
```

The script checks all 50 source checkpoint rows against their six-layer integer
counts, exact repeated-reference agreement and complete 28-point coverage before
writing the table, unrounded CSV, PDF and provenance. It retains the failed
K050 flag and uses a logarithmic lambda axis with every measured weight labeled.
Publication output is PDF only; rendering previews are kept under ignored `tmp/`.

## Repository closeout

The user's request also includes committing all remaining repository changes
and pushing to origin. Older small Run032/Run073 infrastructure records and the
existing `refs/20260504_research_wrapup.pdf` are included as present-day closeout
material, without fabricating historical commits. Run074's missing local-artifact
ignore rules are added: transfer/source bundles, checkpoint staging, extracted
vendor/runtime trees, host keys and retrieval duplicates remain local. Run032's
probe receiver contains a one-time transfer code and is excluded from Git.
No dataset, checkpoint weights, cache or credentials are intentionally staged.
