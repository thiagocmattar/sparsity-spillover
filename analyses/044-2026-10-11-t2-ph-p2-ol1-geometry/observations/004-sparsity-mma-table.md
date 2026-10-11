# O004: T2 sparsity and MMA bypass across model sizes

Question: what are h/z sparsity and MMA-bypass rates for T2/Ph at 14M, 31M and
70M, and T2/P2 at 14M, at each kappa 0/.01/.05/.1/.5?

## Sources, method and coverage

All 20 rows use final step-712 checkpoints, model/data seed 1234 and OL1
lambda=b=1. The training cohort is the same as O001/O003: 14M Ph from
Runs041/044 and P2 from Run070, 31M Ph from Run054, and 70M Ph from Runs043/046.
The completed 31M replacement is used rather than its retired partial attempt.

Runtime diagnostics are from Run070's first qualified scientific process at
each threshold (both Ph/P2), Run054's final replicate-one process at each
threshold, and the original qualified K050 replicate-one processes in
Runs043/046. Every row covers all 500 validation documents: 338 complete
2,048-token blocks, 692,224 input tokens, six layers; 1,444 tail tokens excluded.
All source numerical-qualification pass flags are true. This table does not
substitute a timing sample or smoke test for full validation.

Sparsity is the exact-zero percentage of actual BF16 candidate operands in the
same untimed pass that produced the MMA counts. This differs from the separate
canonical FP16 training diagnostic, avoiding a precision mismatch between the
table's activation and execution columns. h is post-gate FFN intermediate input
to W2; z is post-gate concatenated attention context input to W_o. Both gates
are one-sided at the declared threshold; Ph pressures only h and P2 both h/z.

Pool all integer numerators/denominators across six layers before division:

```text
sparsity (%) = 100 * sum(exact_zero_count) / sum(activation_elements)
MMA bypass (%) = 100 * sum(bypassed_mmas) / sum(issued_mmas + bypassed_mmas)
```

The reducer checks per-layer and retained site-pooled activation counts,
all-layer completeness, finite operands, full coverage, checkpoint model SHA
identity against the training transfer inventory, pressure/topology/seeds, and
full-block numerical qualification. Runtime files match Run070/043/046 sealed
transfer inventories or Run054's previously verified Analysis037 source hashes.
Each MMA potential is independently reconciled to
`338 * ceil(2048/8) * ceil(output_width/8) * ceil(input_width/16)` per layer.
The [count record](../data/sparsity-mma.json) retains both per-layer and pooled
integers, source identities, checkpoint hashes and kernel labels.

## Table caption and result

**Exact activation sparsity and MMA bypass at h/z for T2 recipes.** All displayed
values are percentages rounded to two decimals. Rows vary model size, pressure
recipe and gate threshold; within each row the four measurements share BF16
operands and complete-validation coverage. The MMA denominator is the relevant
hybrid kernel's issued-plus-bypassed instruction potential, including row
padding. Short-row SIMT substitution is included in bypassed MMA counts.

The [table](../results/SPARSITY-MMA.md) contains all requested rows. At every
matched threshold, 14M P2 has lower h sparsity and h bypass than Ph, but higher
z sparsity and z bypass. At kappa 0, for example, Ph has 93.14% h zeros but
only 3.02% h MMA bypass, and 60.48% z zeros but 0.03% z bypass; P2 shifts these
to 88.44%/0.19% at h and 93.62%/35.78% at z. Scalar zeros alone therefore do not
determine matrix-instruction bypass. These measurements describe the implemented
combined pressure objective; P2 averages twelve rather than six capture tensors.

## Caveats and verification

MMA bypass is distinct from zero-product opportunity, scalar products/FLOPs
removed, and measured latency gain. The M8 hybrid paths issue padded M16 MMA
atoms; their dense potential includes twofold row padding. Nonzero short rows
may bypass MMA by running scalar SIMT work instead, and the 31M implementation
also has a duplicated scalar inspection prepass. SIMT products are retained
separately and do not enter the MMA denominator.

Kernels differ: 14M uses K050, 31M opt073-31m-v1 and 70M k050-70m-v2. The 70M
table uses the original K050 diagnostic rather than presenting it as the later
optimized execution. Sessions, widths and parameter vectors also differ; one
seed limits inference. This table supports descriptive comparisons of actual
operands/instruction counts, without a scaling law, site-isolated causal claim
or practical speedup claim. No manuscript narrative or finding is promoted.

Focused checks exercise unequal-denominator pooling, SIMT separation, complete
20-condition serialization and exact ratios from retained integers. The final
Markdown is reconciled to those counts at its displayed precision.
Two tests passed in 0.04s; all 80 displayed percentages and 92 source identities
passed verification. The [verification record](../data/sparsity-mma-verification.json)
pins the table and count-artifact hashes.

Source script: [04_sparsity_mma_table.py](../04_sparsity_mma_table.py).
Table: [SPARSITY-MMA.md](../results/SPARSITY-MMA.md).
