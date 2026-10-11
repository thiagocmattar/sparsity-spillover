"""Check count weighting and the retained table's complete requested cohort."""
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('sparsity_mma', HERE / '04_sparsity_mma_table.py')
table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(table)


def test_unequal_denominators_pool_counts_and_simt_does_not_dilute_mma_bypass():
    activations = [dict(exact_zero_count=1, total=1), dict(exact_zero_count=0, total=9)]
    work = [[1, 1, 7], [9, 0, 3]]
    result = table.pool_site(activations, work)
    assert result['sparsity_percent'] == 10  # Layer-percentage average would be 50.
    assert result['mma_bypass_percent'] == 100 / 11  # Layer average would be 25.
    assert result['dense_potential_mmas'] == 11 and result['simt_products'] == 10


def test_retained_cohort_and_serialized_integer_ratios():
    data = json.loads((HERE / 'data/sparsity-mma.json').read_text())
    assert len(data['rows']) == 20
    assert {(r['scale'], r['recipe'], r['kappa']) for r in data['rows']} == (
        {(s, 'T2/Ph', k) for s in table.DIMENSIONS for k in table.KAPPAS}
        | {('14M', 'T2/P2', k) for k in table.KAPPAS})
    assert data['coverage'] == table.COVERAGE
    for row in data['rows']:
        for site in ('h', 'z'):
            counts = row['sites'][site]
            assert len(counts['layer_activations']) == len(counts['layer_mma_work']) == 6
            assert counts['sparsity_percent'] == 100 * counts['exact_zero_count'] / counts['activation_elements']
            assert counts['mma_bypass_percent'] == 100 * counts['bypassed_mmas'] / counts['dense_potential_mmas']
