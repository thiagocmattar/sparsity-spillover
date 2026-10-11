"""Pool matched BF16 activation zeros and instrumented h/z MMA work."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN070 = ROOT / 'runs/070-2026-10-10-pythia14m-t2-p0-p2-rebuttal/inference'
RUN054 = ROOT / 'runs/054-2026-09-24-pythia31m-t2-ph/latency'
RUN043 = ROOT / 'runs/043-2026-09-20-pythia70m-hz-h-only-ol1/latency'
RUN046 = ROOT / 'runs/046-2026-09-20-pythia70m-hz-h-only-ol1-kappa05/latency'
DIMENSIONS = {'14M': (128, 512), '31M': (256, 1024), '70M': (512, 2048)}
KAPPAS = (0., .01, .05, .1, .5)
COVERAGE = dict(blocks=338, documents=500, input_tokens=692224, excluded_tail_tokens=1444)


def identity(path):
    raw = path.read_bytes()
    return dict(path=path.relative_to(ROOT).as_posix(), bytes=len(raw),
                sha256=hashlib.sha256(raw).hexdigest())


def pool_site(activation_rows, work_rows):
    """Sum integer numerators/denominators before dividing; retain SIMT work."""
    zeros = sum(r['exact_zero_count'] for r in activation_rows)
    elements = sum(r['total'] for r in activation_rows)
    issued = sum(r[0] for r in work_rows)
    bypassed = sum(r[1] for r in work_rows)
    simt = sum(r[2] for r in work_rows)
    assert all(type(v) is int for v in (zeros, elements, issued, bypassed, simt))
    assert 0 <= zeros <= elements and elements > 0
    assert min(issued, bypassed, simt) >= 0 and issued + bypassed > 0
    return dict(exact_zero_count=zeros, activation_elements=elements,
        sparsity_percent=100 * zeros / elements, issued_mmas=issued,
        bypassed_mmas=bypassed, dense_potential_mmas=issued + bypassed,
        mma_bypass_percent=100 * bypassed / (issued + bypassed), simt_products=simt)


def collect():
    sources = {Path(__file__).relative_to(ROOT).as_posix(): identity(Path(__file__))}

    def read(path):
        sources[path.relative_to(ROOT).as_posix()] = identity(path)
        return json.loads(path.read_text(encoding='utf-8'))

    def sealed_read(base, path, inventory):
        expected = next(r for r in inventory['files'] if r['path'] == path.relative_to(base).as_posix())
        actual = identity(path)
        assert actual['bytes'] == expected['bytes'] and actual['sha256'] == expected['sha256'], path
        return read(path)

    small = read(HERE / 'data/geometry.json')
    large = read(HERE / 'data/pressure-budget-scales.json')
    cohort = [dict(scale='14M', recipe='T2/' + c['family'], kappa=c['kappa'],
                   source_attempt=c['source_attempt']) for c in small['conditions']]
    cohort += [dict(scale=c['scale'], recipe='T2/Ph', kappa=c['kappa'],
                    source_attempt=c['source_attempt']) for c in large['conditions']]
    expected = {(s, 'T2/Ph', k) for s in DIMENSIONS for k in KAPPAS}
    expected |= {('14M', 'T2/P2', k) for k in KAPPAS}
    assert len(cohort) == 20 and {(c['scale'], c['recipe'], c['kappa']) for c in cohort} == expected
    inventories = {base: read(base / 'transfer/inventory-001.json')
                   for base in (RUN070, RUN043, RUN046)}
    ledger = read(ROOT / 'analyses/037-2026-09-24-14m-31m-70m-latency-quality/data/31m-results.json')
    rows = []
    for c in sorted(cohort, key=lambda c: (c['recipe'] != 'T2/Ph', list(DIMENSIONS).index(c['scale']), c['kappa'])):
        scale, recipe, kappa = c['scale'], c['recipe'], c['kappa']
        training = ROOT / c['source_attempt']
        manifest = read(training / 'manifest.json')
        train_inventory = read(training / 'transfer_inventory.json')
        assert manifest['status'] == 'completed' and manifest['completed_steps'] == 712
        assert manifest['activation_pressure'] == dict(method='orthogonal_l1',
            sites=['h'] if recipe == 'T2/Ph' else ['h', 'z'], weight=1., step_budget=1., eps=1e-12)
        assert manifest['topology']['active_sites'] == ['h', 'z']
        assert manifest['condition']['gate_threshold'] == kappa
        assert manifest['topology']['site_gates'] == {
            site: dict(operator='one_sided_threshold', kappa=kappa) for site in ('h', 'z')}
        assert manifest['seeds'] == dict(model=1234, data_order=1234)
        assert manifest['model']['architecture'] == f'EleutherAI/pythia-{scale.lower()}-deduped'
        model = next(r for r in train_inventory['files'] if r['path'] ==
                     manifest['checkpoints']['final']['path'] + '/model.safetensors')
        token = f'{kappa:g}'.replace('.', 'p')
        if scale == '31M':
            folder = RUN054 / f'artifacts/attempts/final-001-hz-h-ol1-kappa-{token}-r1'
            diagnostic = folder / 'runtime-diagnostics.json'
            metadata = read(folder / 'manifest.json')
            quality = read(folder / 'quality.json')
            data = read(diagnostic)
            for path in (diagnostic, folder / 'manifest.json', folder / 'quality.json'):
                assert identity(path)['sha256'] == ledger['sources_sha256'][path.relative_to(ROOT).as_posix()]
            assert metadata['status'] == 'completed' and metadata['qualified'] and metadata['scientific_measurement']
            assert not metadata['arguments']['smoke'] and not metadata['arguments']['local_calibration']
            assert metadata['arguments']['condition'] == manifest['condition']['id']
            checkpoint_files = metadata['checkpoint_files']
            kernel = metadata['implementation']['identity']
            coverage = {k: data[k] for k in COVERAGE}
        else:
            if scale == '14M':
                base = RUN070
                folder = base / f'artifacts/attempts/kappa-{token}-r1-001'
                family = 'ph' if recipe == 'T2/Ph' else 'p2'
                diagnostic = folder / f'diagnostics-{family}.json'
            else:
                base = RUN046 if kappa == .5 else RUN043
                index = 0 if kappa == .5 else KAPPAS.index(kappa)
                folder = base / f'artifacts/attempts/scientific-c{index:02}-r1-001'
                diagnostic = folder / 'diagnostics.json'
            data = sealed_read(base, diagnostic, inventories[base])
            metadata = sealed_read(base, folder / 'result.json', inventories[base])
            assert metadata['status'] == 'complete' and metadata['qualified']
            assert not metadata['arguments']['smoke'] and metadata['arguments']['replicate'] == 1
            checkpoint = metadata['checkpoints'][family] if scale == '14M' else metadata['checkpoint']
            assert checkpoint['dose'] == kappa and checkpoint['source_condition']['id'] == manifest['condition']['id']
            checkpoint_files = checkpoint['files']
            quality = metadata['quality'][family] if scale == '14M' else sealed_read(
                base, folder / 'quality.json', inventories[base])
            kernel = 'k050' if scale == '14M' else metadata['candidate']
            coverage = data['coverage']
        model_copy = next(r for r in checkpoint_files if r['path'].endswith('model.safetensors'))
        assert (model_copy['sha256'], model_copy['bytes']) == (model['sha256'], model['bytes'])
        assert coverage == COVERAGE and quality['blocks'] == 338 and all(quality['pass'].values())
        assert 'BF16' in data['precision'] and metadata['runtime']['gpu'] == 'NVIDIA GeForce RTX 5090'
        assert metadata['arguments']['replicate'] == 1
        layer_activations = data.get('per_site_layer', data.get('activation_rows'))
        site_stats = {}
        d, ffn = DIMENSIONS[scale]
        for site, width in (('h', ffn), ('z', d)):
            activation_rows = [r for r in layer_activations if r['name'].startswith(site + '.layer_')]
            assert {r['name'] for r in activation_rows} == {f'{site}.layer_{i}' for i in range(6)}
            assert all(r['nonfinite'] == 0 and r['total'] == COVERAGE['input_tokens'] * width for r in activation_rows)
            if 'h_z_work' in data:
                work = [data['h_z_work'][f'{site}.layer_{i}'] for i in range(6)]
                assert data['work_columns'][:2] == ['issued_mma', 'bypassed_mma']
            else:
                fields = data['hybrid_counter_fields']
                work = [[data['hybrid_counts_by_layer'][str(i)][fields.index(name)]
                         for name in (site + '_mma_issued', site + '_mma_bypassed', site + '_simt_products')]
                        for i in range(6)]
            potential = COVERAGE['blocks'] * math.ceil(2048 / 8) * math.ceil(d / 8) * math.ceil(width / 16)
            assert all(w[0] + w[1] == potential for w in work)
            pooled = pool_site(activation_rows, work)
            recorded = next(r for r in data['pooled_by_site'] if r['name'] == site)
            assert (pooled['exact_zero_count'], pooled['activation_elements']) == (recorded['exact_zero_count'], recorded['total'])
            site_stats[site] = dict(**pooled, layer_activations=[
                {k: r[k] for k in ('name', 'exact_zero_count', 'total')} for r in activation_rows],
                layer_mma_work=work)
        rows.append(dict(**c, checkpoint_model_sha256=model['sha256'], kernel=kernel,
            diagnostic=diagnostic.relative_to(ROOT).as_posix(), sites=site_stats))
    return dict(status='verified', coverage=COVERAGE, precision='BF16 candidate runtime operands',
        rows=rows, sources=list(sources.values()),
        sparsity='100*sum(exact_zero_count)/sum(activation_elements) over six layers and all 338 blocks.',
        mma_bypass='100*sum(bypassed_mmas)/sum(issued_mmas+bypassed_mmas); instrumented padded-M16/M8 potential.',
        caveat='MMA bypass includes short-row SIMT substitution; it is not zero-product opportunity, FLOPs saved or latency gain. '
               '31M uses opt073-31m-v1; 14M/70M use K050 and k050-70m-v2, in separate sessions.')


def main():
    data = collect()
    (HERE / 'data/sparsity-mma.json').write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8', newline='\n')
    lines = ['# T2 sparsity and MMA bypass by size and kappa', '',
        'All values are percentages, pooled over six layers and all 338 complete validation blocks '
        '(500 documents; 692,224 inputs; 1,444 tail tokens excluded). Sparsity is exact-zero '
        'fraction of the BF16 runtime operands used in the same untimed counter pass.', '',
        '| Model | Recipe | kappa | h sparsity (%) | z sparsity (%) | h MMA bypass (%) | z MMA bypass (%) |',
        '|---|---|---:|---:|---:|---:|---:|']
    for row in data['rows']:
        h, z = (row['sites'][s] for s in ('h', 'z'))
        lines.append(f"| {row['scale']} | {row['recipe']} | {row['kappa']:g} | "
            f"{h['sparsity_percent']:.2f} | {z['sparsity_percent']:.2f} | "
            f"{h['mma_bypass_percent']:.2f} | {z['mma_bypass_percent']:.2f} |")
    lines += ['', 'OL1 lambda=b=1; seed 1234; final step-712 checkpoints. ' + data['caveat'], '',
        'MMA bypass uses bypassed/(issued+bypassed) instructions in each kernel, including twofold row padding. '
        'Integer counts, per-layer reductions, checkpoint identities and source hashes are in '
        '[sparsity-mma.json](../data/sparsity-mma.json). Canonical FP16 training diagnostics are separate measurements.']
    (HERE / 'results/SPARSITY-MMA.md').write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
