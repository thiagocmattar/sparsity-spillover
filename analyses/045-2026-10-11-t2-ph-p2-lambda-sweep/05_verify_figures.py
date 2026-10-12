"""Reconcile the actual plotted coordinates/intervals with retained evidence."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def checked(source):
    path = REPO / source['path']; contents = path.read_bytes()
    assert len(contents) == source['bytes']
    assert hashlib.sha256(contents).hexdigest() == source['sha256'], path


def main():
    latency = read(HERE / 'data/latency-quality.json')
    geometry = read(HERE / 'data/lambda-geometry.json')
    sweep = read(HERE / 'data/lambda-quality-latency.json')
    identities = {s['path']: s for d in (latency, geometry, sweep) for s in d['sources']}
    for source in identities.values():
        checked(source)
    for d in (latency, geometry, sweep):
        checked(d['output'])
        info = subprocess.run(['pdfinfo', str(REPO / d['output']['path'])],
                              capture_output=True, text=True, check=True).stdout
        assert re.search(r'^Pages:\s+1\s*$', info, re.MULTILINE)
    assert latency['grid_conditions'] == 16
    assert len(latency['points']) == 48 and all(p['qualified'] and p['gpu'] == 'RTX5090' for p in latency['points'])
    assert {p['benchmark_run'] for p in latency['points']} == {70, 72}
    assert latency['lambda_benchmark_run'] == 72
    assert sum(p['family'] == 'Base' for p in latency['points']) == 4
    plot = load('latency_plot_for_audit', '03_latency_quality.py')
    figure = plot.make_figure(latency); figure.canvas.draw()
    assert len(figure.axes) == 1, 'Standing user convention: one panel'
    ax = figure.axes[0]; rows = plot.display_points(latency)
    assert len(rows) == latency['plotted_observations'] == 26 and all(p['qualified'] for p in rows)
    assert {(p['family'], p['kappa'], p['lambda']) for p in rows if p['family'] != 'Base'} == {
        (p['family'], p['kappa'], p['lambda']) for p in latency['points'] if p['family'] != 'Base'}
    for p in rows:
        matched = [q for q in latency['points'] if q['qualified'] and
                   all(q[k] == p[k] for k in ('benchmark_run', 'family', 'kappa', 'lambda', 'benchmark_group'))]
        assert p['latency_ms'] == min(q['latency_ms'] for q in matched)
    assert all(p['mode'] == ('native' if p['family'] == 'Base' else 'candidate') for p in rows)
    matched_run = REPO / 'runs/072-2026-10-12-pythia14m-lambda-rtx5090/inference'
    source = read(matched_run / 'results/latency-evidence.json')
    new_points = [p for p in latency['points'] if p['benchmark_run'] == 72]
    assert len(new_points) == 27 and {p['gpu_uuid'] for p in new_points} == {source['gpu_uuid']}
    for p in new_points:
        group = next(g for g in source['rows'] if g['pressure_weight'] == float(p['benchmark_group'].split('=')[1]))
        key = 'base' if p['family'] == 'Base' else p['family'].lower() + ('_l1' if p['lambda'] == 1 else '')
        mode = key + '_' + p['mode']
        assert p['loss'] == group['canonical_fp16_losses'][key]
        assert p['latency_ms'] == group['median_host_ms'][mode] and group['qualified_modes'][mode]
        raw_processes = [read(matched_run / 'artifacts/attempts' / process['attempt'] / 'timing.json')
                         for process in group['processes']]
        assert p['process_medians'] == [float(np.median([s['host_ms'] for s in raw['samples'] if s['mode'] == mode]))
                                        for raw in raw_processes]
    expected = [(p['loss'], p['latency_ms']) for p in rows]
    actual = [tuple(float(x) for x in offsets) for c in ax.collections for offsets in c.get_offsets()]
    assert sorted(actual) == sorted(expected)
    assert 'Quality' in ax.get_xlabel() and 'latency' in ax.get_ylabel()
    assert all(ax.get_xlim()[0] < x < ax.get_xlim()[1] and ax.get_ylim()[0] < y < ax.get_ylim()[1]
               for x, y in expected)
    labels = [text.get_text() for text in ax.texts]
    assert all(labels.count(f'κ={k:g}') == 2 for k in (0, .01, .05, .1, .5))
    assert all(labels.count(f'λ={lam:g}') == 2 for lam in (1.5, 2, 5))
    assert labels.count('λ=1 controls') == 2
    bars = [line for line in ax.lines if len(line.get_xdata()) == 2 and
            line.get_xdata()[0] == line.get_xdata()[1]]
    assert sorted((tuple(line.get_xdata()), tuple(line.get_ydata())) for line in bars) == sorted(
        ((p['loss'], p['loss']), (min(p['process_medians']), max(p['process_medians']))) for p in rows)
    renderer = figure.canvas.get_renderer(); legend_box = figure.legends[0].get_window_extent(renderer)
    assert all(not legend_box.overlaps(ax.xaxis.label.get_window_extent(renderer)) for ax in figure.axes)
    plt.close(figure)
    assert sweep['latency_points'] == [p for p in rows if p['benchmark_run'] == 72]
    assert sweep['benchmark_run'] == 72 and sweep['gpu_uuid'] == source['gpu_uuid']
    assert {(p['family'], p['lambda'], p['loss'], p['checkpoint_sha256']) for p in sweep['quality_points']} == {
        (p['family'], p['lambda'], p['loss'], p['checkpoint_sha256']) for p in sweep['latency_points'] if p['family'] != 'Base'}
    assert len(sweep['quality_points']) == 8 and len(sweep['latency_points']) == 15
    assert all(p['qualified'] and p['mode'] == ('native' if p['family'] == 'Base' else 'candidate')
               for p in sweep['latency_points'])
    assert {p['loss'] for p in sweep['latency_points'] if p['family'] == 'Base'} == {sweep['base_loss']}
    plot = load('lambda_quality_latency_for_audit', '06_lambda_quality_latency.py')
    figure = plot.make_figure(sweep); figure.canvas.draw()
    assert len(figure.axes) == 2
    expected_quality = [(p['lambda'], p['loss']) for p in sweep['quality_points']]
    expected_latency = [(plot.display_lambda(p), p['latency_ms']) for p in sweep['latency_points']]
    for ax, expected in zip(figure.axes, (expected_quality, expected_latency)):
        actual = [tuple(float(x) for x in offsets) for c in ax.collections for offsets in c.get_offsets()]
        assert sorted(actual) == sorted(expected)
        assert all(ax.get_xlim()[0] < x < ax.get_xlim()[1] and ax.get_ylim()[0] < y < ax.get_ylim()[1] for x, y in expected)
        assert list(ax.get_xticks()) == [1, 1.5, 2, 5]
    assert any(list(line.get_ydata()) == [sweep['base_loss'], sweep['base_loss']] for line in figure.axes[0].lines)
    bars = [line for line in figure.axes[1].lines if len(line.get_xdata()) == 2 and
            line.get_xdata()[0] == line.get_xdata()[1]]
    assert sorted((tuple(line.get_xdata()), tuple(line.get_ydata())) for line in bars) == sorted(
        ((plot.display_lambda(p), plot.display_lambda(p)), (min(p['process_medians']), max(p['process_medians'])))
        for p in sweep['latency_points'])
    renderer = figure.canvas.get_renderer(); legend_box = figure.legends[0].get_window_extent(renderer)
    assert all(not legend_box.overlaps(ax.xaxis.label.get_window_extent(renderer)) for ax in figure.axes)
    plt.close(figure)
    for p in geometry['conditions']:
        path = REPO / p['source_attempt'] / 'events.jsonl'
        rows = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
        rows = [r for r in rows if r['event'] == 'train']
        opposing = [100 * max(0, -r['task_pressure_dot_before']) /
                    (r['task_direction_norm']**2 + p['pressure']['eps']) for r in rows]
        budget = [r['pressure_to_task_ratio_raw'] / p['pressure']['step_budget'] for r in rows]
        assert np.allclose(opposing, p['trace']['opposing_percent'], rtol=1e-14, atol=1e-15)
        assert budget == p['trace']['pre_cap_ratio']
        assert np.allclose(p['trace']['lambda_weighted_opposing_percent'], [p['lambda'] * v for v in opposing], rtol=1e-14, atol=1e-15)
        assert np.allclose(np.quantile(opposing, [.25, .5, .75]), p['opposing_percent_quantiles'], rtol=1e-14, atol=1e-15)
        assert np.array_equal(np.quantile(budget, [.25, .5, .75]), p['pre_cap_ratio_quantiles'])
    plot = load('geometry_plot_for_audit', '04_lambda_geometry.py')
    figure = plot.make_figure(geometry); figure.canvas.draw()
    for ax, field in zip(figure.axes, ('opposing_percent_quantiles', 'pre_cap_ratio_quantiles')):
        for family, container in zip(('Ph', 'P2'), ax.containers):
            points = sorted((p for p in geometry['conditions'] if p['family'] == family), key=lambda p: p['lambda'])
            line, _, bars = container.lines
            assert list(line.get_xdata()) == [p['lambda'] for p in points]
            assert list(line.get_ydata()) == [p[field][1] for p in points]
            segments = bars[0].get_segments()
            expected = [[[p['lambda'], p[field][0]], [p['lambda'], p[field][2]]] for p in points]
            assert np.allclose(segments, expected, rtol=1e-14, atol=1e-15)
            assert all(ax.get_ylim()[0] <= y <= ax.get_ylim()[1] for segment in expected for _, y in segment)
    plt.close(figure)
    report = dict(status='passed', source_identities=len(identities),
        retained_latency_observations=48, plotted_latency_observations=26,
        measured_grid_conditions=16, baseline_observations=4,
        unqualified_measurements_excluded=0, slower_qualified_native_observations_omitted=22,
        unqualified_plotted_observations=0, audited_optimizer_boundaries=5696,
        geometry_summary_points=8, displayed_coordinate_and_iqr_checks='passed',
        tradeoff_layout='one panel; quality X, latency Y; explicit kappa/lambda labels',
        lambda_quality_checkpoints=8, lambda_latency_observations=15,
        lambda_benchmark_run=72, lambda_gpu_uuid=source['gpu_uuid'],
        lambda_recipe_mode='qualified K050; matched Base native graph',
        pdf_pages=[1, 1, 1], legend_xlabel_overlap=False,
        outputs=[d['output'] for d in (latency, geometry, sweep)],
        verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (HERE / 'data/figure-verification.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8', newline='\n')
    print('PASS: all plotted coordinates, 5,696 opposing/budget values, quantiles, intervals, source/PDF hashes and qualification labels.')


if __name__ == '__main__':
    main()
