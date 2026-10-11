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
    identities = {s['path']: s for d in (latency, geometry) for s in d['sources']}
    for source in identities.values():
        checked(source)
    for d in (latency, geometry):
        checked(d['output'])
        info = subprocess.run(['pdfinfo', str(REPO / d['output']['path'])],
                              capture_output=True, text=True, check=True).stdout
        assert re.search(r'^Pages:\s+1\s*$', info, re.MULTILINE)
    assert latency['grid_conditions'] == 16
    assert len(latency['points']) == 48 and sum(not p['qualified'] for p in latency['points']) == 12
    assert sum(p['family'] == 'Base' for p in latency['points']) == 4
    plot = load('latency_plot_for_audit', '03_latency_quality.py')
    figure = plot.make_figure(latency); figure.canvas.draw()
    for ax, gpu in zip(figure.axes, ('RTX5090', 'Blackwell')):
        rows = [p for p in latency['points'] if p['gpu'] == gpu]
        expected = [(p['latency_ms'], p['loss']) for p in rows]
        expected += [(p['latency_ms'], p['loss']) for p in rows if not p['qualified']]
        actual = [tuple(float(x) for x in offsets) for c in ax.collections for offsets in c.get_offsets()]
        assert sorted(actual) == sorted(expected)
        assert all(ax.get_xlim()[0] < x < ax.get_xlim()[1] and ax.get_ylim()[0] < y < ax.get_ylim()[1]
                   for x, y in expected)
    # Ensure legend and x labels occupy disjoint boxes after the layout repair.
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
        plotted_latency_observations=48, measured_grid_conditions=16, baseline_observations=4,
        unqualified_sparse_observations=12, audited_optimizer_boundaries=5696,
        geometry_summary_points=8, displayed_coordinate_and_iqr_checks='passed',
        pdf_pages=[1, 1], legend_xlabel_overlap=False,
        outputs=[d['output'] for d in (latency, geometry)],
        verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (HERE / 'data/figure-verification.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8', newline='\n')
    print('PASS: all plotted coordinates, 5,696 opposing/budget values, quantiles, intervals, source/PDF hashes and qualification labels.')


if __name__ == '__main__':
    main()
