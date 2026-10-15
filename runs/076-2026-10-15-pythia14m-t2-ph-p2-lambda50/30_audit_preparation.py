"""Audit this approved lambda50 continuation against the executed lambda20 design."""
import ast
from copy import deepcopy
import hashlib
from pathlib import Path

from run_config import RUN_DIR as RUN, load_config, condition_specs, write_json


def main():
    prior = RUN.parent/'075-2026-10-14-pythia14m-t2-ph-p2-lambda20'
    import yaml
    expected = yaml.safe_load((prior/'config.yaml').read_text(encoding='utf-8'))
    actual = deepcopy(load_config())
    for value in (expected, actual):
        for key in ('name', 'run_id', 'runpod'):
            value.pop(key)
    expected['conditions']['pressure_weights'] = [50.0]
    if actual != expected:
        raise ValueError('Scientific inputs differ beyond the approved lambda change')
    conditions = condition_specs(load_config())
    if {(c['pressure_recipe'], c['pressure_method'], c['pressure_weight'], c['gate_threshold'])
            for c in conditions} != {(p, m, 50.0, 0.0)
                for p in ('ph', 'p2') for m in ('orthogonal_l1', 'l1_naive')}:
        raise ValueError('Four-condition cohort differs')
    frozen = []
    source = RUN.parent/'072-2026-10-12-pythia14m-lambda-rtx5090/inference'
    for name in ('00_precompile_hz.py', '02b_benchmark_hz.py', '20_analyze.py', 'hz_adapter.py', 'replay_hz.py'):
        payload = (RUN/'inference'/name).read_bytes()
        if payload != (source/name).read_bytes():
            raise ValueError(f'Frozen implementation differs: {name}')
        frozen.append(dict(path=f'inference/{name}', sha256=hashlib.sha256(payload).hexdigest()))
    for name in ('model.safetensors', 'provenance.json'):
        if (RUN/'inputs/random-initialization'/name).read_bytes() != (prior/'inputs/random-initialization'/name).read_bytes():
            raise ValueError('Random step-zero replay differs')
    sources = list(RUN.glob('*.py')) + list((RUN/'inference').glob('*.py'))
    for path in sources:
        ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    report = dict(status='passed', python_ast_sources=len(sources),
        scientific_input_difference_from_run075='Only conditions.pressure_weights: [20] -> [50]; identical model/data/seeds/schedule/training/validation/intervention methods/sites/checkpoints/diagnostics',
        frozen_k050_files=frozen, identical_random_step_zero_bytes=True)
    write_json(RUN/'prelaunch/source-audit-001.json', report)
    print(report, flush=True)


if __name__ == '__main__':
    main()
