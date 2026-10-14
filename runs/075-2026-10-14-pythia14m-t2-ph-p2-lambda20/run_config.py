"""Run-local T2 pressure comparison and reused full-pass data primitives."""
from copy import deepcopy
import hashlib
import math
from pathlib import Path
from typing import Any, Mapping
import yaml
from sparsity_research.pressure import parse_pressure_config
from sparsity_research.sites import resolve_topology_and_gates
from frozen import load_run004_module
from topology import register
register()

RUN_DIR = Path(__file__).resolve().parent
REPO_ROOT = RUN_DIR.parents[1]
DEFAULT_CONFIG = RUN_DIR / 'config.yaml'
EXPECTED_INITIAL_PARAMETER_SHA256 = 'ece58512e94ee2f97d17278fe8af4c1abef9c5f7f9dbdd4087e36d7f67d7af57'
EXPECTED_SCHEDULE_SHA256 = 'f1755812b4f70806bd137ee900c9338f64c4c2074b6dd8b7661e6bde9b141faa'
_BASE = load_run004_module('_run075_config_base', 'run_config.py')
_BASE.RUN_DIR, _BASE.REPO_ROOT = RUN_DIR, REPO_ROOT
mapping = _BASE.mapping
repo_path = _BASE.repo_path
load_verified_caches = _BASE.load_verified_caches
build_schedule = _BASE.build_schedule
microbatches_for_step = _BASE.microbatches_for_step
require_cuda = _BASE.require_cuda
seed_everything = _BASE.seed_everything
require_training_cache = _BASE.require_training_cache
require_validation_coverage = _BASE.require_validation_coverage
parameter_sha256 = _BASE.parameter_sha256
inventory_content_sha256 = _BASE.inventory_content_sha256
cache_identity = _BASE.cache_identity
git_identity = _BASE.git_identity
write_json = _BASE.write_json

def load_config(path=DEFAULT_CONFIG):
    value = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    validate_config(value)
    return value

def condition_specs(config):
    rows = []
    c = mapping(config, 'conditions')
    for recipe, sites in c['pressure_recipes'].items():
        for method_label, method in c['pressure_methods'].items():
            for threshold in c['gate_thresholds']:
                for weight in c['pressure_weights']:
                    token = f'{float(threshold):g}'.replace('.', 'p')
                    weight_token = f'{float(weight):g}'.replace('.', 'p')
                    rows.append({'id':f't2-{recipe}-{method_label}-kappa-{token}-lambda-{weight_token}',
                        'order':len(rows)+1, 'topology_id':'HZ',
                        'active_sites':['h','z'], 'gate_operator':'one_sided_threshold',
                        'gate_threshold':float(threshold), 'pressure_recipe':recipe,
                        'pressure_method':method['method'],
                        'pressure_sites':list(sites),
                        'pressure_weight':float(weight),
                        'step_budget':method['step_budget'],
                        'is_control':False})
    return rows

def resolved_condition_config(config, condition):
    resolved = deepcopy(dict(config))
    resolved['condition'] = deepcopy(dict(condition))
    resolved['model'].update(topology_id='HZ', site_gate=None, site_gates={
        site:{'operator':condition['gate_operator'],
              'kappa':float(condition['gate_threshold'])} for site in ('h','z')})
    resolve_topology_and_gates('HZ', None, resolved['model']['site_gates'])
    resolved['activation_pressure'] = {'method':condition['pressure_method'],
        'sites':list(condition['pressure_sites']), 'weight':condition['pressure_weight'],
        'step_budget':condition['step_budget'], 'eps':1e-12}
    parse_pressure_config(resolved['activation_pressure'])
    return resolved

def worker_conditions(config, worker_id):
    assignments = mapping(config['runpod'], 'worker_assignments')
    by_id = {r['id']:r for r in condition_specs(config)}
    return [deepcopy(by_id[i]) for i in assignments[worker_id]]

def validate_config(config):
    if not isinstance(config, Mapping):
        raise ValueError('Config must be a mapping')
    m, c, t, v = (mapping(config, k) for k in ('model','conditions','training','validation'))
    if m.get('initialization') != 'random':
        raise ValueError('Random pretraining required')
    if not isinstance(m.get('revision'), str) or len(m['revision']) != 40:
        raise ValueError('Pinned architecture revision required')
    if any(isinstance(k,bool) or not isinstance(k,(int,float)) for k in c['gate_thresholds']):
        raise ValueError('Thresholds must be numbers, excluding booleans')
    if any(isinstance(w,bool) or not isinstance(w,(int,float)) or not math.isfinite(w) or w <= 0
           for w in c['pressure_weights']):
        raise ValueError('Pressure weights must be finite positive numbers')
    for row in condition_specs(config):
        if row['gate_operator'] != 'one_sided_threshold':
            raise ValueError('Only unilateral h/z gates supported')
        if not math.isfinite(row['gate_threshold']) or row['gate_threshold'] < 0:
            raise ValueError('Finite nonnegative threshold required')
        if tuple(row['pressure_sites']) not in (('h',),('h','z')):
            raise ValueError('Supported pressure sets are Ph and P2')
        if row['pressure_method'] not in ('l1_naive', 'orthogonal_l1'):
            raise ValueError('Only L1N and OL1 are supported')
        resolved_condition_config(config,row)
    ids = [r['id'] for r in condition_specs(config)]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Conditions must be nonempty and unique')
    assigned = [i for group in config['runpod']['worker_assignments'].values() for i in group]
    if sorted(assigned) != sorted(ids):
        raise ValueError('Each condition must be assigned exactly once')
    pod_workers = [w for workers in config['runpod']['pod_workers'].values() for w in workers]
    if sorted(pod_workers) != sorted(config['runpod']['worker_assignments']):
        raise ValueError('Every worker must occur on exactly one Pod')
    for key in ('max_steps','micro_batch_size','gradient_accumulation_steps','global_batch_size'):
        if isinstance(t.get(key),bool) or not isinstance(t.get(key),int) or t[key] <= 0:
            raise ValueError(f'Invalid {key}')
    if t['micro_batch_size'] * t['gradient_accumulation_steps'] != t['global_batch_size']:
        raise ValueError('Batch decomposition mismatch')
    for key in ('peak_learning_rate','minimum_learning_rate','weight_decay','gradient_clip_norm','warmup_fraction'):
        if not math.isfinite(float(t[key])) or float(t[key]) < 0:
            raise ValueError(f'Invalid {key}')
    if not 0 <= t['warmup_fraction'] <= 1 or t['minimum_learning_rate'] > t['peak_learning_rate']:
        raise ValueError('Invalid LR schedule')
    if t.get('fp16_boundary_overflow_policy') != 'skip_entire_boundary':
        raise ValueError('Atomic overflow handling required')
    if (v.get('documents'),v.get('complete_sequences'),v.get('input_tokens'),v.get('excluded_tail_tokens')) != (500,338,692224,1444):
        raise ValueError('Full validation required')
    if config['diagnostics'].get('clipping_frontier') is not None:
        raise ValueError('Post-hoc clipping not approved')
    if not config['diagnostics'].get('gradient_interaction'):
        raise ValueError('Training-time gradient interaction required')
    if any(r['pressure_method']=='orthogonal_l1' for r in condition_specs(config)) and not config['diagnostics'].get('ol1_adaptive_directions'):
        raise ValueError('OL1 training geometry must be retained')
    checkpoints = config['checkpoints']
    if not checkpoints.get('retain_final') or t['max_steps'] not in checkpoints['model_steps'] or t['max_steps'] not in checkpoints['optimizer_steps']:
        raise ValueError('Final model/recovery retention required')

def run_code_identity():
    # Training/deployment identity stays stable when approved result analyses
    # are appended later. Enumerate only runtime dependencies, not report code.
    names = ('00_setup_remote.sh','01_validate_preflights.py','02_train.py','03_verify.py',
        '04_monitor.py','05_remote_preflight.py','06_build_cache_from_hf.py','07_prepare.py',
        '08_pipeline.sh','09_local_smoke.py','10_remote.py','11_vendor_wheels.py','12_deadline_guard.py',
        '13_local_stop_guard.ps1','14_stop_owned.ps1','15_transfer.py','17_latency_transport.py',
        'topology.py','frozen.py','initialization.py','optimizer_boundary.py','diagnostics.py','run_config.py','training.py')
    paths = [RUN_DIR/name for name in names]
    paths += [RUN_DIR/'inputs/random-initialization/provenance.json']
    paths += [RUN_DIR/'inputs/wheel-mirrors.json']
    paths += [RUN_DIR.parent/'004-2026-08-29-pythia14m-full-pass-l1n'/n for n in
              ('run_config.py','initialization.py','optimizer_boundary.py','diagnostics.py','06_build_cache_from_hf.py')]
    paths += [RUN_DIR.parent/name/'optimizer_boundary.py' for name in
              ('071-2026-10-11-pythia14m-t2-ph-p2-lambda',
               '073-2026-10-13-pythia14m-t2-ph-p2-l1n-lambda')]
    paths += list((REPO_ROOT/'src/sparsity_research').glob('*.py'))
    files = []
    digest = hashlib.sha256()
    for path in sorted(paths):
        name = path.relative_to(REPO_ROOT).as_posix()
        payload = path.read_bytes().replace(b'\r\n', b'\n')
        sha = hashlib.sha256(payload).hexdigest()
        files.append({'path':name,'bytes':len(payload),'sha256':sha})
        digest.update(f'{name}\0{sha}\n'.encode())
    return {'files':files,'content_sha256':digest.hexdigest(),'text_normalization':'CRLF to LF'}
