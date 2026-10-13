"""Full-coverage evidence checks; numerical failure is a retained result."""
import math

KEYS = {'ph', 'p2', 'ph_ol1', 'p2_ol1', 'base'}
MODES = {'eager':'native', 'native':'native_graph',
         'candidate':'candidate_graph', 'no_skip':'no_skip_graph'}


def audit_quality(result, smoke=False):
    if result['status'] != 'complete' or result['arguments']['smoke'] != smoke:
        raise ValueError('Completed evidence with matching smoke scope required')
    if set(result['quality']) != KEYS:
        raise ValueError('Five checkpoints required')
    blocks = 8 if smoke else 338
    coverage = (blocks, blocks*2047, None if smoke else 500,
                blocks*2048, None if smoke else 1444)
    modes, failures = {}, {}
    for key, quality in result['quality'].items():
        if tuple(quality[k] for k in ('blocks', 'prediction_tokens', 'documents',
                 'input_tokens', 'excluded_tail_tokens')) != coverage:
            raise ValueError('Complete validation coverage required')
        if set(quality['pass']) != set(MODES.values()):
            raise ValueError('All execution modes required')
        if not quality['pass']['native'] or not quality['pass']['native_graph']:
            raise ValueError('Native execution must qualify')
        modes.update({key+'_'+mode:quality['pass'][flag] for mode,flag in MODES.items()})
        if set(quality['gates']) != {'native_graph', 'candidate_graph', 'no_skip_graph'}:
            raise ValueError('All numerical gate modes required')
        failures[key] = {}
        for mode, gates in quality['gates'].items():
            if len(gates) != blocks or {g['input_index'] for g in gates} != set(range(blocks)):
                raise ValueError('Complete unique numerical gates required')
            if any(not isinstance(g['pass'], bool) for g in gates):
                raise ValueError('Boolean gate results required')
            if quality['pass'][mode] and not all(g['pass'] for g in gates):
                raise ValueError('Failed block mislabeled as qualified')
            failures[key][mode] = dict(failed_blocks=sum(not g['pass'] for g in gates),
                blocks=blocks, max_abs=max(g['max_abs'] for g in gates),
                max_relative_l2=max(g['relative_l2'] for g in gates))
    if any(not isinstance(flag,bool) for flag in modes.values()):
        raise ValueError('Boolean qualification required')
    if all(modes.values()) != result['qualified']:
        raise ValueError('Qualification flag differs')
    return modes, failures


def timing_modes(samples, checkpoints, inputs=64, passes=7):
    expected_modes = {key+'_'+mode for key in checkpoints for mode in MODES}
    if {row['mode'] for row in samples} != expected_modes:
        raise ValueError('Missing timing modes')
    seen = set()
    for row in samples:
        identity = (row['mode'], row['repeat'], row['input_index'])
        if identity in seen:
            raise ValueError('Duplicate timing pair')
        seen.add(identity)
        if any(not math.isfinite(row[k]) or row[k] <= 0 for k in ('host_ms','cuda_ms')):
            raise ValueError('Positive finite timings required')
    expected = {(m,r,i) for m in expected_modes for r in range(passes) for i in range(inputs)}
    if seen != expected:
        raise ValueError('Unmatched timing coverage')


def expected_attempts(config):
    return [f'lambda-{t}-r{r}-001' for t in config['lambda_tokens']
            for r in range(1,config['process_replicates']+1)]
