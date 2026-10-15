"""Audit matched RTX5090 results without turning failed timings into speedups."""
from statistics import median
from io_utils import RUN, read, write, record, verify, checkpoint_map, module
from evidence import audit_quality, timing_modes, expected_attempts

helper = module('run076_timing_helpers', RUN/'20_analyze.py')


def collect_job(token, cfg):
    job_path = RUN/f'provenance/jobs/lambda-{token}.json'
    job = read(job_path)
    checkpoints = checkpoint_map(job)
    processes, samples, sources, diagnostics = [], [], [], {}
    indices = None
    source_files = [record(p) for p in sorted(list(RUN.glob('*.py'))+list(RUN.glob('*.sh')))]
    for replicate in range(1,cfg['process_replicates']+1):
        name = f'lambda-{token}-r{replicate}-001'
        path = RUN/f'artifacts/attempts/{name}'
        value = read(path/'result.json')
        timing = read(path/'timing.json')
        if (value['config'] != record(RUN/'config.json') or
            value['input_manifest'] != record(job_path) or value['checkpoints'] != checkpoints or
            value['source_files'] != source_files):
            raise ValueError('Frozen execution/input identity differs')
        if value['arguments']['replicate'] != replicate or value['arguments']['attempt'] != name:
            raise ValueError('Fresh process identity differs')
        runtime = value['runtime']
        if runtime['gpu'] != cfg['gpu'] or runtime['cuda'] != cfg['runtime']['cuda']:
            raise ValueError('Benchmark device/runtime differs')
        if value['peak_reserved_bytes'] > .9*value['total_memory_bytes']:
            raise ValueError('Insufficient memory headroom')
        modes, failures = audit_quality(value)
        timing_modes(timing['samples'], checkpoints, cfg['timing_inputs'], cfg['timing_passes'])
        if any(s['output_shape'] != [1,2048,50304] for s in timing['samples']):
            raise ValueError('Full-logit output contract differs')
        actual_indices = timing['indices']
        if len(actual_indices) != 64 or len(set(actual_indices)) != 64 or any(not 0<=i<338 for i in actual_indices):
            raise ValueError('Unique full-validation timing inputs required')
        if indices is not None and actual_indices != indices:
            raise ValueError('Timing inputs differ')
        indices = actual_indices
        processes.append(dict(attempt=name, qualified=value['qualified'],
            qualified_modes=modes, numerical_failures=failures, runtime=runtime,
            loss=value['loss'], elapsed_seconds=value['elapsed_seconds'],
            peak_reserved_bytes=value['peak_reserved_bytes'], samples=timing['samples']))
        samples.extend(timing['samples'])
        sources.extend(record(path/n) for n in ('result.json','timing.json','quality.json','manifest.json'))
        if read(path/'quality.json') != value['quality']:
            raise ValueError('Quality artifact differs from terminal result')
        for key in checkpoints:
            diagnostic_path = path/f'diagnostics-{key}.json'
            if diagnostic_path.exists():
                d = read(diagnostic_path)
                if key in diagnostics or d['status'] != 'complete' or d['coverage'] != dict(
                        blocks=338,documents=500,input_tokens=692224,excluded_tail_tokens=1444):
                    raise ValueError('Unique complete diagnostics required')
                diagnostics[key] = record(diagnostic_path)
    if set(diagnostics) != set(checkpoints):
        raise ValueError('Missing complete checkpoint diagnostics')
    host = {mode:median(s['host_ms'] for s in samples if s['mode']==mode)
            for mode in processes[0]['qualified_modes']}
    cuda = {mode:median(s['cuda_ms'] for s in samples if s['mode']==mode) for mode in host}
    qualified = {mode:all(p['qualified_modes'][mode] for p in processes) for mode in host}
    best = {key:min((key+'_'+m for m in ('eager','native','candidate') if qualified[key+'_'+m]),
                     key=lambda mode:host[mode]) for key in checkpoints}
    paired, references = {}, {}
    for key in checkpoints:
        local = [helper.geomean(helper.paired_ratio(p['samples'], best['base'],best[key],64,7))
                 for p in processes]
        paired[key] = dict(base_best_over_checkpoint_best=helper.geomean(local),
                          process_range=[min(local),max(local)],baseline_mode=best['base'],mode=best[key])
    for key in ('ph','p2'):
        for name, numerator, denominator in (
                ('best',best[key+'_ol1'],best[key]),
                ('native',key+'_ol1_native',key+'_native'),
                ('candidate',key+'_ol1_candidate',key+'_candidate')):
            if qualified[numerator] and qualified[denominator]:
                local = [helper.geomean(helper.paired_ratio(p['samples'],numerator,denominator,64,7))
                         for p in processes]
                references[key+'_'+name] = dict(reference_over_new=helper.geomean(local),
                    process_range=[min(local),max(local)],numerator=numerator,denominator=denominator)
    for process in processes:
        del process['samples']
    return dict(pressure_weight=job['pressure_weight'], processes=processes,
        qualified_modes=qualified, median_host_ms=host, median_cuda_ms=cuda,
        best_qualified_modes=best, qualified_paired_comparisons=paired,
        qualified_same_lambda_ol1_comparisons=references,
        canonical_fp16_losses={key:cp['canonical_validation_loss'] for key,cp in checkpoints.items()},
        paired_samples_per_comparison=1344, diagnostics=diagnostics, source_files=sources,
        input_manifest=record(job_path))


def main():
    cfg = read(RUN/'config.json')
    inventory = read(RUN/'transfer/inventory-001.json')
    for row in inventory['files']:
        verify(row)
    prepare = module('run076_verify_inputs', RUN/'01_prepare.py')
    prepare.verify_inputs()
    queue = read(RUN/'runtime/queue-status.json')
    if queue['stage'] != 'complete' or queue['completed'] != expected_attempts(cfg):
        raise ValueError('Complete queue required')
    jobs = [collect_job(token,cfg) for token in cfg['lambda_tokens']]
    uuids = {p['runtime']['gpu_uuid'] for job in jobs for p in job['processes']}
    if len(uuids) != 1 or 'unavailable' in uuids:
        raise ValueError('One recorded physical GPU required')
    value = dict(status='evidence_verified',gpu_uuid=next(iter(uuids)),rows=jobs,
        source_script=record(__file__),transfer_inventory=record(RUN/'transfer/inventory-001.json'))
    write(RUN/'results/latency-evidence.json',value)
    lines = ['# Run076: L1N and same-lambda OL1 references on RTX5090','',
        'Complete matched evidence: six fresh processes on one physical RTX5090. '
        'Four fresh lambda50 OL1/L1N models; retained lambda20/Base references; no kernel retuning or tolerance changes. Canonical FP16 quality is '
        'retained; BF16 complete-validation losses and qualification are reported separately.','',
        'BF16 B1/T2048 uncached full causal forward with all50304 logits and resident inputs. '
        'Host timing includes recurring gates/detection/packing; equal input staging and setup/capture '
        'are excluded. Qualification covers all500 documents/338 blocks/691886 predictions, with '
        '1444 tail tokens excluded. Each comparison retains1344 paired observations.','',
        '| Lambda timing group | Checkpoint | FP16 loss | Qualified mode | Host ms | K050 passes all processes | Base time / model time |',
        '|---:|---|---:|---|---:|---|---:|']
    labels = dict(ph='T2/Ph L1N',p2='T2/P2 L1N',ph_ol1='T2/Ph OL1',p2_ol1='T2/P2 OL1',base='Base')
    for job in jobs:
        for key in labels:
            mode = job['best_qualified_modes'][key]
            pair = job['qualified_paired_comparisons'][key]
            lines.append(f"| {job['pressure_weight']:g} | {labels[key]} | "
                f"{job['canonical_fp16_losses'][key]:.6f} | {mode} | {job['median_host_ms'][mode]:.6f} | "
                f"{job['qualified_modes'][key+'_candidate']} | {pair['base_best_over_checkpoint_best']:.6f} |")
    lines += ['', 'Base/control repetitions identify timing groups, not retrained models. '
        'A ratio above1 means lower latency than the same-session fastest qualified Base; '
        'quality must also be considered. No-skip is a diagnostic and excluded from practical mode selection. '
        'Failed candidate timings remain in raw evidence and establish no speedup.','',
        'Per-process numerical failures, BF16 losses, timings and peak memory, plus full per-layer '
        'activation/RMS/MMA/SIMT and native weight counters, are linked from [latency-evidence.json](../inference/results/latency-evidence.json). '
        'MMA bypass is arithmetic accounting, not a runtime gain. A different physical RTX5090 '
        'host/driver/compiler prevents attributing a cross-device difference to hardware alone.','',
        'Source: [21_report.py](../inference/21_report.py). No manuscript edit or promoted finding.']
    target = RUN.parent/'results/REPORT.md'
    target.parent.mkdir(exist_ok=True)
    target.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Six full processes verified; qualified and failed modes remain separate',flush=True)


if __name__ == '__main__':
    main()
