"""Extract failed block identities from the retained, fully audited qualification captures."""
from pathlib import Path
import sys
RUN=Path(__file__).resolve().parent
sys.path.insert(0,str(RUN/'inference'))
from io_utils import read, write, record
from evidence import audit_quality, expected_attempts

def main():
    config=read(RUN/'inference/config.json');rows=[];sources=[];expected_failures=0
    for name in expected_attempts(config):
        path=RUN/'inference/artifacts/attempts'/name
        value=read(path/'result.json');_,failures=audit_quality(value)
        expected_failures+=sum(m['failed_blocks'] for c in failures.values() for m in c.values())
        job=read(RUN/'inference'/value['input_manifest']['path'])
        checkpoints={c['benchmark_key']:c for c in job['checkpoints']}
        for key,quality in value['quality'].items():
            for mode,blocks in quality['gates'].items():
                for block in blocks:
                    if block['pass']:continue
                    rows.append(dict(attempt=name,lambda_value=job['pressure_weight'],checkpoint=key,
                        source_condition=checkpoints[key]['source_condition'],mode=mode,**block,
                        loss_abs_difference=abs(value['loss'][key][mode]-value['loss'][key]['native'])))
        sources.extend(record(path/n,root=RUN) for n in ('result.json','quality.json'))
    if len(rows)!=expected_failures:raise ValueError('Failure coverage differs from audited totals')
    write(RUN/'results/qualification-details.json',dict(failed_block_process_checks=len(rows),
        unique_cases=[list(x) for x in sorted({(r['lambda_value'],r['checkpoint'],r['mode'],r['input_index']) for r in rows})],
        bounds=config['numerical_bounds'],failures=rows,sources=sources,
        source_script=record(Path(__file__),root=RUN),
        caveat='The failed numerical criterion is observed; the underlying sparse-path cause is not isolated. No tolerances or kernels were changed.'))
    print(dict(failed_checks=len(rows),input_indices=sorted({r['input_index'] for r in rows})),flush=True)

if __name__=='__main__':main()
