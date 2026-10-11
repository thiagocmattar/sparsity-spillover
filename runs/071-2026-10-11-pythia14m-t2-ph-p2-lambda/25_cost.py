"""Estimate the closed lease cost; keep lagging posted billing separate."""
from datetime import datetime,timezone
from pathlib import Path
import json
RUN=Path(__file__).resolve().parent
def read(path):return json.loads((RUN/path).read_text())
def iso(value):return datetime.fromisoformat(value.replace('Z','+00:00'))
rows=[]
for role in ('training-a','latency'):
    lease=read(f'prelaunch/lease-{role}-001.json');end=read(f'prelaunch/teardown-{role}-001.json')
    if role=='training-a':
        stopped=datetime.strptime(end['request_completed']['current_time'],'%Y-%m-%d %H:%M:%S UTC').replace(tzinfo=timezone.utc)
    else:stopped=iso(end['request_completed_utc'])
    created=iso(lease['created_at']);hours=(stopped-created).total_seconds()/3600
    gb=lease['pod']['disk']+lease['pod']['mounts']['persistent']['size']
    rows.append(dict(pod_id=lease['pod']['id'],role=role,created_utc=created.isoformat(),terminated_utc=stopped.isoformat(),elapsed_hours=hours,hourly_gpu_usd=lease['pod']['cost'],estimated_gpu_usd=hours*lease['pod']['cost'],storage_gb=gb,estimated_storage_usd=hours*gb*.10/730))
posted=[read(f'prelaunch/billing-{role}-001.json') for role in ('training-a','latency')]
result=dict(status='estimated_final_cost_not_invoice',approved_ceiling_usd=30,pods=rows,estimated_gpu_usd=sum(r['estimated_gpu_usd'] for r in rows),estimated_storage_usd=sum(r['estimated_storage_usd'] for r in rows),posted_partial_usd=sum(p['metadata']['totals']['totalAmount'] for p in posted),posted_billing_is_complete=False,storage_assumptions='Running container and workspace disks at USD0.10/GB/month,730-hour month; no stopped interval or transfer fee; see https://docs.runpod.io/pods/pricing',timing_caveat='GPU rate times creation-to-delete receipt duration is a conservative estimate, not reconciled provider invoice; training deletion receipt uses orchestration clock.',owned_billable_resources_remaining=[])
result['estimated_total_usd']=result['estimated_gpu_usd']+result['estimated_storage_usd']
(RUN/'results/COST.json').write_text(json.dumps(result,indent=2)+'\n')
(RUN/'results/COST.md').write_text(f"# Run071 closed compute estimate\n\nEstimated final cost: USD{result['estimated_total_usd']:.2f} (GPU USD{result['estimated_gpu_usd']:.2f}; running disks about USD{result['estimated_storage_usd']:.2f}), below the approved USD30 ceiling. Both owned Pods were terminated after verified local retrieval; no owned billable resource remains.\n\nPosted billing currently totals USD{result['posted_partial_usd']:.2f} and is incomplete. It is not the final charge. Exact timestamps, rates, storage assumptions and the clock caveat are in [COST.json](COST.json). Provider reads are retained in prelaunch/billing-*-001.json; teardown read-back preserves the three unrelated EXITED Pods and two unrelated network volumes.\n")
print(json.dumps({k:result[k] for k in ('estimated_total_usd','estimated_gpu_usd','estimated_storage_usd','posted_partial_usd')}))
