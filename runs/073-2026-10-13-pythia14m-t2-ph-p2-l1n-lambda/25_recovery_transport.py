"""Scoped SSH/verified retrieval for the user-triggered Run073 migration."""
import argparse
import ast
import importlib.util
import inspect
import json
from pathlib import Path
import subprocess
import paramiko
from run_config import RUN_DIR as RUN,REPO_ROOT as ROOT


def connect(role='training-a'):
    if role!='training-a':raise ValueError('Only the migrated training Pod is in scope')
    lease=json.loads((RUN/'prelaunch/lease-training-migration-002.json').read_text())
    pod=lease['pod']
    info=json.loads(subprocess.check_output([str(ROOT/'tmp/runpodctl-v2.15.0.exe'),
        'ssh','info',pod['id'],'--verbose'],text=True,timeout=30))
    if (info['id'],info['name'])!=(pod['id'],pod['name']):raise ValueError('Migration target changed')
    client=paramiko.SSHClient();client.load_host_keys(str(RUN/'prelaunch/known_hosts'))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    client.connect(info['ip'],port=info['port'],username='root',key_filename=info['ssh_key']['path'],
        timeout=20,auth_timeout=20,banner_timeout=20,allow_agent=False,look_for_keys=False)
    client.get_transport().set_keepalive(20)
    return client,lease


def retrieve(worker,tag):
    spec=importlib.util.spec_from_file_location('run073_migration_transfer',RUN/'15_transfer.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    source=inspect.getsource(module.retrieve)
    before='client,_=remote.connect(role)'
    if source.count(before)!=1:raise ValueError('Frozen retrieval transport shape changed')
    source=source.replace(before,'client,_=migration_connect(role)')
    scope={**module.__dict__,'migration_connect':connect}
    exec(compile(ast.parse(source),str(RUN/'25_recovery_transport.py'),'exec'),scope)
    scope['retrieve'](worker,tag,'training-a')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('command','install','retrieve'))
    parser.add_argument('--file',type=Path);parser.add_argument('--worker');parser.add_argument('--tag',default='002')
    args=parser.parse_args()
    if args.action=='retrieve':
        if args.worker not in ('t2-ph-kappa-0-lambda-5','t2-p2-kappa-0-lambda-5','control-training-migration','interrupted-training'):
            raise ValueError('Unexpected recovery artifact group')
        if not args.tag.isalnum():raise ValueError('Invalid immutable transfer tag')
        retrieve(args.worker,args.tag);return
    client,_=connect()
    try:
        if args.action=='install':
            with client.open_sftp() as sftp:
                sftp.put(str(RUN/'24_recover_training.py'),
                    '/workspace/sparsity-spillover/runs/'+RUN.name+'/24_recover_training.py')
            return
        if not args.file or not args.file.resolve().is_relative_to(RUN/'prelaunch'):
            raise ValueError('Scoped run-local command file required')
        stdin,out,err=client.exec_command('bash -s',timeout=55)
        stdin.write(args.file.read_text().replace('\r\n','\n'));stdin.channel.shutdown_write()
        stdout=out.read().decode();stderr=err.read().decode();code=out.channel.recv_exit_status()
        print(stdout,flush=True)
        if code:raise RuntimeError(f'Recovery command exit{code}: '+stderr)
    finally:client.close()


if __name__=='__main__':main()
