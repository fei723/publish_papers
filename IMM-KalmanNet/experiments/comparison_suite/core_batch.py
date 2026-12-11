"""Explicit serial queue for the four-task matrix. Never train and test together."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from suite_paths import ROOT
from tasks.core_matrix.data import CONFIG
from tasks.core_matrix.runner import dump,source_hashes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['train','validate','test'],default='train')
    p.add_argument('--datasets',nargs='+',choices=CONFIG['datasets'],default=CONFIG['datasets'])
    p.add_argument('--methods',nargs='+',choices=CONFIG['methods']+['DR','EKF'],default=['knet','split','ensknets','immkn'])
    p.add_argument('--seeds',nargs='+',type=int,default=CONFIG['seeds'])
    p.add_argument('--steps',type=int,default=CONFIG['training']['updates'])
    p.add_argument('--batch',type=int,default=CONFIG['training']['batch'])
    p.add_argument('--device',default='cuda')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--sensor',choices=['gps','rtk'],default='gps')
    p.add_argument('--outage',type=int,choices=CONFIG['nclt']['outage_seconds'],default=0)
    p.add_argument('--split',choices=['test','external_test'],default='test')
    a=p.parse_args()
    if a.stage=='train' and (a.outage or a.sensor=='rtk'):
        p.error('Main training uses GPS and natural missingness. Outage/RTK are explicit evaluation conditions.')
    a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for d in a.datasets:
        for m in a.methods:
            if m in ('DR','EKF') and d!='nclt':
                continue
            classical=m.startswith('IMM_') or m in ('DR','EKF')
            if classical and a.stage=='train':
                continue
            if a.split=='external_test' and a.stage=='test' and d!='magni':
                continue
            for seed in ([17] if classical else a.seeds):
                jobs.append((d,m,seed,classical))
    ledger=[]
    for d,m,seed,classical in jobs:
        folder=a.output/d/m/f'seed{seed}'
        split='validation' if a.stage=='validate' else a.split
        condition=f'{a.sensor if d=="nclt" else "nominal"}_outage{a.outage if d=="nclt" else 0}'
        target=folder/'train' if a.stage=='train' else folder/f'{split}_{condition}'
        command=[sys.executable,str(ROOT/'core_matrix.py'),'train' if a.stage=='train' else 'evaluate','--dataset',d,'--method',m,'--seed',str(seed),'--device',a.device,'--output',str(target),'--steps',str(a.steps),'--batch',str(a.batch)]
        if a.smoke:
            command.append('--smoke')
        if a.stage!='train':
            command+=['--split',split]
            if not classical:
                command+=['--checkpoint-dir',str(folder/'train')]
            if d=='nclt':
                command+=['--sensor',a.sensor,'--outage',str(a.outage)]
        status=dict(dataset=d,method=m,seed=seed,stage=a.stage,output=str(target))
        if (target/'COMPLETE').exists():
            old=json.loads((target/'protocol.json').read_text())
            compatible=old.get('smoke')==a.smoke and old.get('source_hashes')==source_hashes()
            if a.stage=='train':
                compatible &= old.get('updates_per_stage')==a.steps and old.get('batch')==a.batch
            status['status']='reused complete' if compatible else 'refused incompatible prior run'
        elif target.exists():
            status['status']='refused incomplete prior run; inspect or use a new output root'
        else:
            target.parent.mkdir(parents=True,exist_ok=True)
            with (target.parent/(target.name+'.log')).open('w') as log:
                result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
            status['status']='complete' if result.returncode==0 and (target/'COMPLETE').exists() else 'failed; artifacts retained'
        ledger.append(status)
        dump(a.output/f'queue_{a.stage}_{a.sensor}_outage{a.outage}.json',dict(stage=a.stage,test_automatically_after_training=False,jobs=ledger))
        print(status,flush=True)
    raise SystemExit(0 if all(r['status'] in ('complete','reused complete') for r in ledger) else 1)


if __name__=='__main__':
    main()
