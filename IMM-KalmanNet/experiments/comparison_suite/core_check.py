"""Reproducible setup checks only: one update, short validation, no test ranking."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import torch
from suite_paths import ROOT
from tasks.core_matrix.data import CONFIG
from tasks.core_matrix.runner import dump


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args();a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=False)
    environment={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    entry=[sys.executable,str(ROOT/'core_matrix.py')]
    for action in ('audit','plan'):
        subprocess.run(entry+[action,'--output',str(a.output/f'{action}.json')],cwd=ROOT,check=True,env=environment)
    jobs=[]
    for dataset in CONFIG['datasets']:
        for method in CONFIG['methods']:
            jobs.append(dict(dataset=dataset,method=method))
    jobs += [dict(dataset='nclt',method=m) for m in ('EKF','DR')]
    for method in ('knet','split','ensknets','immkn'):
        jobs += [dict(dataset='nclt',method=method,outage=20),dict(dataset='nclt',method=method,sensor='rtk')]
    results=[]
    for job in jobs:
        dataset,method=job['dataset'],job['method']
        condition=f'_outage{job["outage"]}' if 'outage' in job else '_rtk' if 'sensor' in job else ''
        tag=f'{dataset}_{method}{condition}'
        out=a.output/tag
        trained=method in ('knet','split','ensknets','immkn') and not condition
        cmd=entry+['train' if trained else 'evaluate','--dataset',dataset,'--method',method,'--smoke','--steps','1','--batch','2','--device',a.device if trained else 'cpu','--output',str(out)]
        if condition:
            cmd+=['--checkpoint-dir',str(a.output/f'{dataset}_{method}')]
        if 'outage' in job:
            cmd+=['--outage',str(job['outage'])]
        if 'sensor' in job:
            cmd+=['--sensor',job['sensor']]
        start=time.time()
        with (a.output/(tag+'.log')).open('w') as log:
            r=subprocess.run(cmd,cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT)
        record=dict(**job,exit_code=r.returncode,seconds=time.time()-start)
        report=out/('validation.json' if trained else 'evaluation.json')
        record['failed_trajectories']=json.loads(report.read_text())['failed'] if report.exists() else None
        record['passed']=r.returncode==0 and record['failed_trajectories']==0
        results.append(record)
        dump(a.output/'status.json',dict(scope='setup only; short sequences and one training update; no test performance',jobs=results,complete=len(results)==len(jobs)))
        print(record,flush=True)
    if not all(r['passed'] for r in results):
        raise SystemExit(1)
    (a.output/'COMPLETE').write_text('All setup checks passed. Not trained benchmark scores.\n')


if __name__=='__main__':
    main()
