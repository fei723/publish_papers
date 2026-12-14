"""Evaluate deterministic traditional controls once, no fictitious training seeds."""
import argparse,copy
import numpy as np
import torch
from .data import load,clip
from .matrix_train import assess
from .run import dump


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=__import__('pathlib').Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    spec,splits,source=load();bad=copy.copy(spec);bad.q=spec.q*.1;bad.r=spec.r*10;bad.transition=np.full((3,3),1/3)
    dump(a.output/'protocol.json',dict(source=source,calibration='Q/R training second moments; Pi fixed .95 diagonal; no test tuning',mismatch='Q x .1; R x 10; Pi uniform; identical for all neural seeds',seeds='deterministic, evaluated once'))
    for condition,sensor,outage in [('gps','gps',0),('gps_outage10','gps',10),('gps_outage20','gps',20),('gps_outage30','gps',30),('rtk_sensitivity','rtk',0)]:
        records=splits['test'] if sensor=='gps' else load('rtk')[1]['test'];records=[clip(r,outage=outage) for r in records]
        for method in ('calibrated','adaptive','mismatch'):
            dump(a.output/'status.json',dict(phase='evaluating',method=method,condition=condition))
            report,examples=assess(method,None,records,bad if method=='mismatch' else spec)
            out=a.output/method/condition;dump(out/'evaluation.json',report)
            for i,ex in enumerate(examples):
                if ex is not None:np.savez_compressed(out/f'example_{i}.npz',**ex)
            print(method,condition,report['mean_date_rmse_m'],'failures',report['failed'],flush=True)
    dump(a.output/'status.json',dict(phase='complete'));(a.output/'COMPLETE').write_text('Three deterministic classical baselines evaluated.\n')

if __name__=='__main__':main()
