"""Sample coverage using the exact training random seeds and start-index rules."""
from pathlib import Path
import sys,json
import numpy as np
from . import long_train as lt

def simulate(bank,short,seed,steps,lengths,valid):
    rng=np.random.default_rng(seed+1000)
    robot=bank=='nclt'
    length=(320 if short else 1600) if robot else (620 if short else 2480)
    trunc=16 if robot else 62
    count=[np.zeros(n,dtype=bool) for n in lengths]
    starts=set()
    for i in range(0,steps,length//trunc):
        sample=range(len(lengths)) if robot else rng.choice(len(lengths),12)
        for j in sample:
            k=rng.choice(valid[j]) if robot else rng.integers(lengths[j]-length-1)
            starts.add((j,int(k)))
            first=k+(1 if robot else 2)
            count[j][first:first+min(length,(steps-i)*trunc)]=True
    return len(starts),100*np.concatenate(count).mean(),min(v.mean() for v in count)*100
def main(root,out):
    lt.p.R=lt.p.setup(root)
    results=[]
    for bank in ['cvct','nclt']:
        for short in [False,True]:
            if bank=='nclt':
                lt.LENGTH=320 if short else 1600
                days=lt.training_days()
                lengths=[len(d[1]) for d,_ in days]
                valid=[v for _,v in days]
            else:
                _,(rows,_,_),_=lt.p.dataset(bank)
                lengths=[len(r[1]) for r in rows];valid=None
            for steps in (300,1000):
                a=np.array([simulate(bank,short,s,steps,lengths,valid) for s in lt.SEEDS])
                row=dict(task=bank,short=short,steps=steps,unique_starts=a[:,0].mean(),coverage=a[:,1].mean(),min_record=a[:,2].min())
                print(row);results.append(row)
    (out/'coverage.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
