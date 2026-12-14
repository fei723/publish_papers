"""Supplemental NCLT diagnostics excluding zero-step fallback, never for selection."""
import json,sys
from pathlib import Path
import torch
from . import pilot as p

if __name__=='__main__':
    torch.set_num_threads(1)
    p.robot=True
    p.R=p.setup(Path(sys.argv[1]))
    folder=Path(sys.argv[2])/'nclt'
    valid=json.loads((folder/'validation.json').read_text())['scores']
    with p.mp.get_context('fork').Pool(9) as pool:
        jobs={}
        for seed,rows in valid.items():
            step=min((k for k in rows if int(k)>0),key=lambda k:rows[k]['mean']['rmse'])
            state=torch.load(folder/f'{seed}_{step}.pt',weights_only=True,map_location='cpu')
            data={k:v.numpy() for k,v in state.items()}
            jobs[seed]=step,[(d,pool.apply_async(p.evaluate,((seed,d,data),))) for d in p.tr.splits['test']]
        results={s:dict(step=step,**p.collect(j)) for s,(step,j) in jobs.items()}
    (folder/'after_fit.json').write_text(json.dumps(results,indent=2))
    print({s:v['mean'] for s,v in results.items()})
