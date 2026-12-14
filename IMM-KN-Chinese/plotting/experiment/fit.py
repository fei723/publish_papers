import sys,multiprocessing as mp
from pathlib import Path
import numpy as np, torch
from candidates.immkn_v3 import long_train as lt,pilot as p
from candidates.immkn_v3.model import tensor,plane,V3
from common import load,BASE,observation
torch.set_num_threads(1)
def prepare(bank):
    p.robot=False
    if bank=='cvct':
        p.s,(p.train,p.val,p.test),_=p.dataset(bank)
    else:
        assert bank=='mujoco'
        p.s,tr,va,te,_=load(bank,BASE)
        p.train,p.val,p.test=[[(r['id'],observation(r,p.s,start+stride*i),r['x'][:,[0,2]],None) for i,r in enumerate(split)] for split,start,stride in [(tr,21000,1),(va,31000,1),(te,81000,100)]]
@torch.no_grad()
def evaluate(job):
    tag,part,state=job
    net=p.build().eval()
    net.load_state_dict({k:torch.from_numpy(v) for k,v in state.items()})
    rows,L=(p.val,600) if part=='validation' else (p.test,2500)
    y,t=[tensor(np.stack([r[i][:L] for r in rows])) for i in (1,2)]
    e=(plane(net(y)[0])[...,:2]-t[:,2:]).square().sum(2).numpy()
    assert np.isfinite(e).all()
    return dict(rmse=float(np.sqrt(e.mean(1)).mean()))
if __name__=='__main__':
    _,dest,bank,seed=sys.argv
    prepare(bank)
    p.dest=Path(dest)/bank/seed
    p.dest.mkdir(parents=True)
    lt.LENGTH=lt.CV_STEPS=256
    lt.TRUNC_NCLT=lt.TRUNC_CV=32
    p.evaluate=evaluate
    with mp.get_context('fork').Pool(2) as workers:lt.train(workers,(int(seed),))
