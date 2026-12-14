"""Post-hoc interventions at fixed validation-selected checkpoints."""
import csv,sys
from pathlib import Path
import torch
import numpy as np
from .raw_train import records
from .model import Filter
from .run import pack
from .raw import rmse

@torch.inference_mode()
def run(root,dest):
    torch.set_num_threads(1)
    s,(_,_,te)=records(root)
    y,t,b=pack([te]);ref=t[0,2:].numpy()
    missing=~np.isfinite(y[0,2:].numpy()).all(1)
    ends=np.diff(np.r_[0,missing,0])
    a,c=max(zip(np.flatnonzero(ends==1),np.flatnonzero(ends==-1)),key=lambda p:p[1]-p[0])
    net=Filter(s,'raw')
    net.load_state_dict(torch.load(dest/'model.pt',weights_only=True))
    with (dest/'diagnostic.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['intervention','rmse','valid','missing','longest','max_prob','low','straight','turn'])
        for change in [None,'reset_missing','no_r','no_q','no_pi']:
            x,u=net(y,b,diagnostic=change)
            if change is None:np.testing.assert_allclose(x[0].numpy(),np.load(dest/'selected.npz')['p'])
            e=x[0].numpy()-ref
            w.writerow([change or 'selected',rmse(e),rmse(e[~missing]),rmse(e[missing]),rmse(e[a:c]),
                        float(u.max(-1).values.mean()),*u[0].mean(0).tolist()])
if __name__=='__main__':
    if len(sys.argv)>2:run(Path(sys.argv[1]),Path(sys.argv[2]))
    else:
        for dest in sorted(Path(sys.argv[1]).glob('raw_*_*')):
            if dest.is_dir() and 'fixedq' not in dest.name:run(Path(sys.argv[1]),dest)
