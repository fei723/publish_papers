"""Validation-only removal of residual heads from frozen short-window models."""
import json,sys
from pathlib import Path
import torch
import numpy as np
from .model import V3,tensor,plane
from candidates.immkn_v21.model import dataset

@torch.no_grad()
def check(folder):
    torch.set_num_threads(1)
    s,(_,val,_),_=dataset('cvct')
    y,t=[tensor(np.stack([r[k][:600] for r in val])) for k in [1,2]]
    results={}
    for seed in [17,29,41]:
        values={}
        for active in ['all','no_Q','no_R','no_Pi','zero']:
            net=V3.from_weights(folder/f'{seed}_100.pt',s)
            if active in ('zero','no_R'):
                net.rhead.weight.zero_();net.rhead.bias.zero_()
            if active in ('zero','no_Q','no_Pi'):
                part={'zero':slice(None),'no_Q':slice(0,1),'no_Pi':slice(1,None)}[active]
                net.head.weight[part].zero_();net.head.bias[part].zero_()
            x=plane(net(y)[0])[...,:2]
            values[active]=float((x-t[:,2:]).square().sum(-1).mean(1).sqrt().mean())
        results[seed]=values
    print(results)
    (folder/'diagnostics.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':check(Path(sys.argv[1]))
