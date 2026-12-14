import torch
import numpy as np
from .input_p1 import VAR,masked,p,lt
from .model import V3
import sys
from pathlib import Path

@torch.no_grad()
def check(root,data):
    torch.set_num_threads(1)
    for robot in [False,True]:
        p.robot=robot
        bank='nclt' if robot else 'cvct'
        if robot:
            p.R=p.setup(data)
            lt.LENGTH=256
            lt.days=lt.training_days()
        else:
            lt.CV_STEPS=256
            p.s,(p.train,p.val,_),_=p.dataset(bank)
        samples=lt.batch([np.random.default_rng(1017) for _ in range(10 if robot else 1)])
        if robot:
            for arr in samples:
                for block in arr.chunk(10):torch.testing.assert_close(block,arr.chunk(10)[0],equal_nan=True)
        original=None
        for i,tag in enumerate(VAR):
            net=masked(p.build(legacy_f3=True),tag)
            state=torch.load(root/bank/tag/'0.pt',weights_only=True,map_location='cpu')
            net.load_state_dict(state)
            if original is None:original=state
            for name,param in state.items():torch.testing.assert_close(param,original[name],rtol=0,atol=0)
            n=net.n
            x=torch.ones(1,8+7*n,dtype=torch.double)
            x[:,-n-2:-2]=np.arcsinh(1/n)
            seen=[]
            net.gru.register_forward_pre_hook(lambda m,a:seen.append(a[0]))
            net.gru(x,x.new_zeros(1,24))
            expected=[8+7*n,6+7*n,8+5*n,8+3*n,4+7*n,8+6*n,7+7*n,12+3*n,2*n+1,2*n+3]
            assert seen[0].count_nonzero()==expected[i],tag
            assert seen[0][0,-2]==1
        print(bank,'weights and channel counts OK')
if __name__=='__main__':check(*map(Path,sys.argv[1:]))
