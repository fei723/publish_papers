"""Ensure all 256 predictions are aligned when carrying state eight times."""
import numpy as np
import torch
from .model import V3,plane,tensor
from .pilot import dataset

@torch.no_grad()
def check():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    s,(train,_,_),_=dataset('cvct')
    for robot in [False,True]:
        if robot:
            net=V3(R=np.eye(2)*20.)
            y=torch.randn(2,257,2,dtype=torch.double)
            y[:,23:79]=float('nan')
            m=torch.randn(2,1281,3,dtype=torch.double)*.2
        else:
            net=V3(s)
            y=tensor(np.stack([r[1][:258] for r in train[:2]]))
            m=None
        for layer in [net.head,net.rhead]:
            torch.nn.init.normal_(layer.weight,std=.025)
        x,u,_,_=net(y,m)
        assert len(x[0])==256
        carry=None
        for i in range(0,256,32):
            if robot:
                a,b,_,carry=net(y[:,i:i+33],m[:,5*i:5*i+161],carry)
            else:
                a,b,_,carry=net(y[:,i+int(i>0):i+34],carry=carry)
            torch.testing.assert_close(x[:,i:i+32],a)
            torch.testing.assert_close(u[:,i:i+32],b)
        print('NCLT' if robot else 'CV/CT','8 x 32 matches 256')
if __name__=='__main__':check()
