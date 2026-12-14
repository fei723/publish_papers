from .model import V3,tensor,plane
from candidates.immkn_v21.model import dataset,Filter
from candidates.nclt27.controls import tr,setup,run,cfg
import numpy as np,torch,sys
from pathlib import Path

def check(root):
    torch.manual_seed(17);torch.set_num_threads(1)
    s,(train,_,_),_=dataset('cvct')
    g=tensor(train[0][1][:64])[None]
    ref=Filter(s,'adaptive')(g,g.new_zeros((1,64,2,4)))[0]
    net=V3(s)
    torch.testing.assert_close(plane(net(g)[0])[...,:2],ref,atol=1e-7,rtol=1e-8)
    R=setup(root)
    (m,g,_,_),_=tr.load(tr.splits['train'][0])
    m,g=m[:201],g[:41].copy()
    g[5:25]=np.nan
    ref,u=run(m,g,R,qpos=cfg['q'],yaw_std=cfg['yaw'],gyro_std=cfg['gyro'],adaptive=True,q_scale=.1,gps_scale=100,initial_R=R)
    net=V3(R=R)
    m,g=tensor(m)[None],tensor(g)[None]
    x,p,_,_=net(g,m)
    np.testing.assert_allclose(x[0].detach(),ref[5::5],atol=1e-7)
    np.testing.assert_allclose(p[0].detach(),u[5::5],atol=1e-7)
    for layer in [net.head,net.rhead]:torch.nn.init.normal_(layer.weight,std=.02)
    x,p,_,_=net(g,m)
    a,_,_,carry=net(g[:,:17],m[:,:81]);b=net(g[:,16:],m[:,80:],carry)[0]
    torch.testing.assert_close(x,torch.cat((a,b),1))
    g2=g.clone();g2[:,25:]+=50.
    torch.testing.assert_close(net(g2,m)[0][:,:24],x[:,:24])
    # A translation must leave the policy features and the local motion unchanged.
    shift=tensor([313.,-777.])
    shifted,probs,_,_=net(g+shift,m)
    torch.testing.assert_close(shifted[...,:2]-shift,x[...,:2])
    torch.testing.assert_close(shifted[...,2:],x[...,2:])
    torch.testing.assert_close(probs,p)
    x.square().mean().backward()
    assert all(torch.isfinite(t.grad).all() for t in net.parameters())
    print('analytical CV/CT and NCLT parity, TBPTT blackout, causality and gradients OK')
if __name__=='__main__':check(Path(sys.argv[1]))
