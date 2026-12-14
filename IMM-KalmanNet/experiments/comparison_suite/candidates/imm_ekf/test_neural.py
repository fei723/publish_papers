import unittest
import numpy as np
import torch
from .neural import Policy,constants,forward,history,tensor,infer
from .filter import run

class Contract(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17);torch.set_num_threads(1)
        self.cfg=dict(q=.035,yaw=.35,gyro=.12)
        self.R=np.array([[50.,7.],[7.,45.]])
        self.base=constants(self.R,self.cfg)
        self.m=np.tile([1.,.33,3.1],(81,1))
        self.m[:,2]+=np.arange(81)*.066
        self.g=np.zeros((17,2));self.g[2:9]=np.nan;self.g[12]=[100.,1200.]
    def test_parity(self):
        net=Policy('full')
        m,g=self.m,self.g
        a,b=run(m,g,self.R,qpos=.035,yaw_std=.35,gyro_std=.12)
        for learned in (False,True):
            if learned:torch.nn.init.normal_(net.head.weight,std=.1)
            x,p,f,pi=infer(m,g,net,self.base,self.cfg)
            if not learned:
                np.testing.assert_allclose(x,a,atol=1e-8)
                np.testing.assert_allclose(p,b,atol=1e-8)
            z,u,kl,_=forward(tensor(m)[None],tensor(g)[None],history(m,g)[None],net,self.base)
            np.testing.assert_allclose(z[0].detach(),x[5::5],atol=1e-7)
            np.testing.assert_allclose(u[0].detach(),p[5::5],atol=1e-7)
            (z.square().mean()+kl).backward()
            self.assertTrue(torch.isfinite(net.head.weight.grad).all())
            for part in (0,1,slice(2,None)):
                self.assertGreater(net.head.weight.grad[part].norm().item(),0)
    def test_prefix(self):
        net=Policy('full');torch.nn.init.normal_(net.head.weight,std=.15)
        x,u,f,pi=infer(self.m,self.g,net,self.base,self.cfg)
        self.m[50:]+=1.;self.g[10:]+=50.
        a,b,c,d=infer(self.m,self.g,net,self.base,self.cfg)
        np.testing.assert_allclose(x[:50],a[:50])
        np.testing.assert_allclose(f[:50],c[:50])
        np.testing.assert_allclose(pi[:50],d[:50])
