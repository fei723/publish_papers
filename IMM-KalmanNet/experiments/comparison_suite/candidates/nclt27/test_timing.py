import unittest
import numpy as np
import torch
from .timing import observation_features,timing_history,TimingPolicy
from candidates.imm_ekf.neural import constants,tensor,forward,infer

class Timing(unittest.TestCase):
    def setUp(self):
        self.g=np.array([[0.,0.],[1.,1.],[np.nan,1.],[np.nan,np.nan],[np.nan,np.nan],[9.,-3.],[10.,-4.]])
        self.m=np.tile([1.,0.,0.],(31,1))
        self.cfg=dict(q=.035,gyro=.12,yaw=.35)
        self.base=constants(np.eye(2),self.cfg)
    def test_gap(self):
        v=observation_features(self.g,np.arange(7))
        np.testing.assert_array_equal(v[:,0],[1,1,0,0,0,1,1])
        np.testing.assert_allclose(np.expm1(v[:,1]),[0,1,1,2,3,4,1])
        np.testing.assert_allclose(v[5,2:],[2,-1])
        np.testing.assert_array_equal(v[2:5,2:],0)
        f=timing_history(self.m,self.g)
        np.testing.assert_array_equal(f[24,10:],v[5])
        np.testing.assert_array_equal(f[20:24,10:],0)
        with self.assertRaises(ValueError):observation_features(self.g,np.ones(7))
    def test_event_isolation(self):
        net=TimingPolicy('full')
        with torch.no_grad():
            net.event_head.weight.fill_(.1)
            net.head.weight.normal_(std=.02)
        g=self.g.copy();g[5:]=np.nan
        a,b,c,d=infer(self.m,self.g,net,self.base,self.cfg)
        x,u,f,p=infer(self.m,g,net,self.base,self.cfg)
        np.testing.assert_allclose(a[:25],x[:25])
        np.testing.assert_allclose(c[:24],f[:24])
        np.testing.assert_allclose(d[:25],p[:25])
        self.assertEqual(c[24,0],f[24,0])
        self.assertNotEqual(c[24,1],f[24,1])
        m,g,h=tensor(self.m)[None],tensor(self.g)[None],timing_history(self.m,self.g)[None]
        z,*_=forward(m,g,h,net,self.base)
        np.testing.assert_allclose(z.detach()[0],a[5::5],atol=1e-7)
        z.square().mean().backward()
        self.assertGreater(net.event_head.weight.grad.norm().item(),0)
        first,*_,carry,_=forward(m[:,:21],g[:,:5],h[:,:21],net,self.base,stream=True)
        rest,*_=forward(m[:,20:],g[:,4:],h[:,20:],net,self.base,carry,True)
        torch.testing.assert_close(z,torch.cat([first,rest],1))
