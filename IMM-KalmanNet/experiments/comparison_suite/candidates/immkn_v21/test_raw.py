"""Tests against dense full-trajectory normal equations and causal truncation."""
import unittest
import numpy as np
import torch
from .raw import solve
from .raw_filters import robust,imm
from .model import Filter,dataset
from .run import pack

class TestRaw(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(19)
        self.y=rng.normal(size=(16,2))
        self.y[3:8]=np.nan
        self.y[10]+=40
        self.q=np.array([[.2,.01],[.01,.1]])*rng.uniform(.5,2,(15,1,1))
        self.r=np.array([[.5,.1],[.1,.4]])
        self.shift=rng.normal(size=(15,2))

    def test_global_optimum(self):
        y,q,r,d=self.y,self.q,self.r,self.shift
        online,offline,w=robust(y,d,q,r)
        self.assertLess(w[10],.2)
        self.assertTrue(np.allclose(offline[-1],online[-1]))
        for weights,path in [(w,offline),(np.ones(len(y)),solve(y,d,q,r)[1])]:
            eye=np.eye(y.size).reshape(len(y),2,-1)
            a=np.zeros((y.size,y.size));b=np.zeros(y.size)
            for k,e in enumerate(eye):
                if np.isfinite(y[k]).all():
                    info=weights[k]*np.linalg.inv(r)
                    a+=e.T@info@e;b+=e.T@info@y[k]
                if k:
                    F=e-eye[k-1];G=F.T@np.linalg.inv(q[k-1])
                    a+=G@F;b+=G@d[k-1]
            np.testing.assert_allclose(np.linalg.solve(a,b),path.flatten(),atol=1e-9)
    def test_lag(self):
        from .lag import lagged
        x,sm,w,P=robust(self.y,self.shift,self.q,self.r,return_cov=True)
        results=dict(lagged(x,P,self.q,self.shift,[3,len(x)]))
        np.testing.assert_allclose(results[len(x)],sm)
        for k in range(len(x)):
            n=min(k+4,len(x))
            ref=robust(self.y[:n],self.shift[:n-1],self.q[:n-1],self.r)[1]
            np.testing.assert_allclose(results[3][k],ref[k])
    def test_prefix(self):
        x,sm,w=robust(self.y,self.shift,self.q,self.r)
        a,b,c=robust(self.y[:9],self.shift[:8],self.q[:8],self.r)
        np.testing.assert_allclose(a,x[:9])
        np.testing.assert_allclose(c,w[:9])
        self.assertGreater(abs(sm[:9]-b).max(),.01)
    def test_identical_imm(self):
        q=np.tile(self.q[0],(3,1,1))
        shift=np.repeat(self.shift[:,None],3,axis=1)
        x,u=imm(self.y,shift,q,self.r,np.ones((3,3))/3)
        a,_,_=robust(self.y,self.shift,np.tile(q[0],(15,1,1)),self.r)
        np.testing.assert_allclose(x,a)
        np.testing.assert_allclose(u,1/3)
    def test_kl(self):
        torch.set_num_threads(1)
        s,rows,_=dataset('cvct')
        net=Filter(s,'full')
        y,_,b=pack([rows[0][0]])
        _,_,kl=net(y[:,:20],b[:,:20],with_kl=True)
        self.assertLess(kl.detach().abs().item(),1e-12)
        with torch.no_grad():net.head.bias[3]=.5
        _,_,kl=net(y[:,:20],b[:,:20],with_kl=True)
        self.assertGreater(kl.detach().item(),0.)
        kl.backward()
        self.assertGreater(float(net.head.bias.grad[3]),0.)

if __name__=='__main__':unittest.main()
