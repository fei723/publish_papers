"""Independent filter oracle and causal sensor-contract regression tests."""
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from .model import rollout
from .covariance import spectral_floor
from candidates.immkn_distill_ft_v1.model import spd


def spec():
    a=np.zeros((3,6,6));a[:,0,0]=a[:,1,1]=1
    return SimpleNamespace(a=a,h=np.eye(6)[:2],q=np.eye(6)*.02,r=np.eye(2)*.3,
                           transition=np.full((3,3),.025)+np.eye(3)*.925)


def oracle(y,u,s):
    """Numpy IMM independent of torch implementation; includes missing GPS."""
    def bias(k):
        v=u[k,:2].mean()*np.array([.9,1.,1.1]);vx=v*np.cos(u[k,2]);vy=v*np.sin(u[k,2])
        return np.c_[vx,vy,vx,vy,np.full(3,u[k,2]),np.full(3,u[k,3])]
    x0=np.r_[y[0],bias(0)[1,2:]]
    x1=np.r_[y[1] if np.isfinite(y[1]).all() else (s.a[1]@x0+bias(1)[1])[:2],bias(1)[1,2:]]
    states=[x0,x1];b=np.tile(x1,(3,1));p=np.tile(np.eye(6),(3,1,1));w=np.ones(3)/3
    for k in range(2,len(y)):
        joint=w[:,None]*s.transition;prior=joint.sum(0);mix=joint/prior;mixed=mix.T@b
        updated=[];cov=[];likes=[]
        for j in range(3):
            delta=b-mixed[j];p0=np.einsum('i,iab->ab',mix[:,j],p+delta[:,:,None]*delta[:,None,:]);pp=s.a[j]@p0@s.a[j].T+s.q
            pred=s.a[j]@mixed[j]+bias(k)[j]
            if np.isfinite(y[k]).all():
                residual=y[k]-s.h@pred;ss=s.h@pp@s.h.T+s.r;gain=np.linalg.solve(ss,s.h@pp).T
                updated.append(pred+gain@residual);ik=np.eye(6)-gain@s.h;cov.append(ik@pp@ik.T+gain@s.r@gain.T)
                likes.append(-.5*(residual@np.linalg.solve(ss,residual)+np.linalg.slogdet(ss)[1]))
            else:updated.append(pred);cov.append(pp);likes.append(0.)
        logits=np.log(prior)+np.array(likes);w=np.exp(logits-logits.max());w/=w.sum();b=np.array(updated);p=np.array(cov);states.append(w@b)
    return np.array(states)


class Contract(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);self.s=spec();self.u=np.tile([.6,.7,.4,.03],(32,1));self.y=np.c_[np.arange(32)*.6,np.arange(32)*.2]

    def test_independent_numpy_imm_and_missing_gps(self):
        self.y[1]=np.nan;self.y[8:15]=np.nan
        out=rollout(self.y,self.s,controls=self.u)
        np.testing.assert_allclose(out['x'][0].numpy(),oracle(self.y,self.u,self.s),atol=1e-8,rtol=1e-8)

    def test_causal_current_interval_controls(self):
        a=rollout(self.y,self.s,controls=self.u)['x'];u=self.u.copy();u[20:,:2]=2.
        b=rollout(self.y,self.s,controls=u)['x']
        self.assertTrue(torch.equal(a[:,:20],b[:,:20]));self.assertFalse(torch.equal(a[:,20:],b[:,20:]))

    def test_missing_values_are_not_zero_position_updates(self):
        y=self.y.copy();y[12:]=np.nan
        out=rollout(y,self.s,controls=self.u);z=out['x'][0].numpy()
        self.assertTrue(np.all(np.diff(z[12:,0])>0))
        self.assertTrue(np.all(np.linalg.eigvalsh(out['fused_cov'][0].numpy())>0))

    def test_future_measurements_and_repeat_reset(self):
        a=rollout(self.y,self.s,controls=self.u)['x'];y=self.y.copy();y[20:]+=100.
        b=rollout(y,self.s,controls=self.u)['x'];c=rollout(self.y,self.s,controls=self.u)['x']
        self.assertTrue(torch.equal(a[:,:20],b[:,:20]));self.assertTrue(torch.equal(a,c))

    def test_covariance_floor_backward_with_repeated_eigenvalues(self):
        covariance = torch.diag(torch.tensor(
            [3., 3., 2., -2., -2., -4.], dtype=torch.float64,
        )).requires_grad_()
        torch.testing.assert_close(spectral_floor(covariance), spd(covariance), rtol=0, atol=0)
        self.assertTrue(torch.autograd.gradcheck(spectral_floor, (covariance,)))

    def test_requires_sensor_initialization(self):
        self.y[0]=np.nan
        with self.assertRaises(ValueError):rollout(self.y,self.s,controls=self.u)

if __name__=='__main__':unittest.main()
