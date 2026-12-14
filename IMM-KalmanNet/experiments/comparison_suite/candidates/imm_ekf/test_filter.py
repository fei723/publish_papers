import unittest
import numpy as np
from .filter import BANK,MODES,propagate,mix,run,wrap

class TestEKF(unittest.TestCase):
    def test_jacobian(self):
        x=np.tile([.2,.8,1.3,-2.,.7,.01,.23],(5,1))
        p=np.array(list(BANK.values()))
        _,F=propagate(x,p)
        for i in range(7):
            dx=np.eye(7)[i]*1e-6
            fd=(propagate(x+dx,p)[0]-propagate(x-dx,p)[0])/2e-6
            np.testing.assert_allclose(fd,F[:,:,i],atol=1e-8)
    def test_wrap_moment(self):
        x=np.zeros((2,7));x[:,3]=[np.pi-.1,-np.pi+.1]
        z,P=mix(x,np.tile(np.eye(7),(2,1,1)),np.ones((2,1))/2)
        self.assertAlmostEqual(abs(z[0,3]),np.pi)
        self.assertAlmostEqual(P[0,3,3],1.01)
    def test_prefix_and_outage(self):
        w=.4
        t=np.arange(501)*.2
        sensors=np.c_[np.ones_like(t),np.full_like(t,w),wrap(w*t)]
        gps=np.full((101,2),np.nan);gps[0]=0
        for modes in (MODES,['ctra'],['cv'],['ct']):
            x,p=run(sensors,gps,np.eye(2),modes,debug=True)
            np.testing.assert_allclose(p.sum(1),1.)
            self.assertTrue(np.all(p>=0))
            xx,pp=run(sensors[:151],gps[:31],np.eye(2),modes)
            np.testing.assert_allclose(xx,x[:151])
            np.testing.assert_allclose(pp,p[:151])
            self.assertTrue(np.all(abs(x[:,3])<=np.pi))
            if modes==MODES:self.assertGreater(p[-1,3],.5)
    def test_straight(self):
        gps=np.full((51,2),np.nan);gps[0]=0
        x,_=run(np.tile([1.,0.,0.],(251,1)),gps,np.eye(2),['cv'])
        np.testing.assert_allclose(x[-1,:2],[50,0],atol=1e-8)

if __name__=='__main__':unittest.main()
