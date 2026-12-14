"""Tests for the paired observation covariance interventions."""
import math,unittest
import torch
from .r_study import abnormal,transform,VARIANTS,Intervention,V3
import numpy as np

class RTest(unittest.TestCase):
    def test_bounds(self):
        delta=torch.tensor([[-.95,.60],[0.,-.2]],dtype=torch.double)
        flags=torch.tensor([[True],[False]])
        for name in VARIANTS:
            dr=transform(delta,name,flags)
            D=torch.diag_embed((.5*dr).exp())
            base=torch.tensor([[2.,.6],[.6,1.]],dtype=torch.double)
            cov=D@base@D
            self.assertTrue((torch.linalg.eigvalsh(cov)>0).all())
            limits={'original':1/math.e,'up_only':1.,'off':1.,'floor80':.8,'guard':1/math.e}
            self.assertGreaterEqual(float(dr.exp().min()),limits[name]-1e-12)
        g=transform(delta,'guard',flags)
        self.assertEqual(float(g[0,0]),0.)
        torch.testing.assert_close(g[1],delta[1])

    def test_missing(self):
        v=torch.ones(3,2,2)*3
        hp=torch.zeros(3,2,2,2)
        u=torch.full((3,2),.5)
        R=torch.eye(2)[None].repeat(3,1,1)
        v[1]*=.01
        self.assertEqual(abnormal(v,hp,u,R,torch.tensor([True,True,False])).flatten().tolist(),[True,False,False])

    @torch.no_grad()
    def test_intervention(self):
        torch.manual_seed(29);torch.set_num_threads(1)
        model=Intervention(R=np.eye(2))
        model.scales=[];model.flags=[]
        off=V3(R=np.eye(2))
        model.rhead.bias.fill_(-1.)
        model.head.weight.normal_(std=.01)
        off.load_state_dict(model.state_dict())
        off.rhead.bias.zero_()
        y=torch.randn(1,10,2,dtype=torch.double);y[:,4]=torch.nan
        m=torch.zeros(1,46,3,dtype=torch.double)
        x=model(y.repeat(len(VARIANTS),1,1),m.repeat(len(VARIANTS),1,1))[0]
        torch.testing.assert_close(x[VARIANTS.index('off')],off(y,m)[0][0])
if __name__=='__main__':unittest.main()
