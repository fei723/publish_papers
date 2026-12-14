"""Check the extended horizon loss, independent GPU parameter groups and stop rule."""
import unittest,torch,numpy as np
from .long_train import p,grouped,objective,stopped

class LongTests(unittest.TestCase):
    def test_stop(self):
        def case(vals):
            return stopped({100*i:{'mean':{'rmse':v}} for i,v in enumerate(vals)})
        self.assertFalse(case([1,1,1]))
        self.assertTrue(case([1,1,1,1]))
        self.assertTrue(case([1,.9999,.9996,.9995]))
        self.assertFalse(case([1,.9995,.998,.998]))
        self.assertTrue(case([1,.998,.998,.998,.998]))

    def test_history(self):
        x=torch.ones((2,16,2),dtype=torch.double,requires_grad=True)
        _,prev=objective(x,[],1)
        self.assertFalse(prev[0].requires_grad)
        a,_=objective(x,prev,1)
        b,_=objective(-x,prev,1)
        self.assertTrue((a>b).all())
        a.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        for _ in range(7):_,prev=objective(x,prev,1)
        self.assertEqual(len(prev),3)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_independent_seeds(self):
        torch.manual_seed(41)
        p.robot=True;p.R=np.array([[14.,1.],[1.,9.]])
        models=[p.build() for _ in range(3)]
        for net in models:
            for layer in (net.rhead,net.head):torch.nn.init.normal_(layer.weight,std=.05)
        model=grouped(models)
        g=torch.randn(6,6,2,dtype=torch.double,device='cuda');g[0,2:4]=torch.nan
        m=torch.randn(6,26,3,dtype=torch.double,device='cuda')*.1
        x,u,reg,_=model(g,m)
        (x.square().mean()*3+.03*reg).backward()
        grads=[v.grad.clone() for v in model.parameters()]
        model.zero_grad(set_to_none=True)
        for i,net in enumerate(models):
            sl=slice(2*i,2*i+2)
            y,w,r,_=net(g[sl],m[sl])
            torch.testing.assert_close(y,x[sl])
            torch.testing.assert_close(w,u[sl])
            (y.square().mean()+.01*r).backward()
        for v,ref in zip(model.parameters(),grads):torch.testing.assert_close(v.grad,ref,atol=1e-8,rtol=1e-7)
if __name__=='__main__':unittest.main()
