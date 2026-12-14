import unittest
import numpy as np
import torch
from .single import Single
from .test_contract import spec

class Contracts(unittest.TestCase):
    def test_author_networks_mask_causality_reset_and_gradients(self):
        torch.set_num_threads(1)
        for method in ('knet','split'):
            with self.subTest(method=method):
                torch.manual_seed(17);net=Single(spec(),method)
                y=torch.stack([torch.arange(20)*.5,torch.arange(20)*.2],-1)[None]
                u=torch.tensor([.5,.6,.3,.01]).expand(1,20,4)
                with torch.inference_mode():
                    a=net(y,u);b=net(y,u);changed=y.clone();changed[:,12:]=float('nan');c=net(changed,u)
                self.assertTrue(torch.equal(a,b));self.assertTrue(torch.equal(a[:,:12],c[:,:12]))
                speed=u[0,13:,:2].mean(-1);delta=torch.stack([speed*u[0,13:,2].cos(),speed*u[0,13:,2].sin()],-1)
                torch.testing.assert_close(c[0,13:,:2]-c[0,12:-1,:2],delta,atol=1e-5,rtol=1e-5)
                net.zero_grad();loss=net(y,u)[:,4:,:2].square().mean();loss.backward()
                grads=[p.grad for p in net.parameters() if p.grad is not None]
                self.assertTrue(grads);self.assertTrue(all(torch.isfinite(g).all() for g in grads))

if __name__=='__main__':unittest.main()
