import unittest
import torch
import numpy as np
from .model import Filter,dataset,data
from .run import pack
from candidates.immkn_nclt_v2.model import rollout


class Contract(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def test_marginal_matches_original_with_missing(self):
        orig,splits,_=data.load()
        s,rows,_=dataset('speed')
        r=splits['train'][0]
        y,t,b=pack([rows[0][0]])
        y=y[:,:90].clone()
        y[:,1]=torch.nan
        y[:,14:35]=torch.nan
        for method in ('adaptive','cal'):
            ref=rollout(y.numpy(),orig,controls=r['controls'][:90],adaptive=method=='adaptive')
            pred,u=Filter(s,method)(y,b[:,:90])
            torch.testing.assert_close(pred,ref['x'][:,2:,:2],atol=1e-8,rtol=1e-8)
            torch.testing.assert_close(u,ref['u'][:,2:])

    def test_causal_and_gradients(self):
        for bank in ('cvct','heading','noise'):
            s,rows,_=dataset(bank)
            y,t,b=pack([rows[0][0]])
            y,b=y[:,:32].clone(),b[:,:32].clone()
            y[:,8:12]=torch.nan
            net=Filter(s,'full')
            pred,u=net(y,b)
            torch.testing.assert_close(pred,Filter(s,'adaptive')(y,b)[0])
            (pred-t[:,2:32]).square().mean().backward()
            grad=net.head.weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            for part in [grad[:2],grad[2],grad[3:]]:
                self.assertGreater(part.norm().item(),0)
            with torch.no_grad():
                net.head.weight.normal_(0,.1)
                x,u=net(y,b)
                y[:,20:]+=50
                b[:,20:]+=1
                torch.testing.assert_close(x[:,:18],net(y,b)[0][:,:18])
                torch.testing.assert_close(u.sum(-1),torch.ones_like(u[:,:,0]))

if __name__=='__main__': unittest.main()
