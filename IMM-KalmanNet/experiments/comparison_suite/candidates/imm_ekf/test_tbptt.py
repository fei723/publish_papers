import torch
import numpy as np
from .test_neural import Contract
from .neural import Policy,forward,history,tensor

class Streaming(Contract):
    def test_continuity(self):
        net=Policy('full')
        torch.nn.init.normal_(net.head.weight,std=.12)
        g=self.g.copy();g[2:12]=np.nan
        m=tensor(self.m)[None];f=history(self.m,g)[None];g=tensor(g)[None]
        allx,allu,*_=forward(m,g,f,net,self.base)
        a,b,_,_,carry,aux=forward(m[:,:41],g[:,:9],f[:,:41],net,self.base,None,True,True)
        self.assertTrue(all(not x.requires_grad for x in carry))
        c,d,_,_,_,loss=forward(m[:,40:],g[:,8:],f[:,40:],net,self.base,carry,True,True)
        torch.testing.assert_close(torch.cat([a,c],1),allx)
        torch.testing.assert_close(torch.cat([b,d],1),allu)
        (loss+aux).backward()
        self.assertTrue(torch.isfinite(net.head.weight.grad).all())
    def test_missing(self):
        net=Policy('gps')
        g=self.g.copy();g[1:]=np.nan
        result=forward(tensor(self.m)[None],tensor(g)[None],history(self.m,g)[None],net,self.base,None,True,True)
        self.assertEqual(result[-1].item(),0.)

    def test_matched_sampling_and_outage(self):
        from .tbptt import batch
        m=np.zeros((5001,3))
        g=np.repeat(np.arange(1001.)[:,None],2,axis=1)
        g[120:210]=np.nan
        t=np.arange(1001)[:,None]
        def sample(mode):return batch(m,g,t,mode,np.random.default_rng(17),np.random.default_rng(23))
        for x,y in zip(sample('reset'),sample('paired')):
            torch.testing.assert_close(x,y,equal_nan=True)
        self.assertTrue(torch.isfinite(sample('paired')[1][:,::16]).all())
        natural=sample('natural')
        outage=sample('outage')
        torch.testing.assert_close(natural[2],outage[2])
        for x,y in zip(outage,sample('joint')):
            torch.testing.assert_close(x,y,equal_nan=True)
        hidden=torch.isfinite(natural[1][:,:,0])&~torch.isfinite(outage[1][:,:,0])
        self.assertGreater(int(hidden.sum()),0)
        self.assertEqual(float(outage[3][:,::5,5][hidden].sum()),0.)
