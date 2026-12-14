"""Single-model neural GPS gains on a seven-state CTRA error-state transition."""
import numpy as np
import torch
from torch import nn
from adapters.official import KalmanNet,SplitKalmanNet

class Fusion(nn.Module):
    def __init__(self,method,R):
        super().__init__()
        assert method in ('knet','split')
        self.method=method
        self.net=(KalmanNet if method=='knet' else SplitKalmanNet)(np.eye(7),np.eye(2,7))
        # Dimensionless state. Initial output gain is 0.05 on position only.
        self.register_buffer('scale',torch.tensor([*np.sqrt(np.diag(R)),.15,.15,.12,.002,.4],dtype=torch.float32))
        c=self.net.kernel
        with torch.no_grad():
            if method=='knet':
                c.FC2[-1].weight.zero_()
                c.FC2[-1].bias.copy_((.05*torch.eye(7,2)).flatten())
            else:
                for block,n,b in [(c.l2,7,1.),(c.l4,2,.05)]:
                    block[-1].weight.zero_()
                    block[-1].bias.copy_((b*torch.eye(n)).flatten())

    def forward(self,x,A,g,carry=None):
        net=self.net;c=net.kernel
        kn=self.method=='knet'
        names=('h_Q','h_Sigma','h_S') if kn else ('h1','h2')
        owner=c if kn else net
        if kn:
            c.batch_size=len(g);c.device=g.device
        if carry is None:
            if not torch.isfinite(g[:,0]).all():raise ValueError('initial fix missing')
            delta=torch.zeros_like(x[:,0])
            delta[:,:2]=g[:,0]-x[:,0,:2]
            prev=last=x[:,0]+delta
            obs=g[:,0]
            if kn:
                for n in ('prior_Q','prior_Sigma','prior_S'):setattr(c,n,getattr(c,n).to(g.device))
                c.init_hidden_KNet()
            else:net.reset_hidden(len(g))
        else:
            delta,prev,last,obs,*hidden=carry
            for n,h in zip(names,hidden):setattr(owner,n,h)
        out=[]
        for k in range(1,g.shape[1]):
            pred=x[:,k]+(A[:,k]@delta[...,None]).squeeze(-1)
            ok=g[:,k].isfinite().all(1,keepdim=True)
            y=torch.where(ok,g[:,k],pred[:,:2])
            innovation=(y-pred[:,:2])/self.scale[:2]
            # Huber influence on normalized GPS residual, no synthetic GPS in outages.
            v=innovation/(innovation.norm(dim=1,keepdim=True)/2.5).clamp_min(1.)
            diff=(y-obs)/self.scale[:2]
            state=x[:,k-1]+delta
            evolution=state-prev
            yaw=evolution[:,3:4]
            evolution=torch.cat((evolution[:,:3],torch.atan2(yaw.sin(),yaw.cos()),evolution[:,4:]),1)/self.scale
            correction=(state-last)/self.scale
            old=[getattr(owner,n) for n in names]
            if kn:
                c.m1x_posterior=torch.zeros_like(state[...,None])
                c.m1x_posterior_previous=-evolution[...,None]
                c.m1x_prior_previous=-correction[...,None]
                c.m1y=torch.zeros_like(v[...,None])
                c.y_previous=(v-diff)[...,None]
                c.step_KGain_est(v[...,None])
                gain=c.KGain
            else:
                P,S=net.factors(correction,v,evolution,diff)
                gain=P@net.H.T@S
            for n,h in zip(names,old):setattr(owner,n,torch.where(ok[None],getattr(owner,n),h))
            update=pred+self.scale*(gain@v[...,None]).squeeze(-1)
            post=torch.where(ok,update,pred)
            out.append(post)
            delta=post-x[:,k]
            prev,last=state,pred
            if not kn:delta,prev,last=delta.detach(),prev.detach(),last.detach()
            obs=torch.where(ok,y,obs)
        return torch.stack(out,1),tuple(z.detach() for z in (delta,prev,last,obs,*[getattr(owner,n) for n in names]))
