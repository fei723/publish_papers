"""Author KNet/Split gain networks with shared NCLT controls and GPS masks.

No gain clipping, handcrafted gain blend or reference-state initialization.
Split preserves detached state recursion and alternating parameter groups.
"""
import numpy as np
import torch
from torch import nn
from adapters.official import KalmanNet, SplitKalmanNet


class Single(nn.Module):
    def __init__(self,spec,method='knet'):
        super().__init__()
        if method not in ('knet','split'):raise ValueError(method)
        self.method=method
        self.net=(KalmanNet if method=='knet' else SplitKalmanNet)(spec.a[1],spec.h)

    @staticmethod
    def bias(controls):
        v=controls[...,:2].mean(-1);vx=v*controls[...,2].cos();vy=v*controls[...,2].sin()
        return torch.stack([vx,vy,vx,vy,controls[...,2],controls[...,3]],-1)

    def forward(self,y,controls):
        net=self.net;B,T,_=y.shape;valid=torch.isfinite(y).all(-1)
        if not valid[:,0].all():raise ValueError('Initial GPS invalid')
        obs=torch.nan_to_num(y);bias=self.bias(controls)
        x0=torch.cat([obs[:,0],bias[:,0,2:]],-1)
        first_pred=x0@net.A.T+bias[:,1]
        x1=torch.cat([torch.where(valid[:,1,None],obs[:,1],first_pred[:,:2]),bias[:,1,2:]],-1)
        state=x1;previous=x0;prior_previous=first_pred
        oldy=torch.where(valid[:,1,None],obs[:,1],obs[:,0]);est=[x0,x1]
        if self.method=='knet':
            core=net.kernel;core.batch_size=B;core.device=y.device
            for n in ('prior_Q','prior_Sigma','prior_S'):setattr(core,n,getattr(core,n).to(y.device))
            core.init_hidden_KNet()
        else:net.reset_hidden(B)
        for k in range(2,T):
            active=valid[:,k];pred=state@net.A.T+bias[:,k]
            residual=torch.where(active[:,None],obs[:,k]-pred@net.H.T,torch.zeros_like(obs[:,k]))
            if self.method=='knet':
                core.m1x_posterior=state[...,None];core.m1x_posterior_previous=previous[...,None]
                core.m1x_prior_previous=prior_previous[...,None];core.m1y=(pred@net.H.T)[...,None];core.y_previous=oldy[...,None]
                old=[core.h_Q,core.h_Sigma,core.h_S]
                core.step_KGain_est((pred@net.H.T+residual)[...,None]);gain=core.KGain
                for n,h in zip(('h_Q','h_Sigma','h_S'),old):setattr(core,n,torch.where(active[None,:,None],getattr(core,n),h))
            else:
                # Author first-update convention; no future sample is read.
                if k==2:previous=state;prior_previous=pred.detach()
                diff=torch.where(active[:,None],obs[:,k]-oldy,torch.zeros_like(oldy))
                if k==2:diff=torch.zeros_like(diff)
                h1,h2=net.h1,net.h2
                P,S=net.factors(previous-prior_previous,residual,state-previous,diff)
                gain=P@net.H.T@S
                net.h1=torch.where(active[None,:,None],net.h1,h1);net.h2=torch.where(active[None,:,None],net.h2,h2)
            updated=torch.where(active[:,None],pred+(gain@residual[...,None]).squeeze(-1),pred)
            est.append(updated);previous=state;prior_previous=pred;oldy=torch.where(active[:,None],obs[:,k],oldy)
            state=updated
            if self.method=='split':previous=previous.detach();prior_previous=prior_previous.detach();state=state.detach()
            if not torch.isfinite(updated).all() or updated.abs().max()>1e8:raise FloatingPointError('Neural filter diverged')
        return torch.stack(est,1)

    def parameter_groups(self):
        return self.net.groups() if self.method=='split' else [list(self.parameters())]
