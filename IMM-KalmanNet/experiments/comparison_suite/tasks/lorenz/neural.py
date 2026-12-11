"""Nonlinear adapters; official source and original linear benchmark stay unchanged."""
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from adapters.official import ROOT,module,SplitKalmanNet


def torch_step(x,config):
    """Differentiable RK4, (...,3); no affine position translation for Lorenz."""
    p=config['parameters'];h=config['dt']/config['filter_substeps']
    def f(z):
        a,b,c=z.unbind(-1)
        return torch.stack((p['sigma']*(b-a),a*(p['rho']-c)-b,a*b-p['beta']*c),-1)
    for _ in range(config['filter_substeps']):
        a=f(x);b=f(x+h*a/2);c=f(x+h*b/2);d=f(x+h*c);x=x+h*(a+2*b+2*c+d)/6
    return x


class LorenzKalmanNet(nn.Module):
    def __init__(self,config,device='cpu'):
        super().__init__();self.config=config
        core=module('official_tsp_knet',ROOT/'vendor/KalmanNet_TSP/KNet/KalmanNet_nn.py')
        self.kernel=core.KalmanNetNN()
        args=SimpleNamespace(use_cuda=str(device).startswith('cuda'),n_batch=1,in_mult_KNet=5,out_mult_KNet=40)
        system=SimpleNamespace(f=self.f,h=lambda x:x,m=3,n=3,prior_Q=torch.eye(3),prior_Sigma=torch.zeros(3,3),prior_S=torch.eye(3))
        self.kernel.NNBuild(system,args);self.to(device)
    def f(self,x):return torch_step(x.squeeze(-1),self.config).unsqueeze(-1)
    def rollout(self,y):
        B,T,_=y.shape;self.kernel.device=y.device;self.kernel.batch_size=B
        for key in ['prior_Q','prior_Sigma','prior_S']:setattr(self.kernel,key,getattr(self.kernel,key).to(y.device))
        self.kernel.init_hidden_KNet();self.kernel.InitSequence(y[:,0,:,None],T);out=[y[:,0]]
        for k in range(1,T):out.append(self.kernel(y[:,k,:,None]).squeeze(-1))
        return torch.stack(out,1)


class LorenzSplitKalmanNet(SplitKalmanNet):
    def __init__(self,config,device='cpu'):
        super().__init__(np.eye(3),np.eye(3),device);self.config=config
    def rollout(self,y):
        B,T,_=y.shape;self.reset_hidden(B);state=y[:,0];past=state.detach().clone()
        past_pred=torch_step(state,self.config).detach();past_obs=y[:,min(1,T-1)].detach().clone();out=[state]
        for k in range(1,T):
            pred=torch_step(state,self.config);v=y[:,k]-pred
            P,S=self.factors(past-past_pred,v,state-past,y[:,k]-past_obs)
            updated=pred+(P@self.H.T@S@v[:,:,None]).squeeze(-1)
            out.append(updated);past_pred=pred.detach().clone();past=state.detach().clone()
            past_obs=y[:,k].detach().clone();state=updated.detach().clone()
        return torch.stack(out,1)
