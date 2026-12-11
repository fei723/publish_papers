"""Causal task adapters; vendored author networks and frozen assets stay untouched."""
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from adapters.official import KalmanNet, SplitKalmanNet
from baselines.ensknets import reference
from candidates.structured_imm.model import StructuredIMM, FilterState
from .data import CONFIG


def normalize(task, y, truth=None):
    """Translation from first observed position; never from true initial state."""
    offset=y.new_zeros((len(y),1,task.spec.h.shape[1]))
    offset[:,:,list(task.spec.position)]=y[:,:1]
    H=y.new_tensor(task.spec.h)
    return (y-offset@H.T)/task.unit, None if truth is None else (truth-offset)/task.unit, offset


def bias(task, controls, model_index=None):
    if not task.controlled:
        return None
    scales=controls.new_tensor(CONFIG['nclt']['hypotheses'])
    if model_index is not None:
        scales=scales[model_index:model_index+1]
    speed=(controls[:,0]+controls[:,1])/2
    vx=speed[:,None]*scales[None]*controls[:,2,None].cos()
    vy=speed[:,None]*scales[None]*controls[:,2,None].sin()
    heading=controls[:,2,None].expand_as(vx)
    omega=controls[:,3,None].expand_as(vx)
    return torch.stack([vx,vy,vx,vy,heading,omega],-1)/task.unit


def initial(task, y, controls=None):
    H=y.new_tensor(task.spec.h)
    x=y@torch.linalg.pinv(H).T
    if task.controlled:
        b=bias(task,controls,1)[:,0]
        x=torch.cat([x[:,:2],b[:,2:]],-1)
    return x


def start(task,y,controls):
    if task.controlled:
        return 1,[initial(task,y[:,0],controls[:,0])]
    return 2,[initial(task,y[:,0]),initial(task,y[:,1])]


class IMM(nn.Module):
    def __init__(self,task,method='immkn',seed=17):
        super().__init__();self.task=task;self.method=method
        s=task.spec
        self.net=StructuredIMM(s.a,s.h,s.q/task.unit**2,s.r/task.unit**2,s.transition,
            learn_noise=method=='immkn',learn_transition=method=='immkn')
        self.net.initial_covariance.copy_(torch.eye(s.h.shape[1])/task.unit**2)
        if method=='IMM_mismatch':
            rng=np.random.default_rng(331000+seed)
            with torch.no_grad():
                self.net.Q0.mul_(10**rng.uniform(-1,1));self.net.R0.mul_(10**rng.uniform(-1,1))
                self.net.Rroot.copy_(torch.linalg.cholesky(self.net.R0))
                self.net.transition0.copy_(torch.tensor(rng.dirichlet(np.ones(self.net.n),size=self.net.n)))

    def forward(self,y,valid,controls=None):
        net=self.net
        begin,estimates=start(self.task,y,controls)
        x=estimates[-1];B=len(y)
        state=FilterState(x[:,None].expand(-1,net.n,-1),net.initial_covariance.expand(B,net.n,-1,-1),y.new_full((B,net.n),1/net.n),y.new_zeros((B,net.hidden_size)),x,y[:,begin-1])
        probs=[state.probability for _ in estimates];diags=[]
        r=net.R0.expand(B,-1,-1)
        for t in range(begin,y.shape[1]):
            b=None if controls is None else bias(self.task,controls[:,t])
            est,state,d=net.step(y[:,t],state,control_bias=b,observed=valid[:,t],r_override=r if self.method=='IMM_adaptive' else None)
            if self.method=='IMM_adaptive':
                # Causal innovation covariance matching; mask prevents fake updates.
                v=d['innovation']
                hph=d['innovation_covariance']-r[:,None]
                empirical=torch.einsum('bn,bnij->bij',state.probability,v[:,:,:,None]*v[:,:,None,:]-hph)
                base=torch.diagonal(net.R0)
                target=torch.diag_embed(torch.diagonal(empirical,dim1=-2,dim2=-1).clamp(.1*base,10*base))
                r=torch.where(valid[:,t,None,None],.98*r+.02*target,r)
            estimates.append(est);probs.append(state.probability);diags.append(d)
        return torch.stack(estimates,1),dict(probability=torch.stack(probs,1),diagnostics=diags)


class Single(nn.Module):
    """Official KNet/Split gain networks; controlled/masked causal task wrapper."""
    def __init__(self,task,method,index=0):
        super().__init__();self.task=task;self.method=method;self.index=index
        self.net=(KalmanNet if method=='knet' else SplitKalmanNet)(task.spec.a[index],task.spec.h)

    def forward(self,y,valid,controls=None):
        net=self.net;B,T,_=y.shape
        begin,estimates=start(self.task,y,controls)
        state=estimates[-1];previous=state;prior_previous=state;oldy=y[:,begin-1]
        if self.method=='split' and not self.task.controlled:
            prior_previous=state@net.A.T;oldy=y[:,begin]
        if self.method=='knet':
            core=net.kernel;core.batch_size=B;core.device=y.device
            for name in ('prior_Q','prior_Sigma','prior_S'):
                setattr(core,name,getattr(core,name).to(y.device))
            core.init_hidden_KNet()
        else:
            net.reset_hidden(B)
        for t in range(begin,T):
            pred=state@net.A.T
            if controls is not None:
                pred=pred+bias(self.task,controls[:,t],self.index)[:,0]
            residual=torch.where(valid[:,t,None],y[:,t]-pred@net.H.T,torch.zeros_like(y[:,t]))
            if self.method=='knet':
                core.m1x_posterior=state[...,None];core.m1x_posterior_previous=previous[...,None]
                core.m1x_prior_previous=prior_previous[...,None];core.m1y=(pred@net.H.T)[...,None];core.y_previous=oldy[...,None]
                hidden=[core.h_Q,core.h_Sigma,core.h_S]
                core.step_KGain_est((pred@net.H.T+residual)[...,None]);gain=core.KGain
                for name,old in zip(('h_Q','h_Sigma','h_S'),hidden):
                    setattr(core,name,torch.where(valid[:,t][None,:,None],getattr(core,name),old))
            else:
                h1,h2=net.h1,net.h2
                P,S=net.factors(previous-prior_previous,residual,state-previous,torch.where(valid[:,t,None],y[:,t]-oldy,torch.zeros_like(oldy)))
                gain=P@net.H.T@S
                net.h1=torch.where(valid[:,t][None,:,None],net.h1,h1);net.h2=torch.where(valid[:,t][None,:,None],net.h2,h2)
            updated=pred+(gain@residual[...,None]).squeeze(-1)
            estimates.append(updated)
            previous=state;prior_previous=pred;oldy=torch.where(valid[:,t,None],y[:,t],oldy)
            if self.method=='split':
                previous=previous.detach();prior_previous=prior_previous.detach();state=updated.detach()
            else:
                state=updated
        return torch.stack(estimates,1),{}


class GainExpert(nn.Module):
    """Paper-style architecture1 with task-dependent d,m; no new gain clipping."""
    def __init__(self,task,index):
        super().__init__();self.task=task;self.index=index;self.d=task.spec.h.shape[1];self.m=task.spec.h.shape[0]
        for key,value in [('A',task.spec.a[index]),('H',task.spec.h),('Q',task.spec.q/task.unit**2),('R',task.spec.r/task.unit**2)]:
            self.register_buffer(key,torch.tensor(value,dtype=torch.float32))
        self.embedding=nn.Sequential(nn.Linear(self.d+self.m,480),nn.ReLU())
        self.gru=nn.GRUCell(480,200)
        self.project=nn.Sequential(nn.Linear(200,32),nn.ReLU(),nn.Linear(32,self.d*self.m))
        with torch.no_grad():
            p=torch.eye(self.d)
            for _ in range(200):
                pp=self.A@p@self.A.T+self.Q;s=self.H@pp@self.H.T+self.R;k=torch.linalg.solve(s,self.H@pp).T
                b=torch.eye(self.d)-k@self.H;p=b@pp@b.T+k@self.R@k.T
            nn.init.zeros_(self.project[-1].weight);self.project[-1].bias.copy_(k.flatten())

    def forward(self,y,valid,controls=None):
        begin,estimates=start(self.task,y,controls)
        state=estimates[-1];correction=torch.zeros_like(state);hidden=y.new_zeros((len(y),200))
        for t in range(begin,y.shape[1]):
            pred=state@self.A.T
            if controls is not None:
                pred=pred+bias(self.task,controls[:,t],self.index)[:,0]
            v=torch.where(valid[:,t,None],y[:,t]-pred@self.H.T,torch.zeros_like(y[:,t]))
            h=self.gru(self.embedding(torch.cat([F.normalize(v,dim=-1,eps=1e-12),F.normalize(correction,dim=-1,eps=1e-12)],-1)),hidden)
            hidden=torch.where(valid[:,t,None],h,hidden)
            k=self.project(hidden).reshape(-1,self.d,self.m)
            correction=(k@v[...,None]).squeeze(-1)
            state=pred+correction;estimates.append(state)
        return torch.stack(estimates,1),{}


class Ensemble(nn.Module):
    def __init__(self,task):
        super().__init__();self.task=task;self.n=len(task.spec.a);self.d=task.spec.h.shape[1]
        self.experts=nn.ModuleList([GainExpert(task,i) for i in range(self.n)])
        self.corrector=reference.FusionBranch(self.n*self.d,self.n*self.d)
        self.classifier=reference.FusionBranch(task.spec.h.shape[0],self.n)
        for head in (self.corrector.output,self.classifier.output):
            nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)

    def fuse(self,bank,y,valid):
        # Frame-wise masked recurrence preserves LSTM memory during GPS loss.
        cs=ps=None;lastprob=y.new_full((len(y),self.n),1/self.n);out=[];probs=[]
        for t in range(y.shape[1]):
            ey=bank[:,t].mean(1)@self.experts[0].H.T
            safe=torch.where(valid[:,t,None],y[:,t],ey)
            delta,newcs=self.corrector(bank[:,t:t+1].flatten(-2),cs)
            logits,newps=self.classifier(safe[:,None],ps)
            if cs is None:
                cs=tuple(torch.zeros_like(v) for v in newcs);ps=tuple(torch.zeros_like(v) for v in newps)
            cs=tuple(torch.where(valid[:,t][None,:,None],v,old) for v,old in zip(newcs,cs))
            ps=tuple(torch.where(valid[:,t][None,:,None],v,old) for v,old in zip(newps,ps))
            prob=torch.where(valid[:,t,None],logits[:,0].softmax(-1),lastprob)
            correction=torch.where(valid[:,t,None,None],delta[:,0].reshape(-1,self.n,self.d),torch.zeros_like(bank[:,t]))
            out.append((prob[...,None]*(bank[:,t]+correction)).sum(1));probs.append(prob);lastprob=prob
        return torch.stack(out,1),dict(probability=torch.stack(probs,1))

    def forward(self,y,valid,controls=None):
        bank=torch.stack([net(y,valid,controls)[0] for net in self.experts],2)
        return self.fuse(bank,y,valid)


class EKF(nn.Module):
    """Single nominal controlled KF/EKF; exact supplied transition Jacobian."""
    def __init__(self,task):
        super().__init__();self.task=task;self.index=1 if task.controlled else 0
        for name,v in [('A',task.spec.a[self.index]),('H',task.spec.h),('Q',task.spec.q/task.unit**2),('R',task.spec.r/task.unit**2)]:
            self.register_buffer(name,torch.tensor(v,dtype=torch.float64))

    def forward(self,y,valid,controls=None):
        begin,estimates=start(self.task,y,controls)
        x=estimates[-1];d=x.shape[-1];I=torch.eye(d,dtype=y.dtype,device=y.device)
        P=I.expand(len(y),-1,-1)/self.task.unit**2
        for t in range(begin,y.shape[1]):
            x=x@self.A.T
            if controls is not None:
                x=x+bias(self.task,controls[:,t],self.index)[:,0]
            P=self.A@P@self.A.T+self.Q
            v=torch.where(valid[:,t,None],y[:,t]-x@self.H.T,torch.zeros_like(y[:,t]))
            K=torch.linalg.solve(self.H@P@self.H.T+self.R,self.H@P).transpose(-1,-2)
            x=x+(K@v[...,None]).squeeze(-1)
            B=I-K@self.H;post=B@P@B.transpose(-1,-2)+K@self.R@K.transpose(-1,-2)
            P=torch.where(valid[:,t,None,None],post,P)
            estimates.append(x)
        return torch.stack(estimates,1),{}


def build(task,method,index=0,seed=17):
    if method=='EKF':
        return EKF(task)
    if method in ('immkn','IMM_calibrated','IMM_adaptive','IMM_mismatch'):
        return IMM(task,method,seed)
    if method in ('knet','split'):
        return Single(task,method,index)
    if method=='ensknets':
        return Ensemble(task)
    raise ValueError(method)
