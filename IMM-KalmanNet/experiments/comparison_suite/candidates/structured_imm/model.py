"""Differentiable linear IMM with history-conditioned transition and noise scales.

No learned P/S/K replacement. Parameters for t are produced from hidden history
through t-1. Current innovation updates that history only AFTER current fusion.
No hidden-state or posterior detachment inside rollout; explicit detach_state is
provided for truncated BPTT while retaining numerical memory across chunks.
"""
from typing import NamedTuple
import math
import torch
from torch import nn


class FilterState(NamedTuple):
    branch: torch.Tensor
    covariance: torch.Tensor
    probability: torch.Tensor
    hidden: torch.Tensor
    fused: torch.Tensor
    observation: torch.Tensor


def detach_state(state):
    return FilterState(*(v.detach() for v in state))


class StructuredIMM(nn.Module):
    def __init__(self,A,H,Q,R,transition,hidden=48,learn_noise=True,learn_transition=True,
                 log_q_bound=math.log(10),log_r_bound=math.log(4),transition_bound=2.):
        super().__init__()
        # The model operates in uniform reversible state/observation coordinates.
        for name,value in [('A',A),('H',H),('Q0',Q),('R0',R),('transition0',transition)]:
            self.register_buffer(name,torch.as_tensor(value,dtype=torch.float64).clone())
        self.n,self.d,_=self.A.shape;self.m=self.H.shape[0]
        if min(torch.linalg.eigvalsh(self.Q0).min(),torch.linalg.eigvalsh(self.R0).min())<=0:
            raise ValueError('Q0/R0 must be positive definite')
        if (self.transition0<=0).any() or not torch.allclose(self.transition0.sum(-1),torch.ones(self.n,dtype=torch.float64)):
            raise ValueError('Transition baseline must be strictly positive and row stochastic')
        self.register_buffer('Hpinv',torch.linalg.pinv(self.H))
        self.register_buffer('Rroot',torch.linalg.cholesky(self.R0))
        self.register_buffer('eye',torch.eye(self.d,dtype=torch.float64))
        self.register_buffer('initial_covariance',torch.eye(self.d,dtype=torch.float64))
        self.learn_noise=learn_noise;self.learn_transition=learn_transition
        self.hidden_size=hidden;self.log_q_bound=log_q_bound;self.log_r_bound=log_r_bound;self.transition_bound=transition_bound
        width=2*self.n*self.m+self.n*self.d+self.d+self.m+self.n
        self.embedding=nn.Sequential(nn.Linear(width,hidden),nn.Tanh())
        self.memory=nn.GRUCell(hidden,hidden)
        self.noise_head=nn.Linear(hidden,self.n+self.m)
        self.transition_head=nn.Linear(hidden,self.n*self.n)
        # Zero modulation starts at the analytic IMM; embedding remains learnable.
        for head in [self.noise_head,self.transition_head]:
            nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
        for p in self.noise_head.parameters():p.requires_grad_(learn_noise)
        for p in self.transition_head.parameters():p.requires_grad_(learn_transition)
        if not (learn_noise or learn_transition):
            for block in [self.embedding,self.memory]:
                for p in block.parameters():p.requires_grad_(False)
        self.double()

    def initial(self,y):
        if y.ndim!=3 or y.shape[1]!=2 or y.shape[-1]!=self.m:raise ValueError('Need two initial observations')
        x=y[:,1]@self.Hpinv.T;B=len(y)
        return FilterState(x[:,None].expand(-1,self.n,-1),
            self.initial_covariance.expand(B,self.n,-1,-1),
            y.new_full((B,self.n),1/self.n),y.new_zeros((B,self.hidden_size)),x,y[:,1])

    def parameters_from_history(self,hidden):
        B=len(hidden)
        if self.learn_noise:
            raw=torch.tanh(self.noise_head(hidden))
            qlog=raw[:,:self.n]*self.log_q_bound;rlog=raw[:,self.n:]*self.log_r_bound
        else:qlog=hidden.new_zeros((B,self.n));rlog=hidden.new_zeros((B,self.m))
        if self.learn_transition:delta=torch.tanh(self.transition_head(hidden)).reshape(B,self.n,self.n)*self.transition_bound
        else:delta=hidden.new_zeros((B,self.n,self.n))
        pi=torch.softmax(torch.log(self.transition0)+delta,-1)
        q=self.Q0[None,None]*qlog.exp()[:,:,None,None]
        # Same R across all models. Full baseline correlations are retained.
        r=self.Rroot@torch.diag_embed(rlog.exp())@self.Rroot.T
        return pi,q,r,torch.cat([qlog,rlog,delta.flatten(1)],-1)

    def step(self,y,state,control_bias=None,observed=None,r_override=None):
        branch,cov,u,hidden,fused,oldy=state
        pi,q,r,modulation=self.parameters_from_history(hidden)
        if r_override is not None:r=r_override
        if observed is None:observed=torch.ones(len(y),dtype=torch.bool,device=y.device)
        joint=u[:,:,None]*pi;prior=joint.sum(1);mix=joint/prior[:,None,:]
        mixed=torch.einsum('bij,bid->bjd',mix,branch)
        diff=branch[:,:,None,:]-mixed[:,None,:,:]
        p0=torch.einsum('bij,bijkl->bjkl',mix,cov[:,:,None,:,:]+diff[:,:,:,:,None]*diff[:,:,:,None,:])
        pred=torch.einsum('nij,bnj->bni',self.A,mixed)
        if control_bias is not None:pred=pred+control_bias
        pp=self.A@p0@self.A.transpose(-1,-2)+q
        innovation=torch.where(observed[:,None,None],y[:,None,:]-pred@self.H.T,torch.zeros_like(pred@self.H.T))
        innovation_cov=self.H@pp@self.H.T+r[:,None]
        chol=torch.linalg.cholesky(innovation_cov)
        # solve S K^T = H P, avoiding a matrix inverse.
        gain=torch.cholesky_solve(self.H@pp,chol).transpose(-1,-2)
        corrected=pred+(gain@innovation[...,None]).squeeze(-1)
        ikh=self.eye-gain@self.H
        posterior=ikh@pp@ikh.transpose(-1,-2)+gain@r[:,None]@gain.transpose(-1,-2)
        posterior=(posterior+posterior.transpose(-1,-2))*.5
        white=torch.linalg.solve_triangular(chol,innovation[...,None],upper=False).squeeze(-1)
        logdet=2*torch.log(torch.diagonal(chol,dim1=-2,dim2=-1)).sum(-1)
        loglike=-.5*(white.square().sum(-1)+logdet+self.m*math.log(2*math.pi))
        loglike=torch.where(observed[:,None],loglike,torch.zeros_like(loglike))
        corrected=torch.where(observed[:,None,None],corrected,pred)
        posterior=torch.where(observed[:,None,None,None],posterior,pp)
        logjoint=prior.log()+loglike
        probability=torch.softmax(logjoint,-1)
        current=torch.einsum('bn,bnd->bd',probability,corrected)
        delta=corrected-current[:,None,:]
        fused_cov=torch.einsum('bn,bnij->bij',probability,posterior+delta[:,:,:,None]*delta[:,:,None,:])
        feature=torch.cat([white.flatten(1),torch.log(torch.diagonal(innovation_cov,dim1=-2,dim2=-1)).flatten(1),
            (corrected-pred).flatten(1),current-fused,y-oldy,probability],-1)
        # Clamp is a documented numerical safeguard, not per-task event logic.
        memory=self.memory(self.embedding(feature.clamp(-20,20)),hidden)
        memory=torch.where(observed[:,None],memory,hidden)
        current_y=torch.where(observed[:,None],y,oldy)
        updated=FilterState(corrected,posterior,probability,memory,current,current_y)
        return current,updated,dict(covariance=fused_cov,probability=probability,
            predictive_nll=-torch.logsumexp(logjoint,-1),modulation=modulation,
            transition=pi,Q=q,R=r,gain=gain,innovation=innovation,innovation_covariance=innovation_cov)

    def rollout(self,y,state=None):
        """Normalized coordinates. A continuation chunk contains only new samples."""
        estimates=[];diagnostics=[]
        if state is None:
            if y.shape[1]<3:raise ValueError('Need at least 3 observations')
            state=self.initial(y[:,:2]);estimates=[y[:,0]@self.Hpinv.T,state.fused];start=2
        else:start=0
        for t in range(start,y.shape[1]):
            estimate,state,diagnostic=self.step(y[:,t],state)
            estimates.append(estimate);diagnostics.append(diagnostic)
        return torch.stack(estimates,1),state,{key:torch.stack([r[key] for r in diagnostics],1) for key in diagnostics[0]}
