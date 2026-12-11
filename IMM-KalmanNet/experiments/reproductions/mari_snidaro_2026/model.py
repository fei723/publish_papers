"""Independent EnsKNets/AttEnsKNets structure, with explicit ambiguous settings.
No code below is claimed to be the authors' implementation.
"""
from typing import NamedTuple
import math
import torch
from torch import nn
import torch.nn.functional as F


class ExpertState(NamedTuple):
    posterior:torch.Tensor
    covariance:torch.Tensor
    previous_correction:torch.Tensor
    hidden:torch.Tensor


class GainExpert(nn.Module):
    """Architecture1: FC-ReLU, single GRU, FC-ReLU-FC -> direct 4x2 K."""
    def __init__(self,A,H,Q,R,hidden=200,fc1=480,fc2=32):
        super().__init__();self.hidden_size=hidden
        for key,v in [('A',A),('H',H),('Q',Q),('R',R)]:self.register_buffer(key,torch.as_tensor(v,dtype=torch.float32).clone())
        self.register_buffer('eye',torch.eye(4))
        self.embedding=nn.Sequential(nn.Linear(6,fc1),nn.ReLU())
        self.gru=nn.GRUCell(fc1,hidden);self.project=nn.Sequential(nn.Linear(hidden,fc2),nn.ReLU(),nn.Linear(fc2,8))
        # Disclosed startup assumption: initialize to a fixed nominal KF gain.
        p=torch.eye(4)
        with torch.no_grad():
            for _ in range(200):
                pp=self.A@p@self.A.T+self.Q;s=self.H@pp@self.H.T+self.R;k=torch.linalg.solve(s,self.H@pp).T
                b=self.eye-k@self.H;p=b@pp@b.T+k@self.R@k.T
            nn.init.zeros_(self.project[-1].weight);self.project[-1].bias.copy_(k.reshape(-1))
    def initial(self,y0):
        x=y0@torch.linalg.pinv(self.H).T
        # Unit-normalized nominal uncertainty, never truth based.
        p=torch.diag(torch.stack([self.R[0,0],self.Q[1,1],self.R[1,1],self.Q[3,3]]))
        return ExpertState(x,p.expand(len(y0),-1,-1),torch.zeros_like(x),x.new_zeros((len(x),self.hidden_size)))
    def step(self,y,state,observed=None):
        post,p,correction,hidden=state;prior=post@self.A.T
        if observed is None:observed=torch.ones(len(y),dtype=torch.bool,device=y.device)
        y=torch.where(observed[:,None],y,prior@self.H.T);innovation=y-prior@self.H.T
        features=torch.cat([F.normalize(innovation,dim=-1,eps=1e-12),F.normalize(correction,dim=-1,eps=1e-12)],-1)
        h=self.gru(self.embedding(features),hidden);gain=self.project(h).reshape(-1,4,2)
        pp=self.A@p@self.A.T+self.Q;s=self.H@pp@self.H.T+self.R
        updated=prior+(gain@innovation[...,None]).squeeze(-1)
        b=self.eye-gain@self.H;pc=b@pp@b.transpose(-1,-2)+gain@self.R@gain.transpose(-1,-2);pc=(pc+pc.transpose(-1,-2))*.5
        updated=torch.where(observed[:,None],updated,prior)
        pc=torch.where(observed[:,None,None],pc,pp)
        h=torch.where(observed[:,None],h,hidden)
        new=ExpertState(updated,pc.detach(),updated-prior,h)
        return updated,new,innovation,s
    def rollout(self,y,observed=None):
        state=self.initial(y[:,0]);states=[state.posterior];innovations=[torch.zeros_like(y[:,0])];covs=[self.H@state.covariance@self.H.T+self.R]
        for t in range(1,y.shape[1]):
            x,state,v,s=self.step(y[:,t],state,None if observed is None else observed[:,t]);states.append(x);innovations.append(v);covs.append(s)
        return torch.stack(states,1),torch.stack(innovations,1),torch.stack(covs,1)


def innovation_attention(innovation,covariance,mode='paper_positive_nis'):
    # Do not silently change the sign printed in Eq13.
    nis=(innovation[...,None,:]@torch.linalg.solve(covariance,innovation[...,None])).squeeze(-1).squeeze(-1)
    if mode=='paper_positive_nis':logits=nis
    elif mode=='negative_half_nis':logits=-.5*nis
    else:raise ValueError(mode)
    return torch.softmax(logits,dim=-1),nis


class FrameInstanceNorm(nn.Module):
    """IN over FC embedding features of this frame; no temporal future leakage.
    Axis unspecified in paper; this is an explicit reproduction assumption.
    """
    def forward(self,x):return F.layer_norm(x,(x.shape[-1],),weight=None,bias=None,eps=1e-5)


class FusionBranch(nn.Module):
    def __init__(self,ins,outs,hidden=64,layers=2,dropout=.2):
        super().__init__();self.embedding=nn.Linear(ins,hidden);self.norm=FrameInstanceNorm()
        self.lstm=nn.LSTM(hidden,hidden,layers,batch_first=True,dropout=dropout if layers>1 else 0)
        self.output=nn.Linear(hidden,outs)
    def forward(self,x,state=None):
        h,state=self.lstm(self.norm(self.embedding(x)),state)
        return self.output(h),state


class Ensemble(nn.Module):
    def __init__(self,kind='attention',attention='paper_positive_nis',correction=True,classification=True):
        super().__init__()
        if kind not in ['plain','attention']:raise ValueError(kind)
        self.kind=kind;self.attention=attention;self.correction=correction;self.classification=classification
        ins=4 if kind=='attention' else 12
        self.corrector=FusionBranch(ins,12);self.classifier=FusionBranch(4 if kind=='attention' else 2,3)
        # Keep initial fusion close to uniform uncorrected experts, disclose in protocol.
        nn.init.zeros_(self.corrector.output.weight);nn.init.zeros_(self.corrector.output.bias)
        nn.init.zeros_(self.classifier.output.weight);nn.init.zeros_(self.classifier.output.bias)
    def forward(self,experts,y,innovation,covariance,state=None):
        # shapes B,T,M=3,D=4, and B,T,M,obs=2 / obs,obs
        if self.kind=='attention':
            att,nis=innovation_attention(innovation,covariance,self.attention)
            context=(att[...,None]*experts).sum(-2);cinput=pinput=context
        else:
            att=torch.full_like(experts[...,0],1/3);nis=None;cinput=experts.flatten(-2);pinput=y
        cs,ps=(None,None) if state is None else state
        if self.correction:delta,cs=self.corrector(cinput,cs);delta=delta.reshape_as(experts)
        else:delta=torch.zeros_like(experts)
        if self.classification:logits,ps=self.classifier(pinput,ps);probability=torch.softmax(logits,-1)
        else:logits=torch.zeros_like(experts[...,0]);probability=torch.full_like(logits,1/3)
        estimate=(probability[...,None]*(experts+delta)).sum(-2)
        return estimate,dict(probability=probability,logits=logits,correction=delta,attention=att,nis=nis,state=(cs,ps))


def multitask_loss(estimate,truth,logits,labels,baseline_mse,lambda_ce=.1,burn=10):
    # Both numerators/denominators use the same batch*time averaging convention.
    mse=(estimate[:,burn:]-truth[:,burn:]).square().sum(-1).mean()
    ce=F.cross_entropy(logits[:,burn:].reshape(-1,3),labels[:,burn:].reshape(-1))
    loss=mse/torch.as_tensor(baseline_mse,device=mse.device).clamp_min(1e-12)+lambda_ce*ce/math.log(3)
    return loss,mse,ce


def analytic_imm(y,observed,A,H,Q,R,transition):
    """Nominal IMM control, same measurement-only initialization as the experts."""
    B,T,_=y.shape;n=len(A);eye=torch.eye(4,dtype=y.dtype,device=y.device)
    branch=(y[:,0]@torch.linalg.pinv(H).T)[:,None].expand(-1,n,-1)
    p=torch.diag(torch.stack([R[0,0],Q[1,1],R[1,1],Q[3,3]])).expand(B,n,-1,-1)
    u=y.new_full((B,n),1/n);est=[branch.mean(1)];probs=[u]
    for t in range(1,T):
        joint=u[:,:,None]*transition;prior=joint.sum(1);mix=joint/prior[:,None,:]
        mixed=torch.einsum('bij,bid->bjd',mix,branch);diff=branch[:,:,None]-mixed[:,None]
        p0=torch.einsum('bij,bijkl->bjkl',mix,p[:,:,None]+diff[...,None]*diff[...,None,:])
        pred=torch.einsum('nij,bnj->bni',A,mixed);pp=A@p0@A.transpose(-1,-2)+Q
        v=y[:,t,None]-pred@H.T;s=H@pp@H.T+R;k=torch.linalg.solve(s,H@pp).transpose(-1,-2)
        updated=pred+(k@v[...,None]).squeeze(-1);b=eye-k@H;pc=b@pp@b.transpose(-1,-2)+k@R@k.transpose(-1,-2)
        likelihood=-.5*((v[...,None,:]@torch.linalg.solve(s,v[...,None])).flatten(1)+torch.linalg.slogdet(s)[1])
        uu=torch.softmax(prior.log()+likelihood,-1);valid=observed[:,t]
        u=torch.where(valid[:,None],uu,prior);branch=torch.where(valid[:,None,None],updated,pred);p=torch.where(valid[:,None,None,None],pc,pp)
        est.append((u[...,None]*branch).sum(1));probs.append(u)
    return torch.stack(est,1),torch.stack(probs,1)
