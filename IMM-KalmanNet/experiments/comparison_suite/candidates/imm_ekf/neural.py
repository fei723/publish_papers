"""Differentiable seven-state IMM-EKF; fixed process model and Joseph updates.
A causal GRU reads sensor history through k-1, not the current innovation.
The same correction arrays are accepted by the independent NumPy filter.
"""
import numpy as np
import torch
from torch import nn
from .filter import MODES,BANK,H,G,DT,run

def tensor(x):
    return torch.as_tensor(x,dtype=torch.float64)

def wrap(x):
    return (x+torch.pi)%(2*torch.pi)-torch.pi

def history(m,g):
    # One feature vector per 200 ms. GPS deltas use the last accepted timestamp.
    # No GPS position is imputed or passed to the filter on an outage.
    v,w,h=m.T
    f=np.zeros((len(m),10))
    f[:,0]=v;f[:,1]=5*w
    f[1:,2]=5*np.diff(v);f[1:,3]=5*np.diff(w)
    f[:,4]=abs(w)*5
    valid=np.flatnonzero(np.isfinite(g).all(1))
    f[valid*5,5]=1
    if len(valid)>1:
        dt=np.diff(valid)
        delta=np.diff(g[valid],axis=0)
        f[valid[1:]*5,6]=np.log1p(np.linalg.norm(delta,axis=1)/dt)
        f[valid[1:]*5,7]=np.log(dt)
    f[5::5,8]=np.angle(np.exp(1j*np.diff(h[::5])))*4
    f[:,9]=np.log1p((np.arange(len(m))-np.maximum.accumulate(np.arange(len(m))*f[:,5]))/5)
    return torch.tensor(f.clip(-6,6),dtype=torch.float64)

class Policy(nn.Module):
    def __init__(self,variant):
        super().__init__()
        self.gru=nn.GRU(10,24,batch_first=True).double()
        self.head=nn.Linear(24,18).double()
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer('mask',tensor([variant in ('gyro','both','full'),
                                            variant in ('gps','both','full')]+
                                           [variant in ('pi','full')]*16))
    def forward(self,features,pi,hidden=None,stream=False):
        encoded,h=self.gru(features,hidden)
        return self.outputs(self.head(encoded),pi,h,stream)

    def outputs(self,logits,pi,h,stream):
        raw=logits.double().tanh()*self.mask
        # Multipliers on standard deviation. Both GPS axes scale together.
        factors=(1.2*raw[:,:,:2]).exp()
        logpi=(pi.log()+1.5*raw[:,:,2:].unflatten(-1,(4,4))).log_softmax(-1)
        out=factors,logpi.exp(),(logpi.exp()*(logpi-pi.log())).sum(-1).mean()
        return (*out,h) if stream else out

def constants(R,cfg):
    par=tensor([BANK[k] for k in MODES])
    q=tensor([cfg['q'],cfg['q'],.1,.012,.1,.00035,.1]).repeat(4,1)
    q[:,[2,4,6]]=par[:,3:]
    P=tensor([1.,1.,.15,.25,.12,.02,.4]).square().diag()
    P[:2,:2]=tensor(R)
    pi=tensor([[.955,.020,.020,.005],[.005,.952,.023,.020],
               [.012,.073,.89,.025],[.003,.042,.015,.94]])
    return par,torch.diag_embed(q.square()),P,pi,tensor(R),tensor([.075,cfg['gyro'],cfg['yaw']])

def replace_angle(x,h):
    return torch.cat((x[...,:3],h.unsqueeze(-1),x[...,4:]),-1)

def predict(x,P,u,pi,par,Q):
    joint=u[:,:,None]*pi
    prior=joint.sum(1)
    W=joint/prior[:,None]
    ang=x[...,3:4]
    theta=torch.atan2((W.mT@ang.sin()).squeeze(-1),(W.mT@ang.cos()).squeeze(-1))
    mix=replace_angle(W.mT@x,theta)
    diff=x[:,:,None]-mix[:,None]
    diff=replace_angle(diff,wrap(diff[...,3]))
    C=((P[:,:,None]+diff.unsqueeze(-1)*diff.unsqueeze(-2))*W[...,None,None]).sum(1)
    px,py,v,h,w,b,a=mix.unbind(-1)
    rv,rw,ra=par[:,:3].T
    vp=rv*v+DT*ra*a
    ds=.5*DT*(v+vp)
    dh=.5*DT*(1+rw)*w
    c,s=(h+.5*dh).cos(),(h+.5*dh).sin()
    z=torch.stack([px+c*ds,py+s*ds,vp,wrap(h+dh),rw*w,b,ra*a],-1)
    F=torch.eye(7,dtype=x.dtype,device=x.device).repeat(len(x),4,1,1)
    F[:,:,2,2]=rv;F[:,:,2,6]=DT*ra;F[:,:,4,4]=rw;F[:,:,6,6]=ra
    F[:,:,3,4]=.5*DT*(1+rw)
    for j,t,dt in [(0,c,-s),(1,s,c)]:
        F[:,:,j,2]=t*.5*DT*(1+rv)
        F[:,:,j,6]=t*.5*DT**2*ra
        F[:,:,j,3]=dt*ds
        F[:,:,j,4]=dt*ds*.25*DT*(1+rw)
    return z,F@C@F.mT+Q,prior

def update(x,P,u,y,H,R,gps=False):
    v=y[:,None]-x@H.T
    if len(H)==3:v=torch.cat([v[:,:,:2],wrap(v[:,:,2:])],-1)
    hp=H@P@H.T
    if gps:
        e=u[:,None]@v
        cov=(hp*u[...,None,None]).sum(1)+R
        dist=(e@torch.linalg.solve_ex(cov,e.mT).result).clamp_min(1e-14).sqrt()
        R=R*(dist/2.5).clamp_min(1)
    S=hp+R[:,None]
    inv=torch.linalg.inv_ex(S).inverse
    K=P@H.T@inv
    z=x+(K@v.unsqueeze(-1)).squeeze(-1)
    if x.shape[-1]==7:z=replace_angle(z,wrap(z[:,:,3]))
    J=torch.eye(x.shape[-1],dtype=x.dtype,device=x.device)-K@H
    C=J@P@J.mT+K@R[:,None]@K.mT
    loglik=-.5*(S.logdet()+((inv@v.unsqueeze(-1)).squeeze(-1)*v).sum(-1))
    return z,C,(u.clamp_min(1e-100).log()+loglik).softmax(-1)

def innovation_score(x,P,u,y,R,ok):
    # Moment-matched predictive GPS distribution before robust reweighting.
    # Huber on the whitened radius + log determinant penalizes inflated R.
    mean=(u[:,None]@x[:,:,:2]).squeeze(1)
    diff=x[:,:,:2]-mean[:,None]
    S=R+(u[:,:,None,None]*(P[:,:,:2,:2]+diff.unsqueeze(-1)*diff.unsqueeze(-2))).sum(1)
    v=torch.where(ok[:,None],y-mean,0.)
    d2=(v*torch.linalg.solve(S,v.unsqueeze(-1)).squeeze(-1)).sum(-1)
    rho=torch.where(d2<6.25,.5*d2,2.5*d2.clamp_min(1e-12).sqrt()-3.125)
    return torch.where(ok,rho+.5*S.logdet(),0.)

def forward(m,g,features,net,base,carry=None,stream=False,consistency=False):
    par,Q,P,pi,R,noise=base
    hm,gm=tensor(H).to(m.device),tensor(G).to(m.device)
    if carry is None:
        if not g[:,0].isfinite().all():raise ValueError('first GPS missing')
        x=torch.cat([g[:,0],m[:,0,[0,2,1]],torch.zeros_like(g[:,0])],-1)[:,None].expand(-1,4,-1)
        P=P.expand(len(m),4,7,7)
        u=m.new_full((len(m),4),.25)
        hidden=None
    else:
        x,P,u,hidden=carry
    factors,pis,kl,hidden=net(features[:,:-1],pi,hidden,True)
    scores=[]
    U=noise.square()*torch.stack([torch.ones_like(factors[:,:,0]),factors[:,:,0].square(),
                                  torch.ones_like(factors[:,:,0])],-1)
    states=[];weights=[]
    for k in range(1,m.shape[1]):
        x,P,u=predict(x,P,u,pis[:,k-1],par,Q)
        n=2 if k%5 else 3
        x,P,u=update(x,P,u,m[:,k,:n],hm[:n],torch.diag_embed(U[:,k-1,:n]))
        if k%5==0:
            obs=g[:,k//5]
            ok=obs.isfinite().all(-1)
            noise_gps=R*factors[:,k-1,1,None,None].square()
            if consistency:scores.append(innovation_score(x,P,u,obs,noise_gps,ok))
            new=update(x,P,u,obs.nan_to_num(),gm,noise_gps,True)
            x,P,u=[torch.where(ok.view(-1,*([1]*(old.ndim-1))),a,old) for a,old in zip(new,[x,P,u])]
            heading=torch.atan2((u*x[:,:,3].sin()).sum(1),(u*x[:,:,3].cos()).sum(1))
            states.append(replace_angle((u[:,None]@x).squeeze(1),heading));weights.append(u)
    result=torch.stack(states,1),torch.stack(weights,1),kl,factors
    if not stream:return result
    score=torch.stack(scores).sum()/g[:,1:].isfinite().all(-1).sum().clamp_min(1) if scores else 0.
    return (*result,tuple(v.detach() for v in (x,P,u,hidden)),score)

@torch.no_grad()
def infer(m,g,net,base,cfg):
    factors,pi,_=net(getattr(net,'history',history)(m,g)[None,:-1],base[3])
    x,u=run(m,g,base[4].numpy(),MODES,cfg['q'],cfg['yaw'],gyro_std=cfg['gyro'],
            corrections=(factors[0].numpy(),pi[0].numpy()))
    return x,u,factors[0].numpy(),pi[0].numpy()
