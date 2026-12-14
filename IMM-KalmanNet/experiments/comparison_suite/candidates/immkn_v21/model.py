"""Causal residual IMM. For NCLT propagate the exact xy marginal: A has
zero columns for velocity and heading, and GPS reads xy only."""
import numpy as np
import torch
from torch import nn
from common import load, BASE, observation
from candidates.immkn_nclt_v2 import data


def dataset(bank):
    if bank == 'cvct':
        s,tr,va,te,_ = load('cvct',BASE)
        def convert(rows,seed,stride):
            return [(r['id'], observation(r,s,seed+i*stride), r['x'][:,s.position],
                     np.zeros((len(r['x']),2,4))) for i,r in enumerate(rows)]
        return s, [convert(tr,21000,1),convert(va,31000,1),convert(te,81000,100)], {}
    if bank not in ('speed','corrected','heading','single','noise'):
        raise ValueError(bank)
    s,splits,_=data.load()
    def features(r):
        u=r['controls']
        v=u[:,:2].mean(1)
        return np.column_stack((v,v*u[:,3])), np.exp(1j*u[:,2])
    # Least squares complex body displacement, fitted ONLY on training dates.
    X,Y=[],[]
    for r in splits['train']:
        f,c=features(r)
        dx,dy=np.diff(r['x'][:,:2],axis=0).T
        X.append(f[1:]); Y.append((dx+1j*dy)/c[1:])
    coef=np.linalg.lstsq(np.vstack(X),np.concatenate(Y),rcond=None)[0]
    if bank=='speed': coef=np.array([1+0j,0j])
    offsets=np.array([-1.,0.,1.])
    factors=np.exp(1j*.1*offsets) if bank=='heading' else 1+.1*offsets
    if bank in ('single','noise'): factors=np.ones(3)
    def convert(r):
        f,c=features(r)
        shift=((f@coef)*c)[:,None]*factors
        return r['id'],r['y'],r['x'][:,:2],np.stack([shift.real,shift.imag],-1)
    s.a=np.repeat(np.eye(2)[None],3,axis=0)
    s.h=np.eye(2);s.q=s.q[:2,:2]
    # Equal prior average Q; tight, moderate and diffuse motion uncertainty.
    if bank=='noise': s.q=s.q[None]*np.array([.1,.5,2.4])[:,None,None]
    return s,[[convert(r) for r in splits[k]] for k in ('train','validation','test')],dict(body_coefficients=np.c_[coef.real,coef.imag].tolist())


class Filter(nn.Module):
    def __init__(self,s,method):
        super().__init__()
        self.method=method
        self.adapt=method not in ('cal','r','raw')
        self.learn=method not in ('cal','adaptive')
        self.n,self.d,_=s.a.shape
        for name in ['a','h','q','r','transition']:
            self.register_buffer(name,torch.tensor(getattr(s,name),dtype=torch.double))
        if self.learn:
            self.gru=nn.GRUCell(6+2*self.n,24)
            self.head=nn.Linear(24,3+self.n**2)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self,y,bias,with_kl=False,diagnostic=None):
        B,T,_=y.shape
        n,d=self.n,self.d
        ok=y.isfinite().all(-1)
        if not ok[:,0].all(): raise ValueError('initial fix missing')
        y=y.nan_to_num()
        H=self.h
        second=torch.where(ok[:,1,None],y[:,1],y[:,0]+bias[:,1,n//2,:2])
        x=(second@H)[:,None].expand(-1,n,-1)
        I=torch.eye(d,dtype=y.dtype)
        P=I.expand(B,n,d,d)
        u=y.new_full((B,n),1/n)
        base=self.r.expand(B,2,2)
        hidden=torch.zeros(B,24)
        out=[]; probs=[]; penalties=[]
        for k in range(2,T):
            live=ok[:,k]
            R,Q,pi=base,self.q,self.transition
            if self.learn:
                # All adjustments depend only on previous accepted observations.
                delta=self.head(hidden).double().tanh()
                if diagnostic is not None:
                    if diagnostic=="reset_missing":
                        delta=torch.where(live[:,None],delta,0.)
                    else:
                        # Frozen-checkpoint sensitivity, no weight updates.
                        block={"no_r":slice(0,2),"no_q":slice(2,3),"no_pi":slice(3,None)}[diagnostic]
                        delta=delta.clone()
                        delta[:,block]=0.
                if self.method!='mix':
                    D=delta[:,:2].exp()
                    R=base*D[:,:,None]*D[:,None,:]
                if self.method in ('qr','full','raw'):
                    Q=self.q*(2*delta[:,2]).exp()[:,None,None,None]
                if self.method in ('mix','full','raw'):
                    pi=(pi.log()+2*delta[:,3:].reshape(B,n,n)).softmax(-1)
            if with_kl:
                penalties.append((pi*(pi.log()-self.transition.log())).sum(-1).mean())
            joint=u[:,:,None]*pi
            prior=joint.sum(1)
            w=joint/prior[:,None,:]
            mixed=w.mT@x
            diff=x[:,:,None]-mixed[:,None]
            C=((P[:,:,None]+diff.unsqueeze(-1)*diff.unsqueeze(-2))*w[...,None,None]).sum(1)
            pp=self.a@C@self.a.mT+Q
            pred=(self.a@mixed.unsqueeze(-1)).squeeze(-1)+bias[:,k]
            v=torch.where(live[:,None,None],y[:,k,None]-pred@H.T,0.)
            hp=H@pp@H.T
            if self.method=="raw":
                # Shared Huber weight from the prior mixture. Use the same
                # robust rule as the analytical IMM, including at initialization.
                e=prior[:,None]@v
                meanS=(prior[...,None,None]*hp).sum(1)+R
                dist=(e@torch.linalg.solve(meanS,e.mT)).clamp_min(1e-12).sqrt()
                R=R*(dist/2.5).clamp_min(1.)
            S=hp+R[:,None]
            inv,info=torch.linalg.inv_ex(S)
            K=pp@H.T@inv
            x=pred+(K@v.unsqueeze(-1)).squeeze(-1)
            J=I-K@H
            pc=J@pp@J.mT+K@R[:,None]@K.mT
            P=torch.where(live[:,None,None,None],pc,pp)
            quad=((inv@v.unsqueeze(-1)).squeeze(-1)*v).sum(-1)
            ll=-.5*(quad+S.logdet())
            u=torch.where(live[:,None],(prior.log()+ll).softmax(-1),prior)
            if self.learn:
                z=v/S.diagonal(dim1=-2,dim2=-1).sqrt()
                avg=(u[:,:,None]*z).sum(1)
                feat=torch.cat([avg,avg.square().log1p(),quad.log1p(),u,
                                (base.diagonal(dim1=-2,dim2=-1)/self.r.diag()).log()],1)
                hidden=torch.where(live[:,None],self.gru(feat.clamp(-8,8).float(),hidden),hidden)
            if self.adapt:
                emp=((v.square()-hp.diagonal(dim1=-2,dim2=-1))*u[:,:,None]).sum(1)
                upd=torch.diag_embed(emp.clamp(.1*self.r.diag(),10*self.r.diag()))
                base=torch.where(live[:,None,None],.98*base+.02*upd,base)
            out.append((u[:,None]@x).squeeze(1)@H.T)
            probs.append(u)
        result=torch.stack(out,1),torch.stack(probs,1)
        return (*result,torch.stack(penalties).mean()) if with_kl else result
