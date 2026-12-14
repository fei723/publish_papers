"""Planar differences on analytical IMM / IMM-EKF. One policy update per observation slot."""
import torch
from torch import nn
from candidates.imm_ekf.neural import constants,tensor,predict,update,H,G
from candidates.nclt27.speed import cfg

def plane(x):
    if x.shape[-1]==4:return x[...,[0,2,1,3]]
    v,h=x[...,2],x[...,3]
    return torch.stack((x[...,0],x[...,1],v*h.cos(),v*h.sin()),-1)

def fused(x,u):
    a=(u[:,None]@x).squeeze(1)
    if x.shape[-1]==4:return a
    ang=torch.atan2((u*x[...,3].sin()).sum(1),(u*x[...,3].cos()).sum(1))
    return torch.cat((a[:,:3],ang[:,None],a[:,4:]),1)

class V3(nn.Module):
    def __init__(self,s=None,R=None,*,legacy_f3=False):
        super().__init__()
        self.robot=s is None
        if self.robot:
            par,q,p,pi,r,noise=constants(R,cfg)
            q=q*.1
            r=r*100 # P0 independent adaptive selection. Initial P remains fixed.
            h=tensor(G)
            self.register_buffer('local',tensor(H))
            self.register_buffer('U',noise.square().diag())
        else:
            par,q,pi,r,h=map(tensor,(s.a,s.q,s.transition,s.r,s.h))
            p=torch.eye(4,dtype=torch.double)
        for name,v in dict(par=par,Q=q,P0=p,pi=pi,R=r,H=h).items():self.register_buffer(name,v)
        n=self.n=len(pi)
        # Full-width inputs are reserved for pre-removal checkpoints and P1.
        self.legacy_f3=legacy_f3
        self.gru=nn.GRUCell(8+(7 if legacy_f3 else 3)*n,24).double()
        self.head=nn.Linear(24,n*n+1).double()
        self.rhead=nn.Linear(24,2).double()
        for layer in (self.head,self.rhead):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)

    @classmethod
    def from_weights(cls,path,s=None,R=None):
        """Keep old full-input runs intact. P1 masks must be applied separately."""
        state=torch.load(path,map_location='cpu',weights_only=True)
        n=state['pi'].shape[0]
        net=cls(s,R,legacy_f3=state['gru.weight_ih'].shape[1]==8+7*n)
        net.load_state_dict(state)
        return net

    def forecast(self,x,u):
        # F4 reference: apply each motion law to the same fused previous state.
        a=fused(x,u)
        if not self.robot:return (u[:,None]@(self.par@a[:,None,:,None]).squeeze(-1)).squeeze(1)
        v,h,w,acc=[a[:,j:j+1] for j in (2,3,4,6)]
        rv,rw,ra=self.par[:,:3].T
        vp=rv*v+.2*ra*acc
        theta=.1*(1+rw)*w
        ds=.1*(v+vp)
        dx=torch.stack((ds*(h+theta/2).cos(),ds*(h+theta/2).sin(),vp*(h+theta).cos(),vp*(h+theta).sin()),-1)
        return (u[:,None]@dx).squeeze(1)+torch.cat((a[:,:2],torch.zeros_like(a[:,:2])),1)

    def start(self,g,m):
        B=len(g)
        if self.robot:
            a=torch.cat((g[:,0],m[:,0,[0,2,1]],torch.zeros_like(g[:,0])),1)
        else:
            a=g[:,1]@self.H
        x=a[:,None].expand(-1,self.n,-1)
        init=(x,self.P0.expand(B,self.n,-1,-1),a.new_full((B,self.n),1/self.n),
                self.R.expand(B,-1,-1),a.new_zeros((B,24)),a[:,:2] if self.robot else g[:,1],
                a.new_zeros((B,1)))
        if self.legacy_f3:
            prev=a if self.robot else g[:,0]@self.H
            init+=(plane(prev)[:,None].expand(-1,self.n,-1),)
        return init+(a.new_zeros((B,4)),)

    def r_log_scale(self,h,innovation,hp,u,base,ok):
        """Per-axis log variance multiplier before analytical robust weighting."""
        return self.rhead(h).tanh()

    def forward(self,g,m=None,carry=None):
        n=self.n
        state=self.start(g,m) if carry is None else carry
        if len(state)!=8+int(self.legacy_f3):
            raise ValueError("Incompatible recurrent state for this input layout")
        x,P,u,base,h,last,gap,*history,f4=state
        if self.legacy_f3:
            previous=history[0]
        states=[];probs=[];penalties=[]
        for k in range(1 if self.robot or carry is not None else 2,g.shape[1]):
            d=self.head(h).tanh()
            pi=(self.pi.log()+d[:,1:].reshape(-1,n,n)).softmax(-1)
            Q=self.Q*d[:,0,None,None,None].exp()
            # Use the same causal Q and Pi throughout the 1 s interval.
            for j in range(5 if self.robot else 1):
                if self.robot:
                    t=5*(k-1)+j+1
                    if j==4:
                        if self.legacy_f3:
                            joint=u[:,:,None]*pi
                            mixed=(joint/joint.sum(1,keepdim=True)).mT@plane(x)
                            f3=mixed-previous
                            previous=plane(x)
                        pred_ref=self.forecast(x,u)
                    elif j==3 and self.legacy_f3:previous=plane(x)
                    x,P,u=predict(x,P,u,pi,self.par,Q)
                    dim=3 if j==4 else 2
                    x,P,u=update(x,P,u,m[:,t,:dim],self.local[:dim],self.U[None,:dim,:dim])
                else:
                    joint=u[:,:,None]*pi
                    prior=joint.sum(1)
                    w=joint/prior[:,None]
                    mixed=w.mT@x
                    if self.legacy_f3:
                        f3=plane(mixed)-previous
                        previous=plane(x)
                    pred_ref=plane(self.forecast(x,u))
                    diff=x[:,:,None]-mixed[:,None]
                    C=((P[:,:,None]+diff.unsqueeze(-1)*diff.unsqueeze(-2))*w[...,None,None]).sum(1)
                    P=self.par@C@self.par.mT+Q
                    x=(self.par@mixed.unsqueeze(-1)).squeeze(-1)
                    u=prior
            ok=g[:,k].isfinite().all(-1)
            y=torch.where(ok[:,None],g[:,k],last)
            gap=gap+1
            f1=(y-last)/gap
            f2=torch.where(ok[:,None,None],y[:,None]-x@self.H.T,0.)
            hp=P[:,:,:2,:2] if self.robot else self.H@P@self.H.T
            # R sees current observation features. Q and Pi have already been used.
            # F4 is only known after correction. Buffer it for the following step.
            features=[f1,f2.flatten(1)]
            if self.legacy_f3:
                features.append(f3.flatten(1))
            feat=torch.cat((*features,f4,u,ok[:,None].double(),gap.log1p()),1)
            h=self.gru(torch.asinh(feat),h)
            dr=self.r_log_scale(h,f2,hp,u,base,ok)
            D=(.5*dr).exp()
            R=base*D[:,:,None]*D[:,None,:]
            z,C,post=update(x,P,u,y,self.H,R,self.robot)
            x=torch.where(ok[:,None,None],z,x)
            P=torch.where(ok[:,None,None,None],C,P)
            u=torch.where(ok[:,None],post,u)
            emp=(u[...,None]*(f2.square()-hp.diagonal(dim1=-2,dim2=-1))).sum(1)
            upd=torch.diag_embed(emp.clamp(.001*self.R.diag(),10*self.R.diag()))
            base=torch.where(ok[:,None,None],.98*base+.02*upd,base)
            last=y;gap=torch.where(ok[:,None],0.,gap)
            a=fused(x,u)
            f4=plane(a)-pred_ref
            states.append(a);probs.append(u)
            penalties.append(d.square().mean()+dr.square().mean())
        if self.legacy_f3:
            history=[previous]
        return (torch.stack(states,1),torch.stack(probs,1),torch.stack(penalties).mean(),
                tuple(t.detach() for t in (x,P,u,base,h,last,gap,*history,f4)))
