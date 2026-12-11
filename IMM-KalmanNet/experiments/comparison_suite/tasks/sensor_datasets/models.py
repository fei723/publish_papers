"""Exact synthetic generating maps and a wheel/heading-controlled NCLT model."""
import math
import numpy as np
from tasks.lorenz.data import positive


def wrap(a):return (a+np.pi)%(2*np.pi)-np.pi


class Model:
    def __init__(self,protocol):
        self.p=protocol;self.family=protocol['family'];self.d=3 if self.family=='lorenz' else 2 if self.family=='nl_ucm' else 6
        self.m=3 if self.family=='lorenz' else 2
        self.hypotheses=[26.,28.,30.] if self.family=='lorenz' else [8.,10.,12.] if self.family=='nl_ucm' else [.9,1.,1.1]
    def f(self,x,u=None,hypothesis=None):
        B=len(x);d=self.d;I=np.broadcast_to(np.eye(d),(B,d,d)).copy()
        if self.family=='lorenz':
            rho=28. if hypothesis is None else hypothesis;A=np.zeros((B,3,3));A[:,0,0]=-10;A[:,0,1]=10;A[:,1,0]=rho;A[:,1,1]=-1;A[:,1,2]=-x[:,0];A[:,2,1]=x[:,0];A[:,2,2]=-8/3
            Z=.02*A;D=np.zeros((3,3));D[1,2]=-.02;D[2,1]=.02
            power=I.copy();der=np.zeros_like(I);F=I.copy();df=np.zeros_like(I)
            for j in range(1,6):
                der=der@Z+power@D;power=power@Z;F+=power/math.factorial(j);df+=der/math.factorial(j)
            pred=np.einsum('bij,bj->bi',F,x);J=F.copy();J[:,:,0]+=np.einsum('bij,bj->bi',df,x)
            return pred,J
        if self.family=='nl_ucm':
            theta=np.deg2rad(10. if hypothesis is None else hypothesis);F=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
            return x@F.T,np.broadcast_to(F,(B,2,2)).copy()
        scale=1. if hypothesis is None else hypothesis;v=scale*(u[:,0]+u[:,1])/2;heading=u[:,2]
        vx=v*np.cos(heading);vy=v*np.sin(heading);out=np.stack([x[:,0]+vx,x[:,1]+vy,vx,vy,heading,u[:,3]],-1)
        F=np.zeros((B,6,6));F[:,0,0]=F[:,1,1]=1
        return out,F
    def h(self,x):
        if self.family=='lorenz':return x,np.broadcast_to(np.eye(3),(len(x),3,3)).copy()
        if self.family=='nclt':
            H=np.zeros((len(x),2,6));H[:,0,0]=H[:,1,1]=1;return x[:,:2],H
        r=np.maximum(np.linalg.norm(x,axis=-1),1e-6);H=np.zeros((len(x),2,2));H[:,0]=x/r[:,None];H[:,1,0]=-x[:,1]/r**2;H[:,1,1]=x[:,0]/r**2
        return np.stack([r,np.arctan2(x[:,1],x[:,0])],-1),H
    def residual(self,y,yp):
        v=y-yp
        if self.family=='nl_ucm':v[:,1]=wrap(v[:,1])
        return v
    def init(self,y,u,R):
        if self.family=='lorenz':return y.copy(),R.copy()
        if self.family=='nclt':
            x=np.zeros((len(y),6));x[:,:2]=y;x,_=self.f(x,u);x[:,:2]=y
            P=np.broadcast_to(np.eye(6),(len(y),6,6)).copy();P[:,:2,:2]=R;return x,P
        r=np.maximum(y[:,0],1e-3);a=y[:,1];x=r[:,None]*np.stack([np.cos(a),np.sin(a)],-1)
        G=np.zeros((len(y),2,2));G[:,0,0]=np.cos(a);G[:,1,0]=np.sin(a);G[:,0,1]=-r*np.sin(a);G[:,1,1]=r*np.cos(a)
        return x,positive(G@R@G.swapaxes(-1,-2))


def state_truth(record,family):
    p=record['truth']
    if family!='nclt':return p
    velocity=np.vstack([np.zeros(2),np.diff(p,axis=0)]);theta=record['heading_truth'];omega=np.r_[0,wrap(np.diff(theta))]
    return np.c_[p,velocity,theta,omega]


def calibrate(model,records):
    qe=[];re=[]
    for record in records:
        x=state_truth(record,model.family);y=record['observations'];mask=np.isfinite(y).all(-1)
        if x.ndim==3:
            previous=x[:,:-1].reshape(-1,model.d);target=x[:,1:].reshape(-1,model.d);obs=y.reshape(-1,model.m);xx=x.reshape(-1,model.d);u=None;mask=mask.reshape(-1)
        else:previous=x[:-1];target=x[1:];u=record['controls'][1:];obs=y;xx=x
        pred,_=model.f(previous,u);e=target-pred
        if model.family=='nclt':e[:,4]=wrap(e[:,4])
        qe.append(e);re.append((obs-model.h(xx)[0])[mask])
    e=np.concatenate(qe);v=np.concatenate(re)
    return positive(e.T@e/len(e)),positive(v.T@v/len(v))
