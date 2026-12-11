"""Regenerated published-range data, NOT original authors' dataset.
Independent per-trajectory seeds permit paired noise/outage sensitivity later.
"""
import numpy as np


def transition(omega,dt=1.,literal=False):
    if abs(omega)<1e-10:return np.array([[1,dt,0,0],[0,1,0,0],[0,0,1,dt],[0,0,0,1.]],float)
    c,s=np.cos(omega*dt),np.sin(omega*dt)
    return np.array([[1,s/omega,0,c/omega if literal else (c-1)/omega],
        [0,c,0,-s],[0,(1-c)/omega,1,s/omega],[0,s,0,c]])


def models(literal=False):
    A=np.stack([transition(w,literal=literal) for w in [0,np.deg2rad(10),np.deg2rad(-10)]])
    H=np.array([[1,0,0,0],[0,0,1,0]],float)
    G=np.array([[.5,0],[1,0],[0,.5],[0,1.]])
    return A,H,G


def generate(count,split='train',frames=200,seed=17,literal=False,progress=None):
    if split not in ['train','validation','test','ood']:raise ValueError(split)
    start={'train':210000,'validation':310000,'test':410000,'ood':510000}[split]+seed*1000000
    qrange={'train':(8,13),'validation':(5,15),'test':(5,20),'ood':(5,20)}[split]
    switches={'train':(1,4),'validation':(1,5),'test':(1,6),'ood':(4,8)}[split]
    A,H,G=models(literal);xs=[];ys=[];modes=[];metadata=[]
    for index in range(count):
        rng=np.random.default_rng(start+index);radius=rng.uniform(50000,150000);angle=rng.uniform(-np.pi,np.pi)
        speed=rng.uniform(400,600) if split=='ood' else rng.uniform(50,400);heading=rng.uniform(-np.pi,np.pi)
        q=rng.uniform(*qrange);sr=float(rng.choice(np.arange(10,101,10)));st=np.deg2rad(float(rng.choice(np.arange(1,11)/10)))
        n=int(rng.integers(switches[0],switches[1]+1));points=sorted(rng.choice(np.arange(10,frames-10),n,replace=False).tolist())
        boundaries=[0,*points,frames];state=np.array([radius*np.cos(angle),speed*np.cos(heading),radius*np.sin(angle),speed*np.sin(heading)])
        x=np.zeros((frames,4));mode=np.zeros(frames,dtype=np.int64);turn=np.zeros(frames);previous=-1
        for left,right in zip(boundaries[:-1],boundaries[1:]):
            m=int(rng.choice([j for j in range(3) if j!=previous]));previous=m;mode[left:right]=m
            # Each turn segment has continuous magnitude. Sign is the true mode.
            w=0 if m==0 else np.deg2rad(rng.uniform(.01,20 if split=='ood' else 12 if split=='test' else 10))*(1 if m==1 else -1)
            turn[left:right]=w
        x[0]=state
        for t in range(1,frames):x[t]=transition(turn[t],literal=literal)@x[t-1]+G@(rng.normal(size=2)*q)
        polar=np.c_[np.hypot(x[:,0],x[:,2]),np.arctan2(x[:,2],x[:,0])]
        polar+=rng.normal(size=(frames,2))*np.array([sr,st]);y=np.c_[polar[:,0]*np.cos(polar[:,1]),polar[:,0]*np.sin(polar[:,1])]
        xs.append(x.astype(np.float32));ys.append(y.astype(np.float32));modes.append(mode)
        metadata.append([start+index,q,sr,st])
        if progress is not None and ((index+1)%1000==0 or index+1==count):progress(index+1,count)
    return dict(x=np.asarray(xs),y=np.asarray(ys),mode=np.asarray(modes),parameters=np.asarray(metadata),source='regenerated, not authors dataset')
