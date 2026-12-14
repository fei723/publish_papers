"""观测可用性与时序特征 / Observation Availability and Temporal Features."""
import numpy as np
import torch
from torch import nn
from candidates.imm_ekf.neural import Policy, tensor

def observation_features(z, seconds):
    """Per scheduled observation, before resetting the last-valid clock.
    Columns: availability, log1p(seconds since last valid), signed component rates.
    """
    z=np.asarray(z,dtype=float)
    t=np.asarray(seconds,dtype=float)
    if z.ndim!=2 or not len(z) or t.shape!=(len(z),) or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('expected observations with strictly increasing times')
    valid=np.isfinite(z).all(1)
    if not valid[0]:
        raise ValueError('initialize the filter at the first valid observation')
    idx=np.flatnonzero(valid)
    prev=np.maximum.accumulate(np.where(valid,np.arange(len(z)),0))
    elapsed=t-t[np.r_[0,prev[:-1]]]
    rate=np.zeros_like(z)
    rate[idx[1:]]=np.diff(z[idx],axis=0)/elapsed[idx[1:],None]
    return np.column_stack((valid,np.log1p(elapsed),rate))

def timing_history(m,g):
    """Row j predicts j+1. Only the update head can read the last four columns."""
    if len(m)!=5*(len(g)-1)+1 or g.shape[1]!=2:
        raise ValueError('expected 5 Hz motion and 1 Hz planar observations')
    f=np.zeros((len(m),14))
    v,w,h=m.T
    f[:,0]=v
    f[:,1]=5*w
    f[1:,2]=5*np.diff(v)
    f[1:,3]=5*np.diff(w)
    f[:,4]=5*abs(w)
    f[5::5,5]=4*np.angle(np.exp(1j*np.diff(h[::5])))
    events=observation_features(g,np.arange(len(g)))
    f[::5,6:10]=events
    f[4::5,10:]=events[1:]
    return tensor(f.clip(-6,6))

class TimingPolicy(Policy):
    """Causal prediction from history; current availability and rate only adjust R."""
    history=staticmethod(timing_history)
    def __init__(self,variant):
        super().__init__(variant)
        self.event_head=nn.Linear(4,1,bias=False).double()
        nn.init.zeros_(self.event_head.weight)

    def forward(self,features,pi,hidden=None,stream=False):
        encoded,h=self.gru(features[...,:10],hidden)
        raw=self.head(encoded)
        event=self.event_head(features[...,10:])
        raw=torch.cat((raw[...,:1],raw[...,1:2]+event,raw[...,2:]),-1)
        return self.outputs(raw,pi,h,stream)
