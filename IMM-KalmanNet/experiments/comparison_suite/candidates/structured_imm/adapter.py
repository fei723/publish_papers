"""Candidate factory compatible with run_candidate.py; no automatic test use."""
import numpy as np
import torch
from .model import StructuredIMM


def build_model(spec,config):
    unit=float(np.sqrt(np.exp(np.log(np.diag(spec.r)).mean())))
    model=StructuredIMM(spec.a,spec.h,spec.q/unit**2,spec.r/unit**2,spec.transition,**config)
    model.initial_covariance.copy_(torch.eye(model.d,dtype=torch.float64)/unit**2)
    return model,unit


def prepare(y,H,position,unit,x=None):
    offset=y.new_zeros((len(y),1,H.shape[1]));ii=list(position)
    offset[:,:,ii]=(y[:,:1]@torch.linalg.pinv(H).T)[:,:,ii]
    return (y-offset@H.T)/unit,None if x is None else (x-offset)/unit,offset


def build(checkpoint,spec,device='cpu'):
    ck=torch.load(checkpoint,map_location=device,weights_only=False)
    if ck.get('architecture')!='structured_imm_v1':raise ValueError('Not a structured IMM checkpoint')
    model,unit=build_model(spec,ck['model_config']);model=model.to(device=device,dtype=torch.float32)
    for key in ['A','H','Q0','R0','transition0','initial_covariance']:
        if not torch.allclose(model.state_dict()[key].cpu(),ck['state'][key].cpu(),atol=1e-6,rtol=1e-5):
            raise ValueError(f'Checkpoint/spec mismatch: {key}')
    model.load_state_dict(ck['state']);model.eval()
    def predict(y):
        with torch.inference_mode():
            yy=torch.as_tensor(np.asarray(y),dtype=torch.float32,device=device)[None]
            yn,_,offset=prepare(yy,model.H,spec.position,unit)
            estimate,_,_=model.rollout(yn)
            return (estimate*unit+offset).cpu().numpy()[0]
    return predict
