"""Example IMM-KN plugin: frozen exploratory Q/R internal-parameter learner."""
import torch
from common import ROOT
from joint_qr_bench.model import QRNet,rollout

def build(checkpoint,spec,device='cpu'):
    if device!='cpu':raise ValueError('Frozen candidate reference uses CPU scalar FP64 recursion')
    data=torch.load(checkpoint,map_location='cpu',weights_only=False);net=QRNet(**data['config']);net.load_state_dict(data['state']);net.eval()
    def predict(observations):
        # Only observations are exposed; never accept an evaluation truth array.
        with torch.inference_mode():
            result=rollout(torch.as_tensor(observations[None],dtype=torch.float64),spec,net)
        return result[0][0].numpy()
    return predict


def build_cov(checkpoint,spec,device='cpu'):
    """Same filter, additionally exposing fused covariance for NEES/coverage."""
    if device!='cpu':raise ValueError('Frozen candidate reference uses CPU scalar FP64 recursion')
    data=torch.load(checkpoint,map_location='cpu',weights_only=True);net=QRNet(**data['config']);net.load_state_dict(data['state']);net.eval()
    def predict_cov(observations):
        with torch.inference_mode():
            xs,_,cs,_,_=rollout(torch.as_tensor(observations[None],dtype=torch.float64),spec,net)
        return xs[0].numpy(),cs[0].numpy()
    return predict_cov
