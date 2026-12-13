"""IMM-KN distill+finetune candidate plugin: build(checkpoint, spec, device)."""
import torch
from .model import load_bundle, rollout


def build(checkpoint, spec, device='cpu'):
    if device != 'cpu':
        raise ValueError('Candidate reference uses CPU FP64 recursion with FP32 networks')
    bundle = load_bundle(checkpoint)
    learn_mix = bundle.protocol.get('learn_mix', True)
    learn_cov = bundle.protocol.get('learn_cov', True)
    ctx = bundle.protocol.get('include_covariance_context', False)

    def predict(observations):
        with torch.inference_mode():
            out = rollout(torch.as_tensor(observations[None], dtype=torch.float64), spec, bundle,
                          learn_mix=learn_mix, learn_cov=learn_cov,
                          include_covariance_context=ctx)
        return out['x'][0].numpy()

    return predict