"""run_candidate factory for the highD KalmanNet baseline (mirrors run.py evaluate semantics)."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from adapters.official import KalmanNet


def build(checkpoint, spec, device='cpu'):
    if device != 'cpu':
        raise ValueError('highD KalmanNet baseline uses CPU FP32 recursion (pilot semantics)')
    data = torch.load(checkpoint, map_location='cpu', weights_only=True)
    net = KalmanNet(data['A'], data['H'], 'cpu')
    net.load_state_dict(data['state'])
    net.eval()
    H = np.asarray(data['H'])
    pos = list(spec.position)

    def predict(observations):
        y = np.asarray(observations, dtype=float)[None]
        offset = np.zeros((1, 1, H.shape[1]))
        offset[:, :, pos] = (y[:, :1] @ np.linalg.pinv(H).T)[:, :, pos]
        yn = y - offset @ H.T
        with torch.inference_mode():
            est = net.rollout(torch.tensor(yn, dtype=torch.float32)).numpy()[0] + offset[0]
        return est

    return predict