"""Plain EnsKNets adaptation; independent reimplementation, not author code."""
import importlib.util
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

SOURCE = Path(__file__).resolve().parents[2] / 'reproductions/mari_snidaro_2026/model.py'
spec = importlib.util.spec_from_file_location('baseline_ensknets_reference', SOURCE)
reference = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = reference
spec.loader.exec_module(reference)


class Fusion(nn.Module):
    def __init__(self, models, state_dim=4, observation_dim=2):
        super().__init__()
        self.corrector = reference.FusionBranch(models * state_dim, models * state_dim)
        self.classifier = reference.FusionBranch(observation_dim, models)
        for head in (self.corrector.output, self.classifier.output):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, experts, y):
        delta, _ = self.corrector(experts.flatten(-2))
        logits, _ = self.classifier(y)
        return (logits.softmax(-1)[..., None] * (experts + delta.reshape_as(experts))).sum(-2), logits


def expert_rollout(net, y, unit):
    if y.shape[1] < 2:
        raise ValueError('At least two observations required')
    state = net.initial(y[:, 1])
    state = state._replace(covariance=net.eye.expand(len(y), -1, -1) / unit**2)
    estimates = [y[:, 0] @ torch.linalg.pinv(net.H).T, state.posterior]
    for t in range(2, y.shape[1]):
        x, state, _, _ = net.step(y[:, t], state)
        estimates.append(x)
    return torch.stack(estimates, 1)


class Predictor:
    def __init__(self, path, spec, device='cpu'):
        self.device = device
        self.checkpoint = torch.load(path / 'weights.pt', map_location=device, weights_only=False)
        ck = self.checkpoint
        if ck['architecture'] not in ('ensknets_plain_v1', 'ensknets_cvct_2model_adaptation'):
            raise ValueError('Unsupported EnsKNets checkpoint')
        self.unit = float(np.sqrt(np.exp(np.log(np.diag(spec.r)).mean())))
        self.position = list(spec.position)
        self.experts = []
        for i, A in enumerate(spec.a):
            net = reference.GainExpert(A, spec.h, spec.q / self.unit**2, spec.r / self.unit**2).to(device)
            state = torch.load(path / f'expert{i}/weights.pt', map_location=device, weights_only=True)
            for key in ('A', 'H', 'Q', 'R'):
                if not torch.allclose(getattr(net, key), state[key], atol=1e-6, rtol=1e-5):
                    raise ValueError(f'Checkpoint/spec mismatch: expert{i}.{key}')
            net.load_state_dict(state)
            self.experts.append(net.eval())
        self.fusion = Fusion(len(spec.a)).to(device)
        self.fusion.load_state_dict(ck['state'])
        self.fusion.eval()

    def __call__(self, observations):
        from candidates.structured_imm.adapter import prepare
        with torch.inference_mode():
            y = torch.as_tensor(np.asarray(observations), dtype=torch.float32, device=self.device)[None]
            H = self.experts[0].H
            yn, _, offset = prepare(y, H, self.position, self.unit)
            bank = torch.stack([expert_rollout(net, yn, self.unit) for net in self.experts], 2)
            est, _ = self.fusion(bank, yn)
            return (est * self.unit + offset).cpu().numpy()[0]
