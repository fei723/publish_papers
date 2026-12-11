"""Active training objectives; historical release protocols remain unchanged."""
import torch
SPLIT_OBJECTIVE_VERSION='full_state_smooth_l1_v1'


def split_state_loss(estimate,target,burn_in=8):
    """Split detaches its state recursion, requiring supervision of every state."""
    if estimate.ndim!=3 or estimate.shape!=target.shape:
        raise ValueError('Split loss requires equal full (batch,time,state) arrays; do not crop target to position')
    if not 0<=burn_in<estimate.shape[1]:raise ValueError('Invalid burn-in')
    return torch.nn.functional.smooth_l1_loss(estimate[:,burn_in:],target[:,burn_in:])
