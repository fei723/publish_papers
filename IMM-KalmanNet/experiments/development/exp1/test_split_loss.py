"""Regression: detached Split state history needs direct latent-state supervision."""
import torch,numpy as np
from train_official import training_loss
from adapters.official import SplitKalmanNet


def test_split_loss_trains_velocity_gain_outputs():
    torch.set_num_threads(1);torch.manual_seed(17);A=np.eye(4);A[0,1]=A[2,3]=1;H=np.eye(4)[[0,2]]
    y=torch.randn(2,16,2)*.1;target=torch.randn(2,16,4)*.1
    original=SplitKalmanNet(A,H);estimate=original.rollout(y)
    torch.nn.functional.smooth_l1_loss(estimate[:,8:][:,:,[0,2]],target[:,8:][:,:,[0,2]]).backward()
    row_norm=original.kernel.l2[-1].weight.grad.reshape(4,4,-1).norm(dim=(1,2))
    assert row_norm[1]==0 and row_norm[3]==0
    fixed=SplitKalmanNet(A,H);estimate=fixed.rollout(y);training_loss('split',estimate,target,[0,2]).backward()
    row_norm=fixed.kernel.l2[-1].weight.grad.reshape(4,4,-1).norm(dim=(1,2))
    assert row_norm[1]>0 and row_norm[3]>0
