"""Every state-output row needs direct supervision under Split's detached recursion."""
import sys
from pathlib import Path
import numpy as np
import torch
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from adapters.official import SplitKalmanNet
from training_objectives import split_state_loss


@pytest.mark.parametrize('d,observed,position,unsupervised',[(4,[0,2],[0,2],[1,3]),(5,[0,1,2,3],[0,1],[2,3,4])])
def test_active_split_objective_updates_nonposition_state_rows(d,observed,position,unsupervised):
    torch.set_num_threads(1);torch.manual_seed(17);net=SplitKalmanNet(np.eye(d),np.eye(d)[observed]);y=torch.randn(2,16,len(observed))*.1;target=torch.randn(2,16,d)*.1
    estimate=net.rollout(y);split_state_loss(estimate,target).backward();norm=net.kernel.l2[-1].weight.grad.reshape(d,d,-1).norm(dim=(1,2))
    assert all(norm[row]>0 for row in unsupervised)


def test_cropped_target_is_rejected():
    with pytest.raises(ValueError):split_state_loss(torch.zeros(2,16,4),torch.zeros(2,16,2))
